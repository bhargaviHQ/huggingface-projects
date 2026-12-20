import hashlib
import io
import json
import tarfile
from pathlib import Path

import duckdb
import pytest

from text2sql import demo

ROOT = Path(__file__).resolve().parents[1]


class FakeModel:
    """Gives `reply` first and then `samples` in turn (`reply` again if there are none)."""

    def __init__(self, reply, samples=()):
        self.reply = reply
        self.samples = samples
        self.seen = None
        self.sampling = []

    def generate(self, schema, question, gold_sql, sampling=None):
        self.seen = (schema, question)
        if sampling is None:
            return self.reply
        self.sampling.append(sampling)
        return self.samples[len(self.sampling) - 1] if self.samples else self.reply


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE t AS SELECT range AS x, [range, 1] AS l, DATE '2025-01-01' AS d, "
                    "TIMESTAMP '2025-01-01 10:30:00' AS ts, 1.50::DECIMAL(5,2) AS p FROM range(150)")
    return demo.Database(path, "CREATE TABLE t(x BIGINT, l BIGINT[], d DATE, p DECIMAL(5,2));")


def test_answer_runs_the_generated_sql(db):
    model = FakeModel("```sql\nSELECT x AS n, l, d, ts, p FROM t WHERE x < 2 ORDER BY x\n```")
    a = demo.answer(model, db, "first two?")
    assert model.seen == (db.schema, "first two?")
    assert a.sql == "SELECT x AS n, l, d, ts, p FROM t WHERE x < 2 ORDER BY x"
    assert a.columns == ["n", "l", "d", "ts", "p"]
    assert a.rows == [[0, "[0, 1]", "2025-01-01", "2025-01-01 10:30:00", 1.5],
                      [1, "[1, 1]", "2025-01-01", "2025-01-01 10:30:00", 1.5]]
    assert not a.error and not a.truncated
    assert not a.note and not model.sampling  # rows on the first try: no retry


def test_answer_caps_the_rows(db):
    a = demo.answer(FakeModel("SELECT x FROM t"), db, "all")
    assert len(a.rows) == demo.MAX_ROWS and a.truncated


@pytest.mark.parametrize("sql", ["DROP TABLE t", "SELECT 1; SELECT 2", "SELECT * FROM read_csv('/etc/passwd')"])
def test_answer_refuses_unsafe_sql(db, sql):
    a = demo.answer(FakeModel(sql), db, "q")
    assert a.error and not a.rows and not a.columns


def test_answer_reports_sql_errors(db):
    a = demo.answer(FakeModel("SELECT nope FROM t"), db, "q")
    assert "nope" in a.error and "\n" not in a.error
    assert "5 more tries did not return any rows" in a.note


def test_answer_retries_a_failed_query_and_takes_the_majority(db):
    model = FakeModel("SELECT nope FROM t", ["SELECT 7 AS a", "SELECT max(x) AS m FROM t", "DROP TABLE t",
                                             "SELECT x FROM t WHERE x < 0", "SELECT 149 AS m"])
    a = demo.answer(model, db, "largest x?")
    assert (a.sql, a.columns, a.rows, a.error) == ("SELECT max(x) AS m FROM t", ["m"], [[149]], "")
    assert "nope" in a.note and "2 of 5 new queries" in a.note and "Check the SQL" in a.note
    assert [s["seed"] for s in model.sampling] == [1, 2, 3, 4, 5]
    assert all(s["temperature"] == 1 for s in model.sampling)


def test_answer_retries_an_empty_result(db):
    a = demo.answer(FakeModel("SELECT x FROM t WHERE x < 0", ["SELECT x FROM t"] * 5), db, "q")
    assert "returned no rows" in a.note and "3 of 3 new queries" in a.note
    assert len(a.rows) == demo.MAX_ROWS and a.truncated


def test_answer_keeps_an_empty_result_when_the_retries_find_nothing(db):
    a = demo.answer(FakeModel("SELECT x FROM t WHERE x < 0"), db, "q")
    assert (a.columns, a.rows, a.error) == (["x"], [], "") and "5 more tries" in a.note


def test_votes_compare_more_rows_than_are_shown(db):
    big = "SELECT x FROM t ORDER BY x"  # 150 rows; the next differs only after the rows shown
    other = "SELECT CASE WHEN x > 140 THEN 0 ELSE x END AS x FROM t ORDER BY t.x"
    a = demo.answer(FakeModel("SELECT nope FROM t", [other, big, big, big, other]), db, "q")
    assert a.sql == big and "3 of 4" in a.note  # decided after four


def test_backend_is_greedy_unless_given_sampling_settings(monkeypatch):
    sent = []

    def fake_open(req, timeout):
        sent.append(json.loads(req.data))
        return io.BytesIO(b'{"choices": [{"message": {"content": "SELECT 1"}}]}')

    monkeypatch.setattr("urllib.request.urlopen", fake_open)
    model = demo.backend()
    assert model.generate("s", "q", "") == "SELECT 1"
    model.generate("s", "q", "", sampling={"temperature": 1.0, "seed": 3})
    assert sent[0]["temperature"] == 0 and "seed" not in sent[0]
    assert sent[1]["temperature"] == 1 and sent[1]["seed"] == 3
    assert sent[0]["messages"] == sent[1]["messages"]


def test_examples_are_baseline_questions():
    baseline = {(r["db"], r["question"]) for r in map(json.loads, (ROOT / "evals" / "baseline_v0.jsonl").open())}
    assert set(demo.EXAMPLES) == {"ecommerce", "flights", "hr", "web"}
    for name, questions in demo.EXAMPLES.items():
        assert all((name, q) in baseline for q in questions)


def _fake_release(tmp_path, content=b"#!/bin/sh\n"):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(f"llama-{demo.LLAMA_CPP_BUILD}/llama-server")
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))
    src = tmp_path / "release.tar.gz"
    src.write_bytes(buf.getvalue())
    return src


def test_llama_server_download_is_checked_and_cached(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_SERVER", raising=False)
    src = _fake_release(tmp_path)
    calls = []

    def fake_get(url, dest):
        calls.append(url)
        Path(dest).write_bytes(src.read_bytes())

    monkeypatch.setattr(demo.urllib.request, "urlretrieve", fake_get)
    monkeypatch.setattr(demo, "LLAMA_CPP_SHA256", hashlib.sha256(src.read_bytes()).hexdigest())
    binary = demo.llama_server(tmp_path / "cache")
    assert binary.read_bytes() == b"#!/bin/sh\n" and binary.stat().st_mode & 0o111
    assert demo.llama_server(tmp_path / "cache") == binary and calls == [demo.LLAMA_CPP_URL]

    monkeypatch.setattr(demo, "LLAMA_CPP_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="sha256"):
        demo.llama_server(tmp_path / "other")
    assert not (tmp_path / "other" / "llama.tar.gz").exists()


def test_env_vars_override_downloads(monkeypatch):
    monkeypatch.setenv("LLAMA_SERVER", "/opt/llama-server")
    monkeypatch.setenv("MODEL_PATH", "/models/m.gguf")
    assert demo.llama_server(Path("/nonexistent")) == Path("/opt/llama-server")
    assert demo.model_path() == Path("/models/m.gguf")

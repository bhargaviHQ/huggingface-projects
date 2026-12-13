import json

import pytest

from rl_study.sample import done_ids, label_for, parse_args


def test_label_for():
    assert label_for("base") == "base"
    assert label_for("bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora@run2") == "run2"
    assert label_for("bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo") == "duckdb-text2sql-qwen3.5-0.8b-grpo"


def test_parse_args_defaults_and_set_check():
    a = parse_args(["--model", "base"])
    assert (a.k, a.temperature, a.sets) == (16, 1.0, ["spider_val", "bird_hint"])
    assert parse_args(["--model", "base", "--sets", "bird_hint"]).sets == ["bird_hint"]
    with pytest.raises(SystemExit):
        parse_args(["--model", "base", "--sets", "spider_train"])


def test_done_ids(tmp_path):
    p = tmp_path / "s.jsonl"
    assert done_ids(p) == set() and done_ids(None) == set()
    p.write_text(json.dumps({"set": "bird_hint", "id": "bird_dev_0001"}) + "\n")
    assert done_ids(p) == {("bird_hint", "bird_dev_0001")}


def test_run_end_to_end_with_a_fake_model(tmp_path, monkeypatch):
    """The job's wiring (sets, prompts, sampling, scoring, files, resume) without a GPU or a model."""
    import sys
    import types

    import duckdb
    from text2sql import grpo, sft

    from rl_study import sample

    db = tmp_path / "t.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE t AS SELECT * FROM range(5) r(x)")
    exs = [{"id": f"q{i}", "db": "t", "db_path": str(db), "schema": "S", "question": f"Q{i}",
            "gold_sql": f"SELECT x FROM t WHERE x < {i + 1}", "ordered": False, "difficulty": "simple",
            "evidence": "hint"} for i in range(3)]
    fake_torch = types.SimpleNamespace(manual_seed=lambda s: None,
                                       cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(sample, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(sample, "load", lambda spec, base: (None, None))
    monkeypatch.setattr(sample, "load_set", lambda name: exs)
    prompts_seen = []
    monkeypatch.setattr(sft, "prompt_text", lambda tok, schema, q, ev="": prompts_seen.append(ev) or q)

    def fake_sample(model, tok, prompts, k, batch, max_new, temperature):
        # per question: the right query, one wrong query (all rows), then the right one repeated
        out = []
        for p in prompts:
            i = int(p[1:])
            right = f"```sql\nSELECT x FROM t WHERE x <= {i}\n```"
            out.append([right, "```sql\nSELECT x FROM t\n```"] + [right] * (k - 2))
        return out

    monkeypatch.setattr(grpo, "sample", fake_sample)
    out = sample.run(parse_args(["--model", "base", "--sets", "bird_hint", "--k", "4", "--chunk", "2"]))
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["q0", "q1", "q2"] and prompts_seen == ["hint"] * 3
    assert [(r["n_correct"], r["distinct_sql"]) for r in rows] == [(3, 2)] * 3
    summary = json.loads(out.with_suffix(".json").read_text())
    assert summary["sets"]["bird_hint"]["questions"] == 3

    # resuming skips what is done and appends only the missing questions
    out.write_text(out.read_text().splitlines()[0] + "\n")
    sample.run(parse_args(["--model", "base", "--sets", "bird_hint", "--k", "4", "--resume", str(out)]))
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["q0", "q1", "q2"]

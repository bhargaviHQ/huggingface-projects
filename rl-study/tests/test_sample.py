import json

import pytest

from rl_study.sample import (
    PartialPusher,
    done_ids,
    label_for,
    latest_partial,
    parse_args,
    remaining,
    sample_fitting,
)
from rl_study.data import subset


def test_remaining_with_a_subset_after_a_full_partial_run():
    """A full run stopped early, then continued with --subset: only subset questions not yet sampled
    are left, and questions of the other set do not count as done."""
    exs = [{"id": f"q{i}"} for i in range(20)]
    picked = subset(exs, 8, seed=0)
    done = {("spider_val", f"q{i}") for i in range(10)} | {("bird_hint", "q15")}
    left = remaining(picked, "spider_val", done)
    assert [ex["id"] for ex in left] == [ex["id"] for ex in picked if int(ex["id"][1:]) >= 10]
    assert remaining(picked, "bird_hint", set()) == picked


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


def test_partial_pusher_uploads_at_most_every_n_minutes():
    now, sent = [0.0], []
    p = PartialPusher(20, sent.append, clock=lambda: now[0])
    assert not p.maybe("f")
    now[0] = 19 * 60
    assert not p.maybe("f")
    now[0] = 20 * 60
    assert p.maybe("f") and sent == ["f"]
    now[0] = 30 * 60
    assert not p.maybe("f")  # the interval restarts at the last upload
    off = PartialPusher(0, sent.append, clock=lambda: 1e9)
    assert not off.maybe("f") and sent == ["f"]


def test_latest_partial_picks_the_newest_file_of_the_label():
    files = ["partial/samples_base_20261214-013814.jsonl", "partial/samples_base_20261215-141737.jsonl",
             "partial/samples_base_20261216-000000-smoke.jsonl", "partial/samples_base-2b_20261217-000000.jsonl",
             "partial/samples_base_20261214-013814_robust.jsonl", "samples/samples_base_20261218-000000.jsonl",
             "partial/samples_run2_20261219-000000.jsonl"]
    assert latest_partial(files, "base") == "partial/samples_base_20261215-141737.jsonl"
    assert latest_partial(files, "base-2b") == "partial/samples_base-2b_20261217-000000.jsonl"
    assert latest_partial(files, "grpo") is None


def test_resume_options_exclude_each_other():
    assert parse_args(["--model", "base", "--push"]).push_minutes == 10.0
    with pytest.raises(SystemExit):
        parse_args(["--model", "base", "--resume", "x.jsonl", "--resume-hub"])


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


def test_cancelled_run_resumes_from_the_hub_and_cleans_up(tmp_path, monkeypatch):
    """A run that ended early left partial/ on the Hub; --resume-hub continues it, progress is uploaded
    while it runs, and at the end the file goes to samples/ and the partial copy is deleted."""
    import sys
    import types

    import duckdb
    import huggingface_hub
    from text2sql import grpo, sft

    from rl_study import sample

    db = tmp_path / "t.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE t AS SELECT * FROM range(5) r(x)")
    exs = [{"id": f"q{i}", "db": "t", "db_path": str(db), "schema": "S", "question": f"Q{i}",
            "gold_sql": "SELECT 1", "ordered": False, "difficulty": "simple"} for i in range(5)]
    results = tmp_path / "results"
    results.mkdir()
    started = results / "samples_base_20261215-141737.jsonl"
    started.write_text(json.dumps({"set": "spider_val", "id": "q0", "label": "base"}) + "\n")

    hub = {f"partial/{started.name}": started.read_text()}
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        manual_seed=lambda s: None, cuda=types.SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(sample, "RESULTS", results)
    monkeypatch.setattr(sample, "load", lambda spec, base: (None, None))
    monkeypatch.setattr(sample, "load_set", lambda name: exs)
    monkeypatch.setattr(sample, "summarize", lambda records: {})
    monkeypatch.setattr(sample, "score_samples", lambda ex, sqls, timeout, guard: {"n": len(sqls), "n_correct": 0})
    monkeypatch.setattr(sft, "prompt_text", lambda tok, schema, q, ev="": q)
    monkeypatch.setattr(grpo, "sample", lambda m, t, prompts, k, *a: [["x"] * k for _ in prompts])
    monkeypatch.setattr(sample, "hub_files", lambda: list(hub))
    monkeypatch.setattr(sample, "fetch_partial", lambda label: started)
    uploads = []

    def upload_partial(p):
        uploads.append(len(p.read_text().splitlines()))
        hub[f"partial/{p.name}"] = p.read_text()

    monkeypatch.setattr(sample, "upload_partial", upload_partial)
    monkeypatch.setattr(huggingface_hub, "create_repo", lambda *a, **k: None)
    monkeypatch.setattr(huggingface_hub, "upload_file",
                        lambda path_or_fileobj, path_in_repo, **k: hub.__setitem__(path_in_repo, "done"))
    monkeypatch.setattr(huggingface_hub, "delete_file", lambda path, **k: hub.pop(path))
    progress = []

    class FakeClockPusher(sample.PartialPusher):
        def __init__(self, minutes, upload):
            ticks = iter(range(0, 100_000, 3000))  # 50 minutes pass between readings
            super().__init__(minutes, upload, clock=lambda: next(ticks))

        def maybe(self, path):
            progress.append(len(path.read_text().splitlines()))
            return super().maybe(path)

    monkeypatch.setattr(sample, "PartialPusher", FakeClockPusher)

    out = sample.run(parse_args(["--model", "base", "--sets", "spider_val", "--k", "2", "--chunk", "2",
                                 "--push", "--resume-hub"]))
    assert out == started
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == [f"q{i}" for i in range(5)]
    assert progress == [3, 5]  # q0 was already there; two chunks of the four missing questions
    assert uploads == [3, 5]  # 50 minutes pass between checks, so each one uploads
    assert hub == {f"samples/{started.name}": "done", "samples/samples_base_20261215-141737.json": "done"}


def test_a_failed_progress_upload_does_not_stop_the_run(tmp_path, capsys):
    from rl_study.sample import PartialPusher

    calls = []

    def upload(path):
        calls.append(path)
        if len(calls) == 1:
            raise ConnectionError("hub is down")

    ticks = iter([0, 700, 700, 1400, 1400])
    pusher = PartialPusher(10, upload, clock=lambda: next(ticks))
    assert not pusher.maybe(tmp_path) and "hub is down" in capsys.readouterr().out
    assert pusher.maybe(tmp_path) and len(calls) == 2


def test_retry_gives_up_only_after_the_last_try():
    from rl_study.sample import retry

    waits, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("down")
        return "ok"

    assert retry(flaky, sleep=waits.append) == "ok" and waits == [30.0, 60.0]
    with pytest.raises(ZeroDivisionError):
        retry(lambda: 1 / 0, tries=2, sleep=waits.append)


@pytest.mark.parametrize("pats, code", [(1, 1), (8, 0)])
def test_watchdog_ends_a_stuck_process_only(pats, code):
    """pats=1: no progress for longer than the limit. pats=8: slow in total, but always moving."""
    import subprocess
    import sys

    script = ("import time\nfrom rl_study.sample import Watchdog\nw = Watchdog(1.5 / 60)\n"
              f"for _ in range({pats}):\n    w.pat()\n    time.sleep({5 if pats == 1 else 0.3})\n"
              "w.stop()\ntime.sleep(2)\n")
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert r.returncode == code and ("Timeout" in r.stderr) == (code == 1)


class FakeGpu:
    """Fits `room` answers at once; longer prompts need more room (one unit per character)."""

    def __init__(self, room):
        self.room, self.calls, self.freed = room, [], 0

    def sample(self, prompts, k):
        self.calls.append((len(prompts), k))
        if len(prompts) * k * max(map(len, prompts)) > self.room:
            raise RuntimeError("CUDA out of memory. Tried to allocate 338.00 MiB.")
        return [[f"{p}{len(self.calls)}.{i}" for i in range(k)] for p in prompts]

    def free(self):
        self.freed += 1


def test_batches_that_fit_are_sampled_as_asked():
    gpu = FakeGpu(room=64)
    out = sample_fitting(gpu.sample, list("abcdef"), 16, 4, gpu.free)
    assert gpu.calls == [(4, 16), (2, 16)] and gpu.freed == 0
    assert [a[0][0] for a in out] == list("abcdef") and all(len(a) == 16 for a in out)


def test_a_batch_that_does_not_fit_is_halved_and_the_next_one_starts_full():
    gpu = FakeGpu(room=64)
    prompts = ["aa", "bb", "cc", "dd", "e", "f", "g", "h"]
    out = sample_fitting(gpu.sample, prompts, 16, 4, gpu.free)
    assert gpu.calls == [(4, 16), (2, 16), (2, 16), (4, 16)] and gpu.freed == 1
    assert [a[0].rstrip("0123456789.") for a in out] == prompts


def test_one_question_too_long_for_all_its_answers_gets_them_in_parts():
    gpu = FakeGpu(room=64)
    (answers,) = sample_fitting(gpu.sample, ["x" * 12], 16, 4, gpu.free)
    assert len(answers) == len(set(answers)) == 16
    assert gpu.calls == [(1, 16), (1, 8), (1, 4), (1, 4), (1, 8), (1, 4), (1, 4)]


def test_gives_up_when_one_answer_does_not_fit_and_on_other_errors():
    with pytest.raises(RuntimeError, match="out of memory"):
        sample_fitting(FakeGpu(room=1).sample, ["xx"], 4, 1)

    def broken(prompts, k):
        raise RuntimeError("shape mismatch")

    with pytest.raises(RuntimeError, match="shape"):
        sample_fitting(broken, ["a", "b"], 4, 2)

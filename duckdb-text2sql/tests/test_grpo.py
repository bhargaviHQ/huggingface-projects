import duckdb
import pytest

from text2sql.grpo import mixed, question_pool, sample_questions, scan_summary


def _parquet(path, rows):
    con = duckdb.connect()
    con.execute("CREATE TABLE t (id VARCHAR, db_id VARCHAR, question VARCHAR, sql VARCHAR, schema VARCHAR, "
                "ordered BOOLEAN, source VARCHAR)")
    con.executemany("INSERT INTO t VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute(f"COPY t TO '{path}' (FORMAT parquet)")


def test_question_pool_points_each_question_at_its_database(tmp_path):
    (tmp_path / "synth").mkdir()
    _parquet(tmp_path / "spider.parquet", [("spider_train_00000", "pets_1", "q?", "SELECT 1", "s", False, "spider")])
    _parquet(tmp_path / "synth" / "train.parquet",
             [("duckdb_train_00000", "music", "q2?", "SELECT 2", "s2", True, "duckdb_synth")])
    pool = question_pool(tmp_path / "spider.parquet", tmp_path / "dbs", tmp_path / "synth")
    assert [(q["id"], q["db_path"], q["ordered"]) for q in pool] == [
        ("spider_train_00000", str(tmp_path / "dbs" / "pets_1.duckdb"), False),
        ("duckdb_train_00000", str(tmp_path / "synth" / "databases" / "music.duckdb"), True)]
    assert pool[0]["gold_sql"] == "SELECT 1"


def test_sample_questions_is_reproducible():
    pool = [{"id": str(i)} for i in range(100)]
    assert sample_questions(pool, 10, 42) == sample_questions(pool, 10, 42)
    assert len(sample_questions(pool, 500, 42)) == 100


def _rec(i, source, n_correct, n=8):
    return {"id": i, "source": source, "n": n, "n_correct": n_correct,
            "rewards": [1.0] * n_correct + [0.1] * (n - n_correct)}


def test_only_mixed_questions_are_kept_for_training():
    scan = [_rec("a", "spider", 8), _rec("b", "spider", 0), _rec("c", "spider", 3), _rec("d", "duckdb_synth", 7)]
    assert mixed(scan) == ["c", "d"]
    s = scan_summary(scan)
    assert s["all"] == {"questions": 4, "always_right": 1, "never_right": 1, "mixed": 2,
                        "mean_reward": round((1.0 + 0.1 + (3 + 0.5) / 8 + (7 + 0.1) / 8) / 4, 3)}
    assert s["spider"]["questions"] == 3 and s["duckdb_synth"]["mixed"] == 1


def test_main_uses_one_gpu(monkeypatch):
    from text2sql import grpo

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("sys.argv", ["grpo", "scan", "--smoke"])
    monkeypatch.setattr(grpo, "scan_job", lambda cfg, push, skip: None)
    grpo.main()
    import os

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_read_scans_merges_files_and_keeps_the_later_record(tmp_path):
    import json

    from text2sql.grpo import Config, read_scans

    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("".join(json.dumps(_rec(i, "spider", 3)) + "\n" for i in ("x", "y")))
    b.write_text(json.dumps(_rec("y", "spider", 8)) + "\n" + json.dumps(_rec("z", "spider", 1)) + "\n")
    recs = read_scans([str(a), str(b)], Config())
    assert {r["id"]: r["n_correct"] for r in recs} == {"x": 3, "y": 8, "z": 1}
    assert mixed(recs) == ["x", "z"]


def test_heldout_accuracy_counts_only_the_heldout_questions():
    from text2sql.grpo import heldout_accuracy

    records = [{"set": "spider_val", "id": "a", "correct": True}, {"set": "spider_val", "id": "b", "correct": False},
               {"set": "spider_val", "id": "c", "correct": True}, {"set": "synth_val", "id": "a", "correct": False}]
    assert heldout_accuracy(records, {"a", "b"}) == {"heldout/spider_val": 50.0}


def test_cli_passes_checkpoint_options(monkeypatch):
    from text2sql import grpo

    seen = {}
    monkeypatch.setattr(grpo, "train_job", lambda cfg, scans, push, resume: seen.update(cfg=cfg, scans=scans,
                                                                                         resume=resume))
    monkeypatch.setattr("sys.argv", ["grpo", "train", "--scan", "a.jsonl", "--scan", "b.jsonl",
                                     "--max-steps", "600", "--checkpoint-every", "100", "--resume"])
    grpo.main()
    assert seen["scans"] == ["a.jsonl", "b.jsonl"] and seen["resume"]
    assert (seen["cfg"].max_steps, seen["cfg"].checkpoint_every) == (600, 100)
    assert seen["cfg"].checkpoint_repo != grpo.HUB_REPO


def test_cli_refuses_resume_without_checkpoints(monkeypatch):
    from text2sql import grpo

    monkeypatch.setattr("sys.argv", ["grpo", "train", "--scan", "a.jsonl", "--resume"])
    with pytest.raises(SystemExit):
        grpo.main()


@pytest.mark.parametrize("latest, resume, message", [(300, False, "add --resume"), (None, True, "no step-<N> tag")])
def test_a_run_neither_mixes_with_old_checkpoints_nor_resumes_from_none(monkeypatch, latest, resume, message):
    import sys
    from types import SimpleNamespace

    from text2sql import grpo

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setattr(grpo, "latest_checkpoint", lambda repo: latest)
    with pytest.raises(SystemExit, match=message):
        grpo.train_job(grpo.Config(checkpoint_every=100), [], push=True, resume=resume)

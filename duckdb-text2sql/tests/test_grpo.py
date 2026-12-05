import duckdb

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
    monkeypatch.setattr(grpo, "scan_job", lambda cfg, push: None)
    grpo.main()
    import os

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"

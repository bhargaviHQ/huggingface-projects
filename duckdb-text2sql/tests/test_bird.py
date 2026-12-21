import json
import sqlite3

import duckdb
import pytest

from text2sql import bird, spider
from text2sql.prompt import user_prompt

SCRIPT = """
    CREATE TABLE player (id INT, name TEXT, height REAL, rating INT, note TEXT, born TEXT);
    INSERT INTO player VALUES
        (1, 'Ada', 180.5, 70, 'x', '1990-01-02'), (2, 'Bo', 175, '', 7, '1991-03-04'),
        (3, 'Cy', NULL, 82, NULL, '1992-05-06'), (4, 'Di', 190.0, 82, 'y', NULL),
        (5, 'Ed', 170.25, 60, 'z', '1989-07-08');
    CREATE TABLE "team attr" (team_id INT, "build up speed" INT, blob_col BLOB);
    INSERT INTO "team attr" VALUES (1, 50, x'00ff'), (2, 60, x'01');
    CREATE TABLE empty_t (a INTEGER, b VARCHAR(20));
"""


@pytest.fixture
def sqlite_db(tmp_path):
    path = tmp_path / "football.sqlite"
    con = sqlite3.connect(path)
    con.executescript(SCRIPT)
    con.commit()
    con.close()
    return path


def _types(duck_path, table):
    with duckdb.connect(str(duck_path), read_only=True) as con:
        return dict(con.execute("SELECT column_name, data_type FROM information_schema.columns "
                                "WHERE table_name = ?", [table]).fetchall())


def test_streaming_copy_matches_in_memory_copy(sqlite_db, tmp_path):
    streamed, in_memory = tmp_path / "s.duckdb", tmp_path / "m.duckdb"
    bird.copy_sqlite_to_duckdb(sqlite_db, streamed, batch_rows=2)  # several batches per table
    spider.copy_sqlite_to_duckdb(sqlite_db, in_memory)
    for table in ("player", "team attr", "empty_t"):
        assert _types(streamed, table) == _types(in_memory, table)
        q = f'SELECT * FROM "{table}" ORDER BY ALL'
        assert spider._run(streamed, q) == spider._run(in_memory, q)


def test_streaming_copy_types(sqlite_db, tmp_path):
    duck = tmp_path / "s.duckdb"
    bird.copy_sqlite_to_duckdb(sqlite_db, duck, batch_rows=2)
    assert _types(duck, "player") == {"id": "BIGINT", "name": "VARCHAR", "height": "DOUBLE",
                                      "rating": "BIGINT", "note": "VARCHAR", "born": "VARCHAR"}
    assert _types(duck, "team attr")["blob_col"] == "BLOB"
    assert _types(duck, "empty_t") == {"a": "BIGINT", "b": "VARCHAR"}
    # a blank string in a numeric column is a missing value
    assert spider._run(duck, "SELECT rating FROM player WHERE id = 2") == [(None,)]


def test_build_keeps_evidence_and_rejects_ties(sqlite_db, tmp_path):
    raw = tmp_path / "raw"
    (raw / "dev_databases" / "football").mkdir(parents=True)
    sqlite_db.rename(raw / "dev_databases" / "football" / "football.sqlite")
    examples = [
        {"question_id": 0, "db_id": "football", "question": "Tallest player?",
         "evidence": "tallest refers to MAX(height)", "difficulty": "simple",
         "SQL": "SELECT name FROM player ORDER BY height DESC LIMIT 1"},
        {"question_id": 1, "db_id": "football", "question": "Best rated player?", "evidence": "",
         "difficulty": "moderate", "SQL": "SELECT name FROM player ORDER BY rating DESC LIMIT 1"},
        {"question_id": 2, "db_id": "football", "question": "Average build up speed?",
         "evidence": "", "difficulty": "simple", "SQL": 'SELECT AVG(`build up speed`) FROM `team attr`'},
        {"question_id": 3, "db_id": "football", "question": "Bad?", "evidence": "",
         "difficulty": "challenging", "SQL": "SELECT nope FROM player"},
    ]
    (raw / "dev.json").write_text(json.dumps(examples))
    out = tmp_path / "out"
    report = bird.build(raw, out)["validation"]
    assert report["total"] == 4
    # the tied LIMIT is rejected either as a tie or, when the engines break the tie differently,
    # as a mismatch
    status = dict(report["status"])
    assert status.pop("tie", 0) + status.pop("mismatch", 0) == 1
    assert status == {"verified": 2, "sqlite_error": 1}
    assert report["verified_by_difficulty"] == {"simple": 2}
    rows = spider._run(out / "databases" / "football.duckdb",
                       f"SELECT id, evidence, difficulty, source FROM '{out / 'validation.parquet'}' ORDER BY id")
    assert rows == [("bird_dev_0000", "tallest refers to MAX(height)", "simple", "bird"),
                    ("bird_dev_0002", "", "simple", "bird")]
    rejected = [json.loads(line) for line in (out / "validation_rejected.jsonl").read_text().splitlines()]
    assert {(r["id"], r["difficulty"]) for r in rejected} == {
        ("bird_dev_0001", "moderate"), ("bird_dev_0003", "challenging")}


def test_user_prompt_hint_is_optional():
    assert user_prompt("S", "Q") == "Schema:\nS\n\nQuestion: Q"
    assert user_prompt("S", "Q", "  ") == "Schema:\nS\n\nQuestion: Q"
    assert user_prompt("S", "Q", " x = MAX(y) ") == "Schema:\nS\n\nHint: x = MAX(y)\n\nQuestion: Q"


def test_bird_sets_share_questions_and_only_hinted_set_has_evidence(tmp_path):
    from text2sql.bird_eval import bird_sets

    rows = [{"id": f"bird_dev_{i:04d}", "db_id": "db", "schema": "S", "question": f"Q{i}", "sql": "SELECT 1",
             "ordered": False, "difficulty": "simple", "evidence": f"E{i}"} for i in range(5)]
    sets = bird_sets(rows, tmp_path, sample=3, seed=1)
    assert [e["id"] for e in sets["bird_dev"]] == [e["id"] for e in sets["bird_dev_hint"]]
    assert len(sets["bird_dev"]) == 3
    assert all("evidence" not in e for e in sets["bird_dev"])
    assert all(e["evidence"] == f"E{int(e['id'][-4:])}" for e in sets["bird_dev_hint"])
    assert sets["bird_dev"][0]["db_path"] == str(tmp_path / "db.duckdb")


def test_by_difficulty():
    from text2sql.bird_eval import by_difficulty

    recs = [{"set": "a", "difficulty": "simple", "correct": True},
            {"set": "a", "difficulty": "simple", "correct": False},
            {"set": "a", "difficulty": "challenging", "correct": True},
            {"set": "b", "difficulty": "simple", "correct": False}]
    assert by_difficulty(recs) == {"a": {"challenging": 100.0, "simple": 50.0}, "b": {"simple": 0.0}}


def test_build_recovers_text_numbers_only_when_asked(sqlite_db, tmp_path):
    raw = tmp_path / "raw"
    (raw / "dev_databases" / "football").mkdir(parents=True)
    sqlite_db.rename(raw / "dev_databases" / "football" / "football.sqlite")
    age = "SELECT name, STRFTIME('%Y', '2000-01-01') - STRFTIME('%Y', born) FROM player WHERE born IS NOT NULL"
    (raw / "dev.json").write_text(json.dumps([{"question_id": 0, "db_id": "football", "question": "Age in 2000?",
                                               "evidence": "", "difficulty": "simple", "SQL": age}]))
    v1 = bird.build(raw, tmp_path / "v1")["validation"]
    assert v1["status"] == {"duckdb_error": 1}
    report = bird.build(raw, tmp_path / "tn", text_numbers=True)["validation"]
    assert report["status"] == {"verified": 1}
    assert report["verified_with_rewrite"]["text_to_number"] == 1

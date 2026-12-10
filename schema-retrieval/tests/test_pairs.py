import json

from schema_retrieval import data, pairs


def _examples(concert_ddl):
    rows = [
        ("q1", "c", "Concerts per stadium?", "SELECT T2.Name, count(*) FROM concert AS T1 JOIN stadium AS T2 "
         "ON T1.Stadium_ID = T2.Stadium_ID GROUP BY T2.Name", concert_ddl),
        ("q2", "c", "How many singers?", "SELECT count(*) FROM singer", concert_ddl),
    ]
    return data.label(rows)[0]


def test_triplets(concert_ddl):
    rows = pairs.triplets(_examples(concert_ddl), negatives=2, query_prefix="q: ")
    q1 = [r for r in rows if r["id"] == "q1"]
    # 2 gold tables x 2 negatives; the other gold table is never a negative
    assert len(q1) == 4
    assert {r["positive"].split(":")[0] for r in q1} == {"concert", "stadium"}
    assert not {r["negative"].split(":")[0] for r in q1} & {"concert", "stadium"}
    q2 = [r for r in rows if r["id"] == "q2"]
    assert q2[0]["anchor"] == "q: How many singers?"
    assert q2[0]["positive"].startswith("singer: singer id, name, country")
    # the hardest negative is BM25's best non-gold table, which shares the word "singer"
    assert q2[0]["negative"].startswith("singer in concert:")


def test_cli(concert_ddl, tmp_path):
    data.write_jsonl(_examples(concert_ddl), tmp_path / "eval" / "spider_train.jsonl")
    rows = pairs.main(["--wide", "1", "--negatives", "1", "--data-dir", str(tmp_path)])
    saved = [json.loads(line) for line in (tmp_path / "train" / "triplets_wide1.jsonl").read_text().splitlines()]
    assert saved == rows and len(rows) == 3
    assert rows[0]["anchor"].startswith("Represent this sentence")  # bge-small's instruction by default

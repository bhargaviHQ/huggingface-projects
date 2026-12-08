import hashlib

import pytest

from schema_retrieval import data


def rows(ddl):
    return [
        ("q2", "concert_singer", "Average age of singers?", "SELECT avg(Age) FROM singer", ddl),
        ("q1", "concert_singer", "Concerts per stadium?",
         "SELECT T2.Name, count(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.Stadium_ID = T2.Stadium_ID "
         "GROUP BY T2.Name", ddl),
        ("q3", "concert_singer", "broken", "SELECT pet_type FROM singer", ddl),
        ("q4", "concert_singer", "How many singers?", "SELECT count(*) FROM singer", ddl),
    ]


def test_label_and_report(concert_ddl):
    examples, dropped = data.label(rows(concert_ddl))
    assert [e.id for e in examples] == ["q2", "q1", "q4"]
    assert dropped == {"unresolved": 1}
    assert examples[1].tables == ["concert", "stadium"]
    assert examples[1].columns == ["concert.stadium_id", "stadium.name", "stadium.stadium_id"]
    r = data.report(examples, dropped)
    assert r == {"examples": 3, "dropped": {"unresolved": 1}, "databases": 1,
                 "tables_per_database": {"mean": 4, "max": 4},
                 "gold_tables_per_question": {1: 2, 2: 1}, "questions_without_gold_columns": 1}


def test_jsonl_round_trip(concert_ddl, tmp_path):
    examples, _ = data.label(rows(concert_ddl))
    data.write_jsonl(examples, tmp_path / "x.jsonl")
    assert data.read_jsonl(tmp_path / "x.jsonl") == examples


def fake_download(monkeypatch, content):
    calls = []

    def fake(url, path):
        calls.append(url)
        path.write_bytes(content)

    monkeypatch.setattr(data.urllib.request, "urlretrieve", fake)
    return calls


def test_download_is_pinned_checked_and_cached(tmp_path, monkeypatch):
    monkeypatch.setitem(data.SHA256, "validation", hashlib.sha256(b"parquet").hexdigest())
    calls = fake_download(monkeypatch, b"parquet")
    p = data.download("validation", data_dir=tmp_path)
    assert p.read_bytes() == b"parquet" and p.parent.name == data.REVISION[:8]
    assert calls == [f"https://huggingface.co/datasets/bhargavis/spider-duckdb/resolve/{data.REVISION}"
                     "/data/validation.parquet"]
    data.download("validation", data_dir=tmp_path)
    assert len(calls) == 1


def test_download_rejects_a_changed_file(tmp_path, monkeypatch):
    fake_download(monkeypatch, b"something else")
    with pytest.raises(ValueError, match="SHA-256"):
        data.download("validation", data_dir=tmp_path)
    assert not list((tmp_path / "spider_duckdb").rglob("*.parquet"))


def test_revision_is_a_commit_not_a_tag():
    assert len(data.REVISION) == 40 and set(data.REVISION) <= set("0123456789abcdef")
    assert set(data.SHA256) == set(data.SPLITS)

import json
import re
import zipfile

import duckdb

from text2sql import hub

# placeholders the builders fill; anything like {train_total} left in a card is a bug
PLACEHOLDER = re.compile(r"\{(train|validation)_\w+\}|\{\w+_table\}")


def _split_report(**extra):
    base = {"total": 10, "status": {"verified": 8, "mismatch": 2}}
    return {**base, **extra}


def _fake_source(tmp_path, report):
    src = tmp_path / "src"
    (src / "databases").mkdir(parents=True)
    duckdb.connect(str(src / "databases" / "toy.duckdb")).execute("CREATE TABLE t AS SELECT 1 AS x").close()
    for split in hub.SPLITS:
        duckdb.sql(f"COPY (SELECT '{split}' AS id) TO '{src / f'{split}.parquet'}' (FORMAT parquet)")
    (src / "report.json").write_text(json.dumps(report))
    return src


def test_synth_card_and_files(tmp_path):
    split = _split_report(databases=["a"], verified_by_feature={"qualify": 3, "unnest": 5})
    out = hub.build_synth(_fake_source(tmp_path, {"train": split, "validation": split}), tmp_path / "out")
    card = (out / "README.md").read_text()
    assert not PLACEHOLDER.search(card)
    assert "| Rejected: tie (queries disagree) | 2 | 2 |" in card
    assert card.index("`unnest`") < card.index("`qualify`")  # most used feature first
    for split_name in hub.SPLITS:
        assert f"path: data/{split_name}.parquet" in card
        assert (out / "data" / f"{split_name}.parquet").exists()
    assert (out / "report.json").exists()
    assert zipfile.ZipFile(out / "databases.zip").namelist() == ["databases/toy.duckdb"]


def test_spider_card_fills_every_placeholder(tmp_path):
    split = _split_report(verified_by_method={"plain": 6, "typed": 2},
                          verified_with_rewrite={"like_to_ilike": 1})
    out = hub.build(_fake_source(tmp_path, {"train": split, "validation": split}), tmp_path / "out")
    card = (out / "README.md").read_text()
    assert not PLACEHOLDER.search(card)
    assert "| `like_to_ilike` | 1 | 1 |" in card


def test_bird_card_and_files(tmp_path):
    split = _split_report(verified_by_method={"plain": 8}, verified_with_rewrite={"readable_aliases": 5},
                          total_by_difficulty={"simple": 6, "moderate": 3, "challenging": 1},
                          verified_by_difficulty={"simple": 5, "moderate": 3})
    out = hub.build_bird(_fake_source(tmp_path, {"validation": split}), tmp_path / "out")
    card = (out / "README.md").read_text()
    assert not PLACEHOLDER.search(card)
    assert "8 examples (from 10)" in card
    assert "| challenging | 1 | 0 |" in card
    assert "| `readable_aliases` | 5 |" in card
    assert sorted(p.name for p in (out / "data").iterdir()) == ["validation.parquet"]
    assert zipfile.ZipFile(out / "databases.zip").namelist() == ["databases/toy.duckdb"]

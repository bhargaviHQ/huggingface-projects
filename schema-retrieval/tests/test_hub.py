import json
import re

import pyarrow.parquet as pq

from schema_retrieval import data, hub


def test_assemble(concert_ddl, tmp_path):
    rows = [("q1", "c", "How many singers?", "SELECT count(*) FROM singer", concert_ddl),
            ("q2", "c", "Stadium names?", "SELECT Name FROM stadium", concert_ddl)]
    examples, dropped = data.label(rows)
    report = {hub.report_key(name): data.report(examples, dropped) for name in hub.FILES.values()}
    assert set(report) == {"train", "validation", "wide5_validation", "wide10_validation"}  # as data.main writes it
    report["source"] = {"revision": "abc123"}
    for name in hub.FILES.values():
        data.write_jsonl(examples, tmp_path / "eval" / f"{name}.jsonl")
    (tmp_path / "eval" / "report.json").write_text(json.dumps(report))

    out = hub.assemble(tmp_path)
    t = pq.read_table(out / "wide10" / "validation.parquet").to_pylist()
    assert t[1]["tables"] == ["stadium"] and t[1]["columns"] == ["stadium.name"]
    card = (out / "README.md").read_text()
    assert "| `spider` | train | 2 | 1 | 4 / 4 |" in card
    assert "commit `abc123`" in card


def test_card_template_placeholders_are_all_filled():
    card = hub.CARD.read_text()
    assert set(re.findall(r"\{(\w+)\}", card)) == {"shape_table", "gold_sizes", "revision"}
    configs = re.findall(r"path: (\w+)/(\w+)\.parquet", card)
    assert sorted(configs) == sorted(hub.FILES)

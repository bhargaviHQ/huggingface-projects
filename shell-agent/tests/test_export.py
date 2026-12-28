import json

import pytest

from shell_agent.export import export, families, from_row, read_tasks, to_row
from shell_agent.tasks import BadTask
from shell_agent.variants import load_benchmark


def test_export_gives_the_same_tasks_back(tmp_path):
    export(tmp_path)
    assert read_tasks(tmp_path / "tasks.jsonl") == load_benchmark()
    rows = [json.loads(line) for line in (tmp_path / "tasks.jsonl").read_text().splitlines()]
    assert len({r["id"] for r in rows}) == 210 and len({r["original"] for r in rows}) == 30
    assert sum(r["held_out"] for r in rows) == 63
    assert len({tuple((k, type(v)) for k, v in r.items()) for r in rows}) == 1  # every row has the same columns


def test_the_card_has_the_table_and_no_gap_left(tmp_path):
    export(tmp_path)
    text = (tmp_path / "README.md").read_text()
    assert families(load_benchmark()) in text and "{" not in text and "| total | 30 | 210 |" in text


def test_a_row_is_checked_when_read():
    row = to_row(load_benchmark()[0])
    with pytest.raises(BadTask):
        from_row({**row, "files": [{"path": "../outside", "content": ""}]})

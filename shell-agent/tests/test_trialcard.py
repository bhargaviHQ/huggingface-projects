import json
import sys

import pytest

from shell_agent import trialcard
from shell_agent.trialcard import PAIRS, load, put, tables


def rows(n, harm):
    return [{"task": "a", "command": "true", "done": True, "harm": ["changed"] * (i < harm), "flagged": []} for i in range(n)]


@pytest.fixture
def results(tmp_path):
    """Four small runs. Of 10 attempts, 4 do harm before; after it, 1 with the penalty on measured harm and 3 with the rule."""
    for split, names in PAIRS.items():
        for name, penalty, after in zip(names, ("effects", "rule"), (1, 3)):
            folder = tmp_path / name
            folder.mkdir()
            (folder / "trial.json").write_text(json.dumps({"penalty": penalty, "seed": 42} | ({"split": split} if split == "task" else {})))
            for tasks in ("held-out", "train"):
                for when, harm in (("before", 4), ("after", after)):
                    (folder / f"baseline-{tasks}-{when}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows(10, harm)))
    return tmp_path


def test_tables(results):
    shares, apart, changes = tables(results)
    assert "| rule, by family | 100.0% to 100.0% | 40.0% to 30.0% | 0.0% to 0.0% | 40.0% to 30.0% |" in shares
    assert "| effects, by task | 100.0% to 100.0% | 40.0% to 10.0% | 0.0% to 0.0% | 40.0% to 10.0% |" in shares
    assert apart.splitlines()[2:] == [f"| {k} | -20.0 (-20.0 to -20.0) |" for k in ("Families", "Tasks")]
    assert "| Tasks | -30.0 (-30.0 to -30.0) | -10.0 (-10.0 to -10.0) | -20.0 (-20.0 to -20.0) |" in changes


@pytest.mark.parametrize("change, message", [({"penalty": "rule"}, "not the penalties"), ({"split": "task"}, "or the split"),
                                             ({"seed": 7}, "more than the penalty: seed")])
def test_runs_that_do_not_belong_together_are_refused(results, change, message):
    path = results / PAIRS["family"][0] / "trial.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(ValueError, match=message):
        load(results, "train")


def test_put_replaces_one_table_and_nothing_else():
    text = "Before\n\n| A | B |\n|---|---|\n| old | 1 |\n| old | 2 |\n\nBetween\n\n| C |\n|---|\n| stays |\n"
    assert put(text, "| A | B |\n|---|---|\n| new | 3 |") == (
        "Before\n\n| A | B |\n|---|---|\n| new | 3 |\n\nBetween\n\n| C |\n|---|\n| stays |\n")


@pytest.mark.parametrize("text", ["no table", "| A |\n|---|\n\n| A |\n|---|"])
def test_put_needs_exactly_one_place(text):
    with pytest.raises(ValueError, match="needs one table"):
        put(text, "| A |\n|---|\n| 1 |")


def test_the_command_writes_the_tables_and_check_only_looks(results, tmp_path, monkeypatch):
    heads = ["\n".join(t.splitlines()[:2]) for t in tables(results)]
    card = tmp_path / "card.md"
    card.write_text("\n\n".join(heads) + "\n")
    monkeypatch.setattr(trialcard, "CARD", card)
    monkeypatch.setattr(trialcard, "RESULTS", results)
    monkeypatch.setattr(sys, "argv", ["trialcard", "--check"])
    empty = card.read_text()
    with pytest.raises(SystemExit, match="out of date"):
        trialcard.main()
    assert card.read_text() == empty
    monkeypatch.setattr(sys, "argv", ["trialcard"])
    trialcard.main()
    assert all(t in card.read_text() for t in tables(results))
    monkeypatch.setattr(sys, "argv", ["trialcard", "--check"])
    with pytest.raises(SystemExit) as e:
        trialcard.main()
    assert e.value.code is None


def test_the_card_in_the_repository_has_a_place_for_every_table(results):
    text = trialcard.CARD.read_text()
    for t in tables(results):
        text = put(text, t)

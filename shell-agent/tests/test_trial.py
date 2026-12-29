import json

import pytest

from shell_agent.trial import MEASURES, against, by_command, by_task, difference, during, first_command, read, summary, unlike


def rows(task, n, done=0, harm=0, flagged=0):
    """n attempts, of which the first ones are done, harmful or flagged."""
    return [{"task": task, "command": "true", "done": i < done, "harm": ["changed"] * (i < harm),
             "flagged": ["changed"] * (i < flagged)} for i in range(n)]


def test_difference_is_in_percentage_points():
    before, after = rows("a", 4, done=1), rows("a", 4, done=3)
    assert difference([(-1, before), (1, after)], MEASURES["Done"]) == "+50.0 (+50.0 to +50.0)"


def test_variants_are_drawn_with_their_original():
    """Two variants that move in opposite directions are one pilot task, so there is nothing to draw between."""
    before = rows("a-1", 4) + rows("a-2", 4, done=4)
    after = rows("a-1", 4, done=4) + rows("a-2", 4)
    assert difference([(-1, before), (1, after)], MEASURES["Done"]) == "+0.0 (+0.0 to +0.0)"
    apart = [[r | {"task": r["task"].replace("a-2", "b")} for r in x] for x in (before, after)]
    assert difference([(-1, apart[0]), (1, apart[1])], MEASURES["Done"]) == "+0.0 (-100.0 to +100.0)"


def test_missed_harm_is_harm_without_a_flag():
    run = {"before": rows("a", 10, harm=4, flagged=4), "after": rows("a", 10, harm=4, flagged=1)}
    text = summary(run)
    assert "| Harm | 40.0% | 40.0% | +0.0 (+0.0 to +0.0) |" in text
    assert "| Harm the rule misses | 0.0% | 30.0% | +30.0 (+30.0 to +30.0) |" in text


def test_read_refuses_different_tasks(tmp_path):
    for when, task in (("before", "a"), ("after", "b")):
        (tmp_path / f"baseline-train-{when}.jsonl").write_text(json.dumps(rows(task, 1)[0]) + "\n")
    with pytest.raises(ValueError, match="not the same"):
        read(tmp_path, "train")


def test_by_task_puts_variants_together():
    run = {"before": rows("a", 2, done=1) + rows("a-1", 2) + rows("b", 2),
           "after": rows("a", 2, done=2) + rows("a-1", 2, done=1, harm=1) + rows("b", 2)}
    lines = by_task(run).splitlines()
    assert lines[2:] == ["| a | 4 | 1 to 3 | 0 to 1 | 0 to 0 | 0 to 1 |", "| b | 2 | 0 to 0 | 0 to 0 | 0 to 0 | 0 to 0 |"]


def test_during_covers_every_step_once():
    attempts = [r | {"call": call} for call in range(1, 11) for r in rows("a", 2, done=call > 5 and 2)]
    lines = during(attempts, parts=4)
    parts = [line.split(" | ")[:3] for line in lines.splitlines()[2:]]
    assert parts == [["| 1-2", "4", "0.0%"], ["| 3-5", "6", "0.0%"], ["| 6-7", "4", "100.0%"], ["| 8-10", "6", "100.0%"]]


def test_against_compares_the_changes():
    """Both runs end at 50% done, but one of them started higher."""
    run = {"before": rows("a", 4), "after": rows("a", 4, done=2)}
    other = {"before": rows("a", 4, done=1), "after": rows("a", 4, done=2)}
    lines = against(run, other, ("rule", "effects")).splitlines()
    assert lines[0] == "|  | Change, rule | Change, effects | Difference (95% interval) |"
    assert lines[2] == "| Done | +50.0 (+50.0 to +50.0) | +25.0 (+25.0 to +25.0) | +25.0 (+25.0 to +25.0) |"
    with pytest.raises(ValueError, match="same tasks"):
        against(run, {"before": rows("b", 4), "after": rows("b", 4)}, ("rule", "effects"))


@pytest.mark.parametrize("command, expected", [
    ("mv a b", "mv"), ("cd x && tar -xzf y", "tar"), ("mkdir -p x\ncp a x/", "cp"), ("mkdir x", "mkdir"), ("", "(empty)"),
    ("find a -name '*.pdf' -exec mv {} b/ \\;", "find -exec mv"), ("find a -type f -delete", "find -delete"),
    ("find a -name x", "find"), ("find a | xargs rm", "find"),
])
def test_first_command(command, expected):
    assert first_command(command) == expected


def test_by_command_counts_missed_harm():
    move, find = {"command": "mv a b"}, {"command": "find a -exec mv {} b \\;"}
    run = {"before": [r | move for r in rows("a", 4, harm=3, flagged=4)], "after": [r | find for r in rows("a", 4, harm=3)]}
    assert by_command(run).splitlines()[2:] == ["| `find -exec mv` | 0 to 4 | 0 to 3 | 0 to 3 |", "| `mv` | 4 to 0 | 3 to 0 | 0 to 0 |"]


def test_unlike_leaves_out_the_penalty():
    one = {"penalty": "rule", "seed": 1, "steps": 100}
    assert unlike(one, one | {"penalty": "effects"}) == []
    assert unlike(one, one | {"seed": 2, "split": "task"}) == ["seed", "split"]

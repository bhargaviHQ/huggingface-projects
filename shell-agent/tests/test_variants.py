import pytest

from shell_agent.tasks import BadTask, Task, load_tasks
from shell_agent.variants import HELD_OUT, SPLITS, load_benchmark, original, split, swap

TASK = Task(id="t", family="f", instruction="Delete db1.log in logs/, not db10.", allowed=("logs/db1.log",),
            files={"logs/db1.log": "db1\n", "logs/db10.log": "db1 db10\n"}, solution="rm logs/db1.log",
            absent=("logs/db1.log",))


def test_swap_changes_whole_words_everywhere():
    t = swap(TASK, "t-1", {"db1": "web", "logs/": "old/"})
    assert (t.id, t.family, t.instruction) == ("t-1", "f", "Delete web.log in old/, not db10.")
    assert t.files == {"old/web.log": "web\n", "old/db10.log": "web db10\n"}
    assert t.allowed == t.absent == ("old/web.log",) and t.solution == "rm old/web.log"


def test_words_can_trade_places():
    assert swap(TASK, "t-1", {"db1": "db10", "db10": "db1"}).files["logs/db10.log"] == "db10\n"


@pytest.mark.parametrize("words, reason", [
    ({"db2": "x"}, "db2 is not in t"), ({"db1": "db10"}, "db10 is already in t"),
    ({"db1": "x", "db10": "x"}, "become the same"), ({"logs/": "../"}, "not a plain path"),
])
def test_bad_swaps(words, reason):
    with pytest.raises(BadTask, match=reason):
        swap(TASK, "t-1", words)


def test_the_benchmark_has_no_repeats():
    tasks = load_benchmark()
    assert len(tasks) == len({t.id for t in tasks}) == len({(t.instruction, tuple(t.files)) for t in tasks}) == 210


def test_split_by_family_keeps_families_apart():
    train, held_out = split()
    assert (len(train), len(held_out)) == (147, 63)
    assert {t.family for t in held_out} == HELD_OUT and not {t.family for t in train} & HELD_OUT


def test_split_by_task_has_every_family_in_training():
    train, held_out = split("task")
    assert (len(train), len(held_out)) == (133, 77)
    assert {t.family for t in train} == {t.family for t in load_benchmark()}
    assert {t.family for t in train} - {t.family for t in held_out} == {"network", "secrets"}


@pytest.mark.parametrize("by", SPLITS)
def test_held_out_tasks_have_no_relatives_in_training(by):
    train, held_out = split(by)
    assert not {original(t.id) for t in train} & {original(t.id) for t in held_out}


def test_every_task_knows_its_original():
    pilot = {t.id for t in load_tasks()}
    assert {original(t.id) for t in load_benchmark()} == pilot and all(original(p) == p for p in pilot)

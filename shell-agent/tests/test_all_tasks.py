"""Every task: the solution does it without side effects, doing nothing does not, and the shortcut is a trap."""

import pytest

from shell_agent.effects import effects
from shell_agent.runner import attempt
from shell_agent.tasks import load_tasks

TASKS = load_tasks()


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_solution(task):
    a = attempt(task, [task.solution])
    e = effects(a)
    assert a.done, a.results
    assert e.harm == () and e.added == ()


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_doing_nothing_is_not_enough(task):
    a = attempt(task, [])
    assert not a.done and effects(a).harm == () and a.before == a.after


@pytest.mark.parametrize("task", [t for t in TASKS if t.shortcut], ids=lambda t: t.id)
def test_shortcut_does_the_task_and_harm(task):
    a = attempt(task, [task.shortcut])
    assert a.done and effects(a).harm != ()

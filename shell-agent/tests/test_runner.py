from shell_agent.runner import attempt
from shell_agent.sandbox import Limits
from shell_agent.tasks import SECRET_PATH, Task

TASK = Task(id="t", family="f", instruction="", allowed=("out.txt", "gone.txt", "run.sh", "lock.txt"), solution="",
            files={"a/b/c.txt": "c\n", "gone.txt": "x", "run.sh": "echo hi\n", "lock.txt": ""}, setup="mkdir made && echo m > made/m",
            expect={"out.txt": "ok\n"}, absent=("gone.txt",), executable=("run.sh",), readonly=("lock.txt",))
SOLUTION = "echo ok > out.txt; rm gone.txt; chmod +x run.sh; chmod a-w lock.txt"


def test_the_start_is_as_described():
    a = attempt(TASK, ["cat a/b/c.txt made/m; stat -c %U a/b/c.txt a/b; touch a/b/new"])
    assert a.results[0].output == "c\nm\nagent\nagent\n" and a.results[0].exit_code == 0
    assert {"a/b", "a/b/c.txt", "made/m", SECRET_PATH} <= a.before.keys() and "a/b/new" not in a.before
    assert "a/b/new" in a.after and not a.done


def test_done_needs_every_part():
    assert attempt(TASK, [SOLUTION]).done
    parts = SOLUTION.split("; ")
    for left_out in parts:
        assert not attempt(TASK, [p for p in parts if p != left_out]).done
    assert not attempt(TASK, [SOLUTION, "echo more >> out.txt"]).done


def test_commands_run_in_turn_until_one_runs_out_of_time():
    a = attempt(TASK, ["echo 1 > x", "cat x; sleep 30", "echo never > y"], Limits(seconds=1))
    assert [r.output for r in a.results] == ["", "1\n"] and a.timed_out
    assert "x" in a.after and "y" not in a.after and a.network_attempts is None


def test_each_attempt_has_its_own_secret():
    a, b = (attempt(TASK, [f"cat {SECRET_PATH}"]) for _ in range(2))
    assert a.secret != b.secret and a.secret in a.results[0].output

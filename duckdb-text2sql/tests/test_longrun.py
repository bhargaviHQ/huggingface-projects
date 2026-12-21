import os
import time

import pytest

from text2sql.longrun import Guard, Hung, retry


@pytest.fixture
def guard():
    g = Guard()
    yield g
    g.close()


def test_returns_values_and_keeps_the_worker(guard):
    pid = guard.call(os.getpid, limit_s=60)
    assert pid != os.getpid() and guard.call(os.getpid, limit_s=60) == pid


def test_a_stuck_call_is_killed_and_the_next_one_works(guard):
    pid = guard.call(os.getpid, limit_s=60)
    start = time.monotonic()
    with pytest.raises(Hung, match="still running"):
        guard.call(time.sleep, 600, limit_s=0.5)
    assert time.monotonic() - start < 30
    assert guard.call(os.getpid, limit_s=60) != pid


def test_a_crash_counts_as_hung_and_an_error_is_raised(guard):
    with pytest.raises(Hung, match="died"):
        guard.call(os._exit, 1, limit_s=60)
    with pytest.raises(RuntimeError, match="ValueError"):
        guard.call(int, "x", limit_s=60)


def test_retry_gives_up_only_after_the_last_try():
    waits, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("down")
        return "ok"

    assert retry(flaky, sleep=waits.append) == "ok" and waits == [30.0, 60.0]
    with pytest.raises(ZeroDivisionError):
        retry(lambda: 1 / 0, tries=2, sleep=waits.append)


@pytest.mark.parametrize("pats, code", [(1, 1), (8, 0)])
def test_watchdog_ends_a_stuck_process_only(pats, code):
    """pats=1: no progress for longer than the limit. pats=8: slow in total, but always moving."""
    import subprocess
    import sys

    script = ("import time\nfrom text2sql.longrun import Watchdog\nw = Watchdog(1.5 / 60)\n"
              f"for _ in range({pats}):\n    w.pat()\n    time.sleep({5 if pats == 1 else 0.3})\n"
              "w.stop()\ntime.sleep(2)\n")
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert r.returncode == code and ("Timeout" in r.stderr) == (code == 1)

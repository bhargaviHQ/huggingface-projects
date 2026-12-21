"""Protection for GPU jobs that run for hours unattended (GRPO here, sampling in ../rl-study).

Guard runs a function in a worker process that is killed when it takes too long; Watchdog ends a run
that has stopped moving; retry repeats an upload that failed.

run_query's timeout asks DuckDB to stop, and parsing with sqlglot has no timeout at all. A query that
gets past both stops the whole run: two Kaggle sessions sampling the base model hung while scoring the
same 32 BIRD questions, one of them for 11 hours. Killing a process works whatever it is stuck in.
"""

from __future__ import annotations

import faulthandler
import multiprocessing as mp
import sys
import time

START_S = 60.0  # allowance on top of a call's own timeouts: starting a worker, imports, a slow disk


class Hung(Exception):
    """The call was still running at its limit, or took the worker down with it."""


def _serve(conn) -> None:
    while True:
        try:
            fn, args = conn.recv()
        except EOFError:
            return
        try:
            reply = (True, fn(*args))
        except Exception as e:  # noqa: BLE001 - raised again in the parent
            reply = (False, RuntimeError(f"{type(e).__name__}: {e}"))
        conn.send(reply)


class Guard:
    """call(fn, *args, limit_s=...) returns fn(*args) from a worker, which is kept between calls (so
    its caches are too) and replaced after a kill. fn must be importable and its arguments picklable."""

    def __init__(self):
        self._ctx = mp.get_context("spawn")  # the parent holds a CUDA context, which fork would break
        self._proc = self._conn = None

    def _start(self) -> None:
        self._conn, child = self._ctx.Pipe()
        self._proc = self._ctx.Process(target=_serve, args=(child,), daemon=True)
        self._proc.start()
        child.close()

    def call(self, fn, *args, limit_s: float):
        if self._proc is None:
            self._start()
        try:
            self._conn.send((fn, args))
            if not self._conn.poll(limit_s):
                raise Hung(f"{fn.__name__} still running after {limit_s:g} s")
            ok, value = self._conn.recv()
        except (EOFError, BrokenPipeError, ConnectionResetError) as e:
            self.close()
            raise Hung(f"the worker died in {fn.__name__}") from e
        except Hung:
            self.close()
            raise
        if not ok:
            raise value
        return value

    def close(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.join()
            self._conn.close()
            self._proc = self._conn = None


class Watchdog:
    """Ends the process if pat() is not called for `minutes` (0 = never). It runs on a timer outside
    Python, so it also works when Python itself is stuck."""

    def __init__(self, minutes: float):
        self.seconds = minutes * 60

    def pat(self) -> None:
        if self.seconds > 0:
            faulthandler.dump_traceback_later(self.seconds, exit=True, file=sys.__stderr__)

    def stop(self) -> None:
        faulthandler.cancel_dump_traceback_later()


def retry(fn, tries: int = 5, wait_s: float = 30.0, sleep=time.sleep):
    """For uploads after hours of GPU time: a short network problem should not lose them."""
    for i in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries:
                raise
            print(f"try {i} of {tries} failed: {type(e).__name__}: {e}", flush=True)
            sleep(wait_s * i)

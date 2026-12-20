"""Run a function in a worker process that is killed when it takes too long.

run_query's timeout asks DuckDB to stop, and parsing with sqlglot has no timeout at all. A query that
gets past both stops the whole run: two Kaggle sessions sampling the base model hung while scoring the
same 32 BIRD questions, one of them for 11 hours. Killing a process works whatever it is stuck in.
"""

from __future__ import annotations

import multiprocessing as mp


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

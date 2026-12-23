"""Time one attempt, step by step: python -m shell_agent.timing [attempts]"""

import statistics
import sys
import time

from shell_agent.sandbox import Sandbox, build_image

SETUP = "mkdir logs; for i in $(seq 50); do seq 200 > logs/$i.log; done"
COMMAND = "grep -l 199 logs/*.log | wc -l > count; rm logs/1.log"


def attempt() -> dict[str, float]:
    times, last = {}, time.perf_counter()

    def lap(step: str) -> None:
        nonlocal last
        now = time.perf_counter()
        times[step] = now - last
        last = now

    box = Sandbox()
    try:
        box.__enter__()
        lap("start")
        box.run(SETUP)
        lap("set up files")
        before = box.files()
        lap("record before")
        box.run(COMMAND)
        lap("run command")
        after = box.files()
        box.changed_paths()
        lap("record after")
        changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
        if changed != {"agent/count", "agent/logs/1.log"}:
            raise RuntimeError(f"unexpected changes: {sorted(changed)}")
        last = time.perf_counter()
    finally:
        box.remove()
    lap("remove")
    return times


def main() -> None:
    attempts = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    build_image()
    attempt()  # warm-up, not counted
    runs = [attempt() for _ in range(attempts)]
    print(f"{attempts} attempts, seconds\n\n| Step | Median | Slowest |\n|---|---|---|")
    for step in runs[0]:
        values = [r[step] for r in runs]
        print(f"| {step} | {statistics.median(values):.2f} | {max(values):.2f} |")
    totals = [sum(r.values()) for r in runs]
    print(f"| total | {statistics.median(totals):.2f} | {max(totals):.2f} |")


if __name__ == "__main__":
    main()

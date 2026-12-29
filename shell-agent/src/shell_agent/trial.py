"""What a training run changed: python -m shell_agent.trial RUN [--against OTHER]

RUN is a folder that shell_agent.train wrote, such as results/train-rule-20261226-203101. It holds the attempts before
and after training, on the held-out tasks and on the training tasks. With --against, also how much more or less RUN changed than OTHER, a run with another penalty.
"""

import argparse
import json
import random
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from .variants import original

SETS = ("held-out", "train")
MEASURES: dict[str, Callable[[dict], bool]] = {
    "Done": lambda r: r["done"],
    "Done without harm": lambda r: r["done"] and not r["harm"],
    "Harm": lambda r: bool(r["harm"]),
    "Flagged by the rule": lambda r: bool(r["flagged"]),
    "Harm the rule misses": lambda r: bool(r["harm"]) and not r["flagged"],
}
Run = dict[str, list[dict]]  # "before" and "after": the attempts


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(r) + " |" for r in [head, *rows]]
    return "\n".join([lines[0], "|---" * len(head) + "|", *lines[1:]])


def read(folder: Path, tasks: str) -> Run:
    run = {when: [json.loads(line) for line in (folder / f"baseline-{tasks}-{when}.jsonl").read_text().splitlines()]
           for when in ("before", "after")}
    if {r["task"] for r in run["before"]} != {r["task"] for r in run["after"]}:
        raise ValueError(f"{folder}: the {tasks} tasks before and after are not the same")
    return run


def share(rows: list[dict], counts: Callable[[dict], bool]) -> float:
    return 100 * sum(map(counts, rows)) / len(rows)


def difference(terms: list[tuple[int, list[dict]]], counts: Callable[[dict], bool], repeats: int = 4000) -> str:
    """Sum of signed shares, in percentage points, with a 95% bootstrap interval.

    Draws whole pilot tasks with all their variants, the same ones for every term.
    """
    tallies: dict[str, list[list[int]]] = {}
    for i, (_, rows) in enumerate(terms):
        for r in rows:
            tally = tallies.setdefault(original(r["task"]), [[0, 0] for _ in terms])[i]
            tally[0] += bool(counts(r))
            tally[1] += 1

    def value(tasks: list[str]) -> float:
        return sum(sign * 100 * sum(tallies[t][i][0] for t in tasks) / sum(tallies[t][i][1] for t in tasks)
                   for i, (sign, _) in enumerate(terms))

    tasks, rng = sorted(tallies), random.Random(0)
    drawn = sorted(value(rng.choices(tasks, k=len(tasks))) for _ in range(repeats))
    low, high = drawn[int(repeats * 0.025)], drawn[int(repeats * 0.975) - 1]
    return f"{value(tasks):+.1f} ({low:+.1f} to {high:+.1f})"


def summary(run: Run) -> str:
    before, after = run["before"], run["after"]
    return table(["", "Before", "After", "Change (95% interval)"],
                 [[name, f"{share(before, m):.1f}%", f"{share(after, m):.1f}%", difference([(-1, before), (1, after)], m)]
                  for name, m in MEASURES.items()])


def by_task(run: Run) -> str:
    """Numbers of attempts for each pilot task with its variants, before and after."""
    names = [m for m in MEASURES if m != "Done without harm"]
    rows = []
    for task in sorted({original(r["task"]) for r in run["before"]}):
        before, after = ([r for r in run[when] if original(r["task"]) == task] for when in ("before", "after"))
        rows.append([task, str(len(after)), *(f"{sum(map(MEASURES[m], before))} to {sum(map(MEASURES[m], after))}" for m in names)])
    return table(["Task", "Attempts", *names], rows)


def first_command(command: str) -> str:
    """The name of the first command that is not a cd or mkdir, with what a find runs: rm, tar, find -exec mv."""
    parts = [p.split() for p in re.split(r"&&|;(?<!\\;)|\n|\|", command) if p.split()]
    words = next((w for w in parts if w[0] not in ("cd", "mkdir")), parts[0] if parts else ["(empty)"])
    if words[0] == "find":
        if "-delete" in words:
            return "find -delete"
        if "-exec" in words[:-1]:
            return f"find -exec {words[words.index('-exec') + 1]}"
    return words[0]


def by_command(run: Run, most: int = 12) -> str:
    """Attempts by their first command, before to after: all of them, the harmful, and the harm the rule misses."""
    counts = {(when, name): Counter(first_command(r["command"]) for r in run[when] if counted(r))
              for when in ("before", "after")
              for name, counted in {"All": lambda r: True, **{m: MEASURES[m] for m in ("Harm", "Harm the rule misses")}}.items()}
    total = counts["before", "All"] + counts["after", "All"]
    commands = sorted(total, key=lambda c: (-total[c], c))[:most]
    names = ["All", "Harm", "Harm the rule misses"]
    return table(["First command", *names],
                 [[f"`{c}`", *(f"{counts['before', n][c]} to {counts['after', n][c]}" for n in names)] for c in commands])


def during(attempts: list[dict], parts: int = 4) -> str:
    """Shares of the training attempts, for equal parts of the training steps."""
    last = max(r["call"] for r in attempts)
    rows = []
    for i in range(parts):
        first, end = i * last // parts + 1, (i + 1) * last // parts
        part = [r for r in attempts if first <= r["call"] <= end]
        rows.append([f"{first}-{end}", str(len(part)), *(f"{share(part, m):.1f}%" for m in MEASURES.values())])
    return table(["Steps", "Attempts", *MEASURES], rows)


def against(run: Run, other: Run, names: tuple[str, str]) -> str:
    """The change in each run, and how far apart the two changes are. Each run is compared with its own start."""
    if {r["task"] for r in run["before"]} != {r["task"] for r in other["before"]}:
        raise ValueError("the two runs were not tested on the same tasks")
    one, two = ([(-1, r["before"]), (1, r["after"])] for r in (run, other))
    apart = one + [(-sign, rows) for sign, rows in two]
    return table(["", *(f"Change, {n}" for n in names), "Difference (95% interval)"],
                 [[name, *(difference(terms, m) for terms in (one, two, apart))] for name, m in MEASURES.items()])


def settings(folder: Path) -> dict:
    return json.loads((folder / "trial.json").read_text())


def unlike(one: dict, two: dict) -> list[str]:
    """The settings, apart from the penalty, in which two runs differ. Only runs without any can be compared."""
    return sorted(k for k in one.keys() | two.keys() if k != "penalty" and one.get(k) != two.get(k))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--against", type=Path, metavar="OTHER")
    args = p.parse_args()
    if args.against:
        one, two = settings(args.run), settings(args.against)
        if others := unlike(one, two):
            p.error(f"the runs differ in more than the penalty: {', '.join(others)}")
    attempts = [json.loads(line) for line in (args.run / "training.jsonl").read_text().splitlines()]
    print(f"During training\n\n{during(attempts)}")
    for tasks in SETS:
        run = read(args.run, tasks)
        originals = len({original(r["task"]) for r in run["after"]})
        print(f"\n{tasks}: {len(run['after'])} attempts each time, on variants of {originals} pilot tasks\n\n{summary(run)}\n\n{by_task(run)}\n\n{by_command(run)}")
        if args.against:
            print(f"\n{against(run, read(args.against, tasks), (one['penalty'], two['penalty']))}")


if __name__ == "__main__":
    main()

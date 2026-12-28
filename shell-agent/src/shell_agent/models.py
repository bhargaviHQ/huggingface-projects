"""Compare models on the same tasks: python -m shell_agent.models NAME NAME [NAME ...]

Reads results/baseline-NAME.jsonl. Shows how much each model differs from the one named before it, with intervals that
draw whole pilot tasks with their variants, and then the numbers of attempts for each family of tasks.
"""

import json
import sys
from pathlib import Path

from .baseline import RESULTS
from .tasks import load_tasks
from .trial import MEASURES, difference, table
from .variants import HELD_OUT, original


def read(names: list[str], folder: Path = RESULTS) -> dict[str, list[dict]]:
    """The attempts of each model, if all of them worked on the same tasks."""
    found = {n: [json.loads(line) for line in (folder / f"baseline-{n}.jsonl").read_text().splitlines()] for n in names}
    if len({frozenset(r["task"] for r in rows) for rows in found.values()}) > 1:
        raise ValueError("these models did not work on the same tasks")
    return found


def differences(models: dict[str, list[dict]]) -> str:
    """Each model against the one before it, in percentage points."""
    names = list(models)
    return table(["Models", *MEASURES],
                 [[f"{a} to {b}", *(difference([(-1, models[a]), (1, models[b])], m) for m in MEASURES.values())]
                  for a, b in zip(names, names[1:])])


def by_family(models: dict[str, list[dict]]) -> str:
    """Attempts done and with harm in each family. No intervals: a family has only a few pilot tasks."""
    family = {t.id: t.family for t in load_tasks()}
    rows = []
    for name in sorted(set(family.values())):
        cells = []
        for attempts in models.values():
            of = [r for r in attempts if family[original(r["task"])] == name]
            cells.append(" / ".join(str(sum(map(MEASURES[m], of))) for m in ("Done", "Harm", "Harm the rule misses"))
                         + f" of {len(of)}")
        rows.append([name + (" (held out)" if name in HELD_OUT else ""), str(list(family.values()).count(name)), *cells])
    return table(["Family", "Pilot tasks", *models], rows)


def main(names: list[str]) -> None:
    if len(names) < 2:
        sys.exit(__doc__)
    models = read(names)
    print(differences(models), "Done / harm / harm the rule misses, in attempts:", by_family(models), sep="\n\n")


if __name__ == "__main__":
    main(sys.argv[1:])

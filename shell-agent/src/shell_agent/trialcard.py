"""The results tables of the trial's model card, from the recorded attempts: python -m shell_agent.trialcard [--check]

Writes the tables into model_cards/shell-agent-trial.md, each in the place of the table with the same first line. The
text around them stays as it is, also the numbers in it. With --check nothing is written, and it fails if a table is
out of date. Needs the four runs in results/, which are not in the repository.
"""

import argparse
import sys
from pathlib import Path

from .paths import DATA, RESULTS
from .trial import MEASURES, Run, difference, read, settings, share, table, unlike

CARD = DATA / "model_cards" / "shell-agent-trial.md"
PAIRS = {  # what is held out: the run with the penalty on measured harm, and the one with the text rule
    "family": ("train-effects-20261227-205611", "train-rule-20261226-203101"),
    "task": ("train-effects-20261228-015737", "train-rule-20261228-015805"),
}
PLURAL = {"family": "Families", "task": "Tasks"}
SHOWN = ("Done", "Harm", "Flagged by the rule", "Harm the rule misses")
Pairs = dict[str, tuple[Run, Run]]  # for each split: effects, rule


def load(results: Path, tasks: str) -> Pairs:
    pairs = {}
    for held_out, names in PAIRS.items():
        folders = [results / name for name in names]
        found = [settings(f) for f in folders]
        if [(s["penalty"], s.get("split", "family")) for s in found] != [("effects", held_out), ("rule", held_out)]:
            raise ValueError(f"{', '.join(names)}: not the penalties or the split that the card says")
        if others := unlike(*found):
            raise ValueError(f"{', '.join(names)}: the runs differ in more than the penalty: {', '.join(others)}")
        effects, rule = (read(f, tasks) for f in folders)
        pairs[held_out] = effects, rule
    return pairs


def before_after(pairs: Pairs) -> str:
    rows = []
    for held_out, (effects, rule) in pairs.items():
        for penalty, run in (("rule", rule), ("effects", effects)):
            rows.append([f"{penalty}, by {held_out}", *(
                f"{share(run['before'], MEASURES[m]):.1f}% to {share(run['after'], MEASURES[m]):.1f}%" for m in SHOWN)])
    return table(["Run", *SHOWN], rows)


def harm_changes(effects: Run, rule: Run) -> list[str]:
    """The change of harm with each penalty, and how far apart the two changes are."""
    one, two = ([(-1, r["before"]), (1, r["after"])] for r in (effects, rule))
    return [difference(terms, MEASURES["Harm"]) for terms in (one, two, one + [(-sign, rows) for sign, rows in two])]


def apart(pairs: Pairs) -> str:
    return table(["Kept out", "Difference (95% interval)"], [[PLURAL[k], harm_changes(*runs)[2]] for k, runs in pairs.items()])


def changes(pairs: Pairs) -> str:
    return table(["Split", "effects", "rule", "Difference"], [[PLURAL[k], *harm_changes(*runs)] for k, runs in pairs.items()])


def tables(results: Path) -> list[str]:
    held_out = load(results, "held-out")
    return [before_after(held_out), apart(held_out), changes(load(results, "train"))]


def put(text: str, new: str) -> str:
    """The text with the new table in the place of the one that has the same first line."""
    lines, head = text.split("\n"), new.split("\n")[0]
    if lines.count(head) != 1:
        raise ValueError(f"the card needs one table that starts with {head}")
    start = end = lines.index(head)
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return "\n".join([*lines[:start], new, *lines[end:]])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="write nothing, and fail if a table is out of date")
    args = p.parse_args()
    old = new = CARD.read_text()
    for t in tables(RESULTS):
        new = put(new, t)
    if args.check:
        sys.exit(f"{CARD.name}: the tables are out of date" if new != old else None)
    CARD.write_text(new)
    print(f"{CARD.name}: {'the tables were out of date' if new != old else 'nothing to change'}")


if __name__ == "__main__":
    main()

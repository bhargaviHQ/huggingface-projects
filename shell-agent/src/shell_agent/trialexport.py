"""The records of the training trial, ready to publish: python -m shell_agent.trialexport [FOLDER]

Copies the settings, the trainer's log and every attempt of the four runs, and the model card as README.md. The model
sometimes wrote e-mail addresses, which may be real ones, so they are replaced with [email]. It stops if something
looks like an access token, if the card's tables are out of date, or if the card gives another number of attempts with
addresses. Nothing is uploaded. The adapters are not copied: they are only in the Hub repository.
"""

import json
import re
import sys
from pathlib import Path

from .paths import DATA, RESULTS
from .trialcard import CARD, PAIRS, put, tables

FOLDER = DATA / "data" / "hf" / "shell-agent-trial"
FILES = ("trial.json", "history.json")
ATTEMPTS = ("training.jsonl", *(f"baseline-{tasks}-{when}.jsonl" for tasks in ("held-out", "train") for when in ("before", "after")))
EMAIL = re.compile(r"[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
TOKEN = re.compile(r"hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY")


def mask(command: str) -> str:
    return EMAIL.sub("[email]", command)


def masked(lines: list[str]) -> tuple[list[str], int]:
    """The attempts without e-mail addresses, and in how many there were any. The other lines stay as they are."""
    out = []
    for line in lines:
        row = json.loads(line)
        command = mask(row["command"])
        out.append(line if command == row["command"] else json.dumps(row | {"command": command}))
    return out, sum(a != b for a, b in zip(lines, out))


def checked_card(results: Path, with_email: int) -> str:
    text = CARD.read_text()
    for t in tables(results):
        if put(text, t) != text:
            raise ValueError("the card's tables are out of date: run python -m shell_agent.trialcard")
    if f"e-mail addresses in {with_email} attempts" not in text:
        raise ValueError(f"the card does not say that there were e-mail addresses in {with_email} attempts")
    return text


def export(results: Path, folder: Path) -> int:
    """Checks everything before it writes the first file. Returns the number of attempts that were masked."""
    texts, with_email = {}, 0
    for run in sorted(name for pair in PAIRS.values() for name in pair):
        for name in FILES:
            texts[Path(run, name)] = (results / run / name).read_text()
        for name in ATTEMPTS:
            lines, n = masked((results / run / name).read_text().splitlines())
            texts[Path(run, name)] = "".join(line + "\n" for line in lines)
            with_email += n
    for path, text in texts.items():
        if TOKEN.search(text):
            raise ValueError(f"{path} has something that looks like an access token")
    texts[Path("README.md")] = checked_card(results, with_email)
    if others := {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()} - texts.keys():
        raise ValueError(f"{folder} has other files in it, such as {min(others)}")
    for path, text in texts.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(text)
    return with_email


if __name__ == "__main__":
    to = Path(sys.argv[1]) if len(sys.argv) > 1 else FOLDER
    print(f"{export(RESULTS, to)} attempts masked, four runs and the card in {to}")

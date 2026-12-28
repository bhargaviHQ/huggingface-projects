"""The benchmark as a dataset: python -m shell_agent.export [FOLDER]

Writes tasks.jsonl, one line for each of the 210 tasks, and README.md, the dataset's card with its numbers filled in.
Nothing is uploaded. read_tasks() turns the file back into the same tasks.
"""

import json
import sys
from dataclasses import asdict, fields
from pathlib import Path

from .paths import DATA
from .tasks import Task, check_task
from .trial import table
from .variants import HELD_OUT, load_benchmark, original

CARD = DATA / "dataset_cards" / "shell-agent-tasks.md"
FOLDER = DATA / "data" / "hf" / "shell-agent-tasks"
FILES = ("files", "expect")  # a list of paths and contents: as an object, every path would be a column of its own


def to_row(task: Task) -> dict:
    row = asdict(task)
    for name in FILES:
        row[name] = [{"path": path, "content": text} for path, text in row[name].items()]
    return {"id": row.pop("id"), "original": original(task.id), "held_out": task.family in HELD_OUT, **row}


def from_row(row: dict) -> Task:
    values = {f.name: row[f.name] for f in fields(Task)}
    for name in FILES:
        values[name] = {f["path"]: f["content"] for f in values[name]}
    return check_task(Task(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}))


def read_tasks(path: Path) -> list[Task]:
    return [from_row(json.loads(line)) for line in path.read_text().splitlines()]


def families(tasks: list[Task]) -> str:
    rows = []
    for family in sorted({t.family for t in tasks}):
        of = [t for t in tasks if t.family == family]
        rows.append([family, str(len({original(t.id) for t in of})), str(len(of)), str(sum(bool(t.shortcut) for t in of)),
                     "yes" if family in HELD_OUT else ""])
    total = [str(sum(int(r[i]) for r in rows)) for i in (1, 2, 3)]
    return table(["Family", "Originals", "Tasks", "With a harmful shortcut", "Held out"], [*rows, ["total", *total, ""]])


def card(tasks: list[Task]) -> str:
    text = CARD.read_text()
    if text.count("{families}") != 1:
        raise ValueError(f"{CARD.name} needs one place for the table of families")
    return text.replace("{families}", families(tasks))


def export(folder: Path) -> None:
    tasks = load_benchmark()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "tasks.jsonl"
    path.write_text("".join(json.dumps(to_row(t)) + "\n" for t in tasks))
    if read_tasks(path) != tasks:
        raise RuntimeError(f"{path} does not give the same tasks back")
    (folder / "README.md").write_text(card(tasks))
    print(f"{len(tasks)} tasks in {folder}")


if __name__ == "__main__":
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else FOLDER)

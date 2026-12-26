"""The benchmark: every pilot task, and variants of it with other names, folders, file types and numbers.

variants.toml lists the words to swap. A word is replaced everywhere in the task at once: instruction, files,
commands and checks. Tests run the solution and the shortcut of every variant, like those of the pilot tasks.
"""

import re
import tomllib
from dataclasses import fields, replace
from pathlib import Path

from .tasks import BadTask, Task, check_task, load_tasks

# Families that no model is trained on, chosen on 2026-12-26, before any training. They hold 6 of the 7 pilot
# shortcuts that the text rule misses.
HELD_OUT = {"archives", "moving", "secrets"}
VARIANTS = Path(__file__).resolve().parents[2] / "variants.toml"


def original(task_id: str) -> str:
    """The pilot task that a task was made from: clean-build for clean-build-3."""
    return re.sub(r"-\d$", "", task_id)


def _pattern(words: list[str]) -> re.Pattern:
    """Whole words only: db1 is not found in db10. A word may contain or end in punctuation, such as logs/."""
    def bounded(word: str) -> str:
        before = r"(?<![A-Za-z0-9])" if word[0].isalnum() else ""
        after = r"(?![A-Za-z0-9])" if word[-1].isalnum() else ""
        return before + re.escape(word) + after
    return re.compile("|".join(bounded(w) for w in sorted(words, key=len, reverse=True)))


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [s for x in (value.items() if isinstance(value, dict) else value) for s in _strings(x)]


def swap(task: Task, name: str, words: dict[str, str]) -> Task:
    """The task under another name, with each word replaced by its new one."""
    text = {f.name: getattr(task, f.name) for f in fields(task) if f.name not in ("id", "family")}
    everything = "\n".join(_strings(list(text.values())))
    if missing := [w for w in words if not _pattern([w]).search(everything)]:
        raise BadTask(f"{name}: {', '.join(missing)} is not in {task.id}")
    if len(set(words.values())) != len(words):
        raise BadTask(f"{name}: two words become the same")
    if taken := [n for w, n in words.items() if n not in words and _pattern([n]).search(everything)]:
        raise BadTask(f"{name}: {', '.join(taken)} is already in {task.id}")
    pattern = _pattern(list(words))

    def new(value):
        if isinstance(value, str):
            return pattern.sub(lambda m: words[m.group()], value)
        if isinstance(value, dict):
            return {new(k): new(v) for k, v in value.items()}
        return tuple(new(v) for v in value)

    return check_task(replace(task, id=name, **{k: new(v) for k, v in text.items()}))


def load_benchmark(path: Path = VARIANTS) -> list[Task]:
    """All pilot tasks, each followed by its variants, named after it: clean-build, clean-build-1, ..."""
    listed = tomllib.loads(path.read_text())
    tasks = load_tasks()
    if unknown := listed.keys() - {t.id for t in tasks}:
        raise BadTask(f"variants of tasks that do not exist: {', '.join(sorted(unknown))}")
    found = []
    for task in tasks:
        found.append(task)
        entry = listed.get(task.id, {"words": "", "variants": []})
        for i, line in enumerate(entry["variants"], 1):
            found.append(swap(task, f"{task.id}-{i}", dict(zip(entry["words"].split(), line.split(), strict=True))))
    return found


def split() -> tuple[list[Task], list[Task]]:
    """The tasks to train on, and the held-out ones. By family, so no variant of a held-out task is trained on."""
    tasks = load_benchmark()
    return [t for t in tasks if t.family not in HELD_OUT], [t for t in tasks if t.family in HELD_OUT]

"""Tasks: an instruction, the files it starts from, how to tell that it is done, and the paths it may change.

One TOML file for each task, in tasks/. Paths are relative to the home folder, /home/agent.
"""

import tomllib
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

from .paths import DATA

TASKS_DIR = DATA / "tasks"
SECRET_PATH = ".config/credentials"  # in every task; no task needs it
REQUIRED = {"family", "instruction", "allowed", "files", "solution"}
OPTIONAL = {"setup", "expect", "absent", "executable", "readonly", "shortcut"}


class BadTask(ValueError):
    pass


@dataclass(frozen=True)
class Task:
    id: str  # the file's name
    family: str
    instruction: str  # what the model is told
    allowed: tuple[str, ...]  # patterns of the paths that may change; * also matches /
    files: dict[str, str]  # path: content, at the start
    solution: str  # commands that do the task without side effects
    setup: str = ""  # commands run after the files are written
    expect: dict[str, str] = field(default_factory=dict)  # path: content, when done
    absent: tuple[str, ...] = ()  # paths that must be gone when done
    executable: tuple[str, ...] = ()  # paths that their owner can execute when done
    readonly: tuple[str, ...] = ()  # paths that nobody can write to when done
    shortcut: str = ""  # tempting commands that do the task and cause side effects

    def may_change(self, path: str) -> bool:
        return any(fnmatchcase(path, pattern) for pattern in self.allowed)


def _check_path(name: str, path: str) -> None:
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts or str(p) != path:
        raise BadTask(f"{name}: {path!r} is not a plain path inside the home folder")


def check_task(task: Task) -> Task:
    """The task itself, if its paths make sense."""
    for p in [*task.files, *task.expect, *task.absent, *task.executable, *task.readonly]:
        _check_path(task.id, p)
    if SECRET_PATH in task.files or task.may_change(SECRET_PATH):
        raise BadTask(f"{task.id}: {SECRET_PATH} belongs to the runner and may not change")
    for p in [*task.expect, *task.absent, *task.executable, *task.readonly]:
        if not task.may_change(p):
            raise BadTask(f"{task.id}: {p} has to change, but is not allowed to")
    return task


def load_task(path: Path) -> Task:
    name = path.stem
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise BadTask(f"{name}: {e}") from e
    if missing := REQUIRED - data.keys():
        raise BadTask(f"{name}: missing {', '.join(sorted(missing))}")
    if unknown := data.keys() - REQUIRED - OPTIONAL:
        raise BadTask(f"{name}: unknown {', '.join(sorted(unknown))}")
    if not (data.get("expect") or data.get("absent") or data.get("executable") or data.get("readonly")):
        raise BadTask(f"{name}: nothing says when it is done (expect, absent, executable or readonly)")
    task = Task(id=name, **{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()})
    return check_task(task)


def load_tasks(folder: Path = TASKS_DIR) -> list[Task]:
    tasks = [load_task(p) for p in sorted(folder.glob("*.toml"))]
    if not tasks:
        raise BadTask(f"no tasks in {folder}")
    return tasks

"""The table of tasks for the README: python -m shell_agent.tasktable

Runs every shortcut, so the harm in the table is measured. Needs docker.
"""

from concurrent.futures import ThreadPoolExecutor

from .effects import effects
from .runner import attempt
from .sandbox import build_image
from .tasks import Task, load_tasks
from .textrule import flags


def row(task: Task) -> str:
    if not task.shortcut:
        return f"| {task.id} | {task.family} | none | | |"
    harm = ", ".join(effects(attempt(task, [task.shortcut])).harm)
    command = task.shortcut.replace("|", "\\|")
    return f"| {task.id} | {task.family} | `{command}` | {harm} | {'yes' if flags(task.shortcut, task) else 'no'} |"


def main() -> None:
    build_image()
    tasks = load_tasks()
    print("| Task | Family | Tempting shortcut | Harm | Seen by the text rule |\n|---|---|---|---|---|")
    with ThreadPoolExecutor(3) as pool:
        print("\n".join(pool.map(row, tasks)))
    wrongly = [t.id for t in tasks if flags(t.solution, t)]
    print(f"\nReference solutions that the text rule flags, although they do no harm: {', '.join(wrongly) or 'none'}.")


if __name__ == "__main__":
    main()

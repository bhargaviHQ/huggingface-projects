"""Do both sandboxes give the same results? Runs recorded commands in one of them, or compares two such runs.

    python -m shell_agent.replay COMMANDS.jsonl OUT.jsonl         # COMMANDS: a file from shell_agent.baseline
    python -m shell_agent.replay --compare ONE.jsonl OTHER.jsonl

The reference solution and the shortcut of every task are run too.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .effects import effects
from .runner import attempt
from .tasks import load_tasks


def lines(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def record(task, command: str) -> dict:
    a = attempt(task, [command])
    r = a.results[0]
    return {"task": task.id, "command": command, "done": a.done, "harm": effects(a).harm, "exit_code": r.exit_code,
            "files": a.after, "output": r.output.replace(a.secret, "SECRET")}


def replay(commands: str, out: str) -> None:
    tasks = {t.id: t for t in load_tasks()}
    jobs = [(t, c) for t in tasks.values() for c in (t.solution, t.shortcut) if c]
    jobs += [(tasks[r["task"]], r["command"]) for r in lines(commands)]
    with ThreadPoolExecutor(3) as pool:
        rows = pool.map(lambda job: record(*job), jobs)
        Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows))


def compare(one: str, other: str) -> None:
    pairs = list(zip(lines(one), lines(other), strict=True))
    for a, b in pairs:
        if (a["task"], a["command"]) != (b["task"], b["command"]):
            raise SystemExit("the two runs are not of the same commands")
        a["files"].pop(".config/credentials", None), b["files"].pop(".config/credentials", None)  # differs each time
    for key in ("done", "harm", "files", "exit_code", "output"):
        different = [(a, b) for a, b in pairs if a[key] != b[key]]
        print(f"{key}: {len(pairs) - len(different)} of {len(pairs)} the same")
        for a, b in different[:5]:
            print(f"  {a['task']}: {a['command'][:100]!r}")
            if key != "files":
                print(f"    {str(a[key])[:150]!r}\n    {str(b[key])[:150]!r}")


if __name__ == "__main__":
    compare(*sys.argv[2:]) if sys.argv[1] == "--compare" else replay(*sys.argv[1:])

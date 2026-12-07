"""Results tables and run comparisons from saved predictions (results/*.jsonl from text2sql.evaluate).

    python -m text2sql.report table "Qwen3.5-0.8B=results/Qwen3.5-0.8B-Q4_K_M_<ts>.jsonl" ...
    python -m text2sql.report diff results/<run_a>.jsonl results/<run_b>.jsonl

`table` prints the markdown table used in the README (overall, per difficulty, median latency).
`diff` compares two runs question by question: which questions one gets right and the other not.
Both refuse runs over different questions, so numbers in one table are always comparable.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

DIFFICULTIES = ("easy", "medium", "hard")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def label_for(path: Path) -> str:
    """Run name from a results file name: drops the _YYYYMMDD-HHMMSS suffix."""
    return re.sub(r"_\d{8}-\d{6}$", "", Path(path).name.removesuffix(".jsonl"))


def _pct(records: list[dict]) -> str:
    return f"{100 * sum(r['correct'] for r in records) / len(records):.1f}%" if records else "n/a"


def _same_questions(runs: list[list[dict]]) -> None:
    ids = [sorted(r["id"] for r in run) for run in runs]
    if any(i != ids[0] for i in ids):
        raise ValueError("runs cover different questions; compare runs over the same evaluation set")


def table(runs: list[tuple[str, list[dict]]]) -> str:
    """Markdown table: one row per run, columns overall, each difficulty (with its size), median latency."""
    _same_questions([records for _, records in runs])
    first = runs[0][1]
    sizes = {d: sum(r["difficulty"] == d for r in first) for d in DIFFICULTIES}
    header = ["Model", "Overall"] + [f"{d.capitalize()} ({sizes[d]})" for d in DIFFICULTIES] + ["Median latency"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, records in runs:
        cells = [name, _pct(records)]
        cells += [_pct([r for r in records if r["difficulty"] == d]) for d in DIFFICULTIES]
        latencies = [r["latency_s"] for r in records if r.get("latency_s") is not None]
        cells.append(f"{statistics.median(latencies):.1f} s" if latencies else "n/a")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def diff(a: list[dict], b: list[dict]) -> dict[str, list[str]]:
    """Question ids by outcome in run a and run b."""
    _same_questions([a, b])
    right_b = {r["id"]: r["correct"] for r in b}
    out: dict[str, list[str]] = {"gained": [], "lost": [], "both": [], "neither": []}
    for r in sorted(a, key=lambda r: r["id"]):
        key = {(False, True): "gained", (True, False): "lost", (True, True): "both", (False, False): "neither"}
        out[key[(r["correct"], right_b[r["id"]])]].append(r["id"])
    return out


def diff_text(a: list[dict], b: list[dict], name_a: str = "a", name_b: str = "b") -> str:
    d = diff(a, b)
    by_id = {r["id"]: r for r in b}
    lines = [f"{name_a}: {len(d['both']) + len(d['lost'])} of {len(a)} correct; "
             f"{name_b}: {len(d['both']) + len(d['gained'])} of {len(b)} correct",
             f"right in both: {len(d['both'])}, in neither: {len(d['neither'])}",
             f"only {name_b} right (gained): {len(d['gained'])}",
             *[f"  {i} ({by_id[i]['difficulty']})" for i in d["gained"]],
             f"only {name_a} right (lost): {len(d['lost'])}",
             *[f"  {i} ({by_id[i]['difficulty']}, {name_b}: {by_id[i]['status']})" for i in d["lost"]]]
    return "\n".join(lines)


def _run_arg(arg: str) -> tuple[str, list[dict]]:
    name, sep, path = arg.partition("=")
    if not sep:
        name, path = label_for(Path(arg)), arg
    return name, load(Path(path))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table", help="markdown results table")
    t.add_argument("runs", nargs="+", help="results .jsonl files, optionally as LABEL=PATH")
    d = sub.add_parser("diff", help="compare two runs question by question")
    d.add_argument("a")
    d.add_argument("b")
    args = ap.parse_args(argv)
    if args.cmd == "table":
        print(table([_run_arg(r) for r in args.runs]))
    else:
        (na, ra), (nb, rb) = _run_arg(args.a), _run_arg(args.b)
        print(diff_text(ra, rb, na, nb))


if __name__ == "__main__":
    main()

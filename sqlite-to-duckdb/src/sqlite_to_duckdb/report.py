"""Tables for the README from a measure run (results/limits.jsonl).

    python -m sqlite_to_duckdb.report [results/limits.jsonl] [--examples]

The first table counts verdicts per set. The second sorts the queries the converter gets wrong
(DuckDB errors and different rows) by cause, from the error message; --examples prints one query
per cause.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .measure import RESULTS, SETS

VERDICT_ORDER = ("same", "same_empty", "tie", "tie_order", "blank_text", "different", "duckdb_error", "sqlite_error", "too_many_rows",
                 "not_a_query", "crash")
VERDICT_NAMES = {
    "same": "Same rows",
    "same_empty": "Both empty (cannot tell)",
    "tie": "LIMIT through ties (cannot tell)",
    "tie_order": "Same rows, ties in another order",
    "blank_text": "Same rows once blank text is read as missing",
    "different": "Different rows",
    "duckdb_error": "Fails in DuckDB",
    "sqlite_error": "Fails in SQLite",
    "too_many_rows": "Over 100,000 rows",
    "not_a_query": "Not one SELECT",
    "crash": "Converter crashed",
}

# (cause, pattern on the DuckDB error); the first match wins
CAUSES = [
    ("Column neither grouped nor aggregated", r"must appear in the GROUP BY clause"),
    ("Text compared with a number (IN, JOIN or comparison)", r"Cannot compare values of type|Cannot mix values of type"),
    ("Text that is not a number used as one", r"Conversion Error"),
    ("Text column in AVG, SUM or arithmetic", r"No function matches the given name and argument types '\w+\(VARCHAR\)'"),
    ("Function DuckDB does not have", r"(Scalar|Aggregate|Table) Function with name .* does not exist"),
    ("Subquery returns several rows where SQLite takes the first", r"More than one row returned by a subquery"),
    ("Table or view missing (views are not copied)", r"Table with name .* does not exist"),
    ("Column not found", r"Referenced column .* not found|column .* not found|does not have a column named"),
    ("Syntax DuckDB does not accept", r"Parser Error|syntax error"),
    ("Query timed out", r"INTERRUPT|Interrupted"),
]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


# kinds of different rows, from verify.first_difference
_BLANK = re.compile(r"SQLite \(.*''.*\), DuckDB \(.*None.*\)")
_ROW = re.compile(r"row \d+: SQLite \((.*)\), DuckDB \((.*)\)")
_NUMBER = re.compile(r"-?\d+\.\d+|-?\d+")


def _near_numbers(a: str, b: str) -> bool:
    """Values that differ only in floating-point noise, e.g. 43.62 and 43.620000000000005."""
    x, y = [float(v) for v in _NUMBER.findall(a)], [float(v) for v in _NUMBER.findall(b)]
    return bool(x) and len(x) == len(y) and x != y and all(abs(p - q) <= 1e-9 * max(1.0, abs(p)) for p, q in zip(x, y))


def cause(rec: dict) -> str:
    if rec["verdict"] == "different":
        detail = rec["detail"]
        if _BLANK.search(detail):
            return "Different rows: blank text became NULL in the database copy (not the query)"
        m = _ROW.match(detail)
        if m and _near_numbers(*m.groups()):
            return "Different rows: floating-point sums differ in the last digits"
        if "grouped_column" in rec.get("rewrites", []):
            return "Different rows: another row of the group picked (SQL does not say which)"
        if "text_to_number" in rec.get("rewrites", []):
            return "Different rows: text read as a number (SQLite takes leading digits, other text is 0)"
        return "Different rows"
    for name, pattern in CAUSES:
        if re.search(pattern, rec["detail"]):
            return name
    return "Other DuckDB errors"


def verdict_table(recs: list[dict]) -> str:
    sets = [s for s in SETS if any(r["set"] == s for r in recs)]
    counts = Counter((r["set"], r["verdict"]) for r in recs)
    totals = Counter(r["set"] for r in recs)
    lines = ["| Outcome | " + " | ".join(sets) + " |", "|---|" + "---:|" * len(sets)]
    for v in VERDICT_ORDER:
        if any(counts[(s, v)] for s in sets):
            cells = [f"{counts[(s, v)]:,} ({counts[(s, v)] / totals[s]:.1%})" for s in sets]
            lines.append(f"| {VERDICT_NAMES[v]} | " + " | ".join(cells) + " |")
    lines.append("| Queries | " + " | ".join(f"{totals[s]:,}" for s in sets) + " |")
    return "\n".join(lines)


def cause_table(recs: list[dict]) -> tuple[str, dict[str, dict]]:
    wrong = [r for r in recs if r["verdict"] in ("different", "duckdb_error")]
    sets = [s for s in SETS if any(r["set"] == s for r in recs)]
    by = Counter((cause(r), r["set"]) for r in wrong)
    totals = Counter(cause(r) for r in wrong)
    example: dict[str, dict] = {}
    for r in sorted(wrong, key=lambda r: len(r["sql"])):  # the shortest query shows a cause best
        example.setdefault(cause(r), r)
    lines = ["| Cause | " + " | ".join(sets) + " | All |", "|---|" + "---:|" * (len(sets) + 1)]
    for name, n in totals.most_common():
        lines.append(f"| {name} | " + " | ".join(str(by[(name, s)]) for s in sets) + f" | {n} |")
    return "\n".join(lines), example


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", type=Path, default=RESULTS / "limits.jsonl")
    ap.add_argument("--examples", action="store_true", help="one query per cause")
    args = ap.parse_args()
    recs = load(args.path)
    print(verdict_table(recs))
    table, example = cause_table(recs)
    print()
    print(table)
    if args.examples:
        for name, r in example.items():
            print(f"\n{name}: {r['id']}\n  SQLite: {r['sql']}\n  DuckDB: {r['duckdb_sql']}\n  {r['detail']}")


if __name__ == "__main__":
    main()

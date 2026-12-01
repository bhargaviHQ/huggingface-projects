"""Compare base and fine-tuned predictions from a fine-tuning run.

Reads the *_predictions.jsonl that sft.py writes (also uploaded to the adapter repo on the Hub):
    python -m text2sql.analyze_sft results/sft_<run_id>_predictions.jsonl
    python -m text2sql.analyze_sft results/sft_<run_id>_predictions.jsonl --models <repo>@run1 fine_tuned

Prints, per evaluation set: status counts, questions gained and lost, the kinds of execution
errors left, and style statistics (Spider-style T1/T2 aliases, window functions, CTEs, length)
that show how fine-tuning changed the SQL the model writes.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

MODELS = ("base", "fine_tuned")
SETS = ("baseline", "synth_val", "spider_val")

_T_ALIAS = re.compile(r"\bT\d+\.")
_WINDOW = re.compile(r"\bQUALIFY\b|\bOVER\s*\(", re.I)


def load(path: Path) -> dict[tuple[str, str], dict[str, dict]]:
    """{(set, question id): {model: prediction}}"""
    by: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for line in path.read_text().splitlines():
        p = json.loads(line)
        by[(p["set"], p["id"])][p["model"]] = p
    return by


def error_kind(error: str) -> str:
    """'Binder Error: wrong column' style label for an execution error message."""
    head = error.split(":", 1)[0].strip()
    if head == "Binder Error":
        if "does not have a column named" in error or re.search(r'Referenced column "[^"]+" not found', error):
            return "Binder Error: unknown column"
        if "must appear in the GROUP BY" in error:
            return "Binder Error: GROUP BY"
    return head or "unknown"


def style(sql: str) -> dict[str, bool]:
    return {"t_alias": bool(_T_ALIAS.search(sql)), "window": bool(_WINDOW.search(sql)),
            "cte": sql.lstrip().upper().startswith("WITH")}


def summarize(by: dict, set_name: str, models: tuple[str, str] = MODELS) -> dict:
    """Compare two models (before, after) on one evaluation set."""
    before, after = models
    rows = [v for (s, _), v in by.items() if s == set_name and all(m in v for m in models)]
    out: dict = {"n": len(rows)}
    for key, m in (("base", before), ("fine_tuned", after)):
        preds = [r[m] for r in rows]
        styles = [style(p["pred_sql"]) for p in preds]
        lengths = sorted(len(p["pred_sql"]) for p in preds)
        out[key] = {
            "correct": sum(p["correct"] for p in preds),
            "status": dict(Counter(p["status"] for p in preds)),
            "errors": dict(Counter(error_kind(p["error"]) for p in preds if p["status"] == "exec_error")),
            "t_alias": sum(s["t_alias"] for s in styles),
            "t_alias_correct": sum(p["correct"] for p, s in zip(preds, styles) if s["t_alias"]),
            "window": sum(s["window"] for s in styles),
            "cte": sum(s["cte"] for s in styles),
            "median_chars": lengths[len(lengths) // 2] if lengths else 0,
        }
    pairs = Counter((r[before]["correct"], r[after]["correct"]) for r in rows)
    out["gained"], out["lost"] = pairs[(False, True)], pairs[(True, False)]
    return out


def report(by: dict, models: tuple[str, str] = MODELS) -> str:
    a, z = (m.rsplit("@", 1)[-1] for m in models)  # "repo@run1" -> "run1"
    w = max(len(a), len(z))
    lines = [f"comparing {a} -> {z}", ""]
    for s in SETS:
        r = summarize(by, s, models)
        if not r["n"]:
            continue
        b, f = r["base"], r["fine_tuned"]

        def row(label: str, x, y, extra: str = "") -> str:
            return f"  {label:<15}{a:>{w}} {x:>5}   {z:>{w}} {y:>5}{extra}"

        lines += [f"== {s} ({r['n']} questions)",
                  row("correct", b["correct"], f["correct"], f"   (gained {r['gained']}, lost {r['lost']})"),
                  row("SQL errors", b["status"].get("exec_error", 0), f["status"].get("exec_error", 0)),
                  row("wrong result", b["status"].get("wrong_result", 0), f["status"].get("wrong_result", 0)),
                  row("T1/T2 aliases", b["t_alias"], f["t_alias"],
                      f"   ({z} correct with them: {f['t_alias_correct']})"),
                  row("window/QUALIFY", b["window"], f["window"]),
                  row("CTEs", b["cte"], f["cte"]),
                  row("median chars", b["median_chars"], f["median_chars"]),
                  f"  {z} errors: " + ", ".join(f"{k} {n}" for k, n in
                                               sorted(f["errors"].items(), key=lambda x: -x[1])),
                  ""]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--models", nargs=2, default=list(MODELS), metavar=("BEFORE", "AFTER"),
                    help="the two models to compare, as named in the predictions file")
    args = ap.parse_args()
    print(report(load(args.predictions), tuple(args.models)))

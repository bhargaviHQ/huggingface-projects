"""Compare base and fine-tuned predictions from a fine-tuning run.

Reads the *_predictions.jsonl that sft.py writes (also uploaded to the adapter repo on the Hub):
    python -m text2sql.analyze_sft results/sft_<run_id>_predictions.jsonl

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


def summarize(by: dict, set_name: str) -> dict:
    rows = [v for (s, _), v in by.items() if s == set_name and all(m in v for m in MODELS)]
    out: dict = {"n": len(rows)}
    for m in MODELS:
        preds = [r[m] for r in rows]
        styles = [style(p["pred_sql"]) for p in preds]
        lengths = sorted(len(p["pred_sql"]) for p in preds)
        out[m] = {
            "correct": sum(p["correct"] for p in preds),
            "status": dict(Counter(p["status"] for p in preds)),
            "errors": dict(Counter(error_kind(p["error"]) for p in preds if p["status"] == "exec_error")),
            "t_alias": sum(s["t_alias"] for s in styles),
            "t_alias_correct": sum(p["correct"] for p, s in zip(preds, styles) if s["t_alias"]),
            "window": sum(s["window"] for s in styles),
            "cte": sum(s["cte"] for s in styles),
            "median_chars": lengths[len(lengths) // 2] if lengths else 0,
        }
    pairs = Counter((r["base"]["correct"], r["fine_tuned"]["correct"]) for r in rows)
    out["gained"], out["lost"] = pairs[(False, True)], pairs[(True, False)]
    return out


def report(by: dict) -> str:
    lines = []
    for s in SETS:
        r = summarize(by, s)
        if not r["n"]:
            continue
        b, f = r["base"], r["fine_tuned"]
        lines += [f"== {s} ({r['n']} questions)",
                  f"  correct        base {b['correct']:>4}   fine-tuned {f['correct']:>4}"
                  f"   (gained {r['gained']}, lost {r['lost']})",
                  f"  SQL errors     base {b['status'].get('exec_error', 0):>4}   fine-tuned {f['status'].get('exec_error', 0):>4}",
                  f"  wrong result   base {b['status'].get('wrong_result', 0):>4}   fine-tuned {f['status'].get('wrong_result', 0):>4}",
                  f"  T1/T2 aliases  base {b['t_alias']:>4}   fine-tuned {f['t_alias']:>4}"
                  f"   (fine-tuned correct with them: {f['t_alias_correct']})",
                  f"  window/QUALIFY base {b['window']:>4}   fine-tuned {f['window']:>4}",
                  f"  CTEs           base {b['cte']:>4}   fine-tuned {f['cte']:>4}",
                  f"  median length  base {b['median_chars']:>4}   fine-tuned {f['median_chars']:>4} chars",
                  "  fine-tuned errors: " + ", ".join(f"{k} {n}" for k, n in
                                                      sorted(f["errors"].items(), key=lambda x: -x[1])),
                  ""]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", type=Path)
    print(report(load(ap.parse_args().predictions)))

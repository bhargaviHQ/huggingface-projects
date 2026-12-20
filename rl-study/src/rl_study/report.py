"""Summaries of sample files: pass@k with confidence intervals, diversity, and paired comparisons.

    python -m rl_study.report results/samples_base_*.jsonl results/samples_run2_*.jsonl \\
        results/samples_grpo_*.jsonl --baseline base --by difficulty --by db \\
        --transitions base:run2 --transitions run2:grpo

prints, per set, pass@k for every model with a 95% bootstrap interval, then each model minus the
baseline on the same questions (paired bootstrap). The question the study asks is visible in the
shape: GRPO that only sharpens gains at pass@1 and loses or ties at large k.

With --robust, the files are the *_robust.jsonl files from rl_study.robust: the report first shows how
many correct answers were right by accident, then counts only robust answers as correct everywhere.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .passk import bootstrap_ci, ks_for, paired_diff_ci, per_question
from . import transitions
from .score import CORRECT, EXEC_ERROR, KINDS, NO_SQL

SHOWN_KS = (1, 4, 16)

# Columns of the failures table: what each holds, from score.KINDS. The rest are "other errors".
FAILURES = {"correct": (CORRECT,), "ran, wrong rows": ("wrong_columns", "wrong_row_count", "wrong_values"),
            "unknown column": ("unknown_column",), "syntax": ("syntax",), "unknown table": ("unknown_table",)}


def _ci(values) -> dict:
    mean, low, high = bootstrap_ci(values)
    return {"mean": round(mean, 4), "low": round(low, 4), "high": round(high, 4)}


def summarize(records: list[dict]) -> dict:
    """Per set: questions, samples per question, pass@k with CIs, diversity and status shares."""
    by_set: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_set[r["set"]].append(r)
    out = {}
    for name, rs in by_set.items():
        n = np.array([r["n"] for r in rs])
        c = np.array([r["n_correct"] for r in rs])
        statuses = [s for r in rs for s in r["statuses"]]
        out[name] = {
            "questions": len(rs),
            "samples_per_question": int(n.min()),
            "pass_at_k": {str(k): _ci(per_question(n, c, k)) for k in ks_for(int(n.min()))},
            "never_correct": int((c == 0).sum()),
            "always_correct": int((c == n).sum()),
            "mean_distinct_sql": round(float(np.mean([r["distinct_sql"] for r in rs])), 2),
            "mean_distinct_results": round(float(np.mean([r["distinct_results"] for r in rs])), 2),
            "sample_status": {s: round(statuses.count(s) / len(statuses), 4)
                              for s in (CORRECT, "wrong_result", EXEC_ERROR, NO_SQL)},
        }
        kinds = [k for r in rs for k in r.get("kinds", [])]  # absent in samples scored before kinds existed
        if kinds:
            out[name]["sample_kind"] = {k: round(kinds.count(k) / len(kinds), 4) for k in KINDS if k in kinds}
    return out


def load(paths: list[Path]) -> dict[str, list[dict]]:
    """Records per model label; a label that appears in several files (a resumed run) is merged."""
    by_label: dict[str, dict[tuple[str, str], dict]] = defaultdict(dict)
    for p in paths:
        for line in p.read_text().splitlines():
            r = json.loads(line)
            by_label[r["label"]][(r["set"], r["id"])] = r
    return {label: list(rs.values()) for label, rs in by_label.items()}


def use_robust(models: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """The same records with n_correct counting only answers that stayed correct on the altered copies."""
    missing = sorted({m for m, rs in models.items() for r in rs if "n_correct_robust" not in r})
    if missing:
        raise ValueError(f"no robustness check in the files of {missing}; run python -m rl_study.robust first")
    return {m: [{**r, "n_correct": r["n_correct_robust"]} for r in rs] for m, rs in models.items()}


def robustness_table(models: dict[str, list[dict]]) -> str:
    """Per model and set: correct samples, how many were right by accident, and questions that only
    accidental answers solved (solved at k=16 before the check, not after)."""
    lines = [f"{'model':<10}{'set':<12}{'correct':>9}{'fragile':>9}{'share':>8}{'questions lost':>16}"]
    for m, rs in models.items():
        for name in sorted({r["set"] for r in rs}):
            sub = [r for r in rs if r["set"] == name]
            correct = sum(r["n_correct"] for r in sub)
            fragile = correct - sum(r["n_correct_robust"] for r in sub)
            lost = sum(r["n_correct"] > 0 and r["n_correct_robust"] == 0 for r in sub)
            share = f"{fragile / correct:.1%}" if correct else "-"
            lines.append(f"{m:<10}{name:<12}{correct:>9}{fragile:>9}{share:>8}{lost:>16}")
    return "Right by accident (correct samples that fail on altered copies of the database)\n" + "\n".join(lines)


def aligned(models: dict[str, list[dict]], name: str) -> tuple[list[str], dict[str, dict[str, dict]]]:
    """Question ids of set `name` that every model answered, and each model's records by id."""
    by_id = {m: {r["id"]: r for r in rs if r["set"] == name} for m, rs in models.items()}
    common = sorted(set.intersection(*(set(d) for d in by_id.values()))) if by_id else []
    return common, by_id


def _pk(recs: dict[str, dict], ids: list[str], k: int) -> np.ndarray:
    return per_question([recs[i]["n"] for i in ids], [recs[i]["n_correct"] for i in ids], k)


def compare_table(models: dict[str, list[dict]], baseline: str | None, ks=SHOWN_KS) -> str:
    sets = sorted({r["set"] for rs in models.values() for r in rs})
    lines = []
    for name in sets:
        ids, by_id = aligned(models, name)
        if not ids:
            continue
        kmax = min(r["n"] for d in by_id.values() for r in d.values() if r["id"] in ids)
        shown = [k for k in ks if k <= kmax]
        lines += [f"### {name} ({len(ids)} questions)", "",
                  "| model | " + " | ".join(f"pass@{k}" for k in shown) + " | distinct SQL |",
                  "|---|" + "---|" * (len(shown) + 1)]
        for m, recs in by_id.items():
            cells = []
            for k in shown:
                mean, low, high = bootstrap_ci(_pk(recs, ids, k))
                cells.append(f"{mean:.1%} ({low:.1%} to {high:.1%})")
            div = np.mean([recs[i]["distinct_sql"] for i in ids])
            lines.append(f"| {m} | " + " | ".join(cells) + f" | {div:.1f} |")
        if baseline in by_id:
            lines += ["", f"Difference from {baseline}, same questions (paired bootstrap, 95%):", "",
                      "| model | " + " | ".join(f"pass@{k}" for k in shown) + " |",
                      "|---|" + "---|" * len(shown)]
            for m, recs in by_id.items():
                if m == baseline:
                    continue
                cells = []
                for k in shown:
                    mean, low, high = paired_diff_ci(_pk(recs, ids, k), _pk(by_id[baseline], ids, k))
                    cells.append(f"{100 * mean:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})")
                lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def breakdown_table(models: dict[str, list[dict]], field: str, ks=(1, 16)) -> str:
    """pass@k per group of questions (field = "difficulty" or "db"), every model on the same questions.
    No intervals: groups are small, and this table is for finding where models differ."""
    sets = sorted({r["set"] for rs in models.values() for r in rs})
    lines = []
    for name in sets:
        ids, by_id = aligned(models, name)
        first = next(iter(by_id.values()))
        groups: dict[str, list[str]] = defaultdict(list)
        for i in ids:
            groups[first[i][field]].append(i)
        if len(groups) < 2:
            continue
        kmax = min(r["n"] for d in by_id.values() for r in d.values() if r["id"] in ids)
        shown = [k for k in ks if k <= kmax]
        lines += [f"### {name} by {field}", "",
                  f"| {field} | questions | " + " | ".join(f"{m} pass@{k}" for m in by_id for k in shown) + " |",
                  "|---|---|" + "---|" * (len(by_id) * len(shown))]
        for g in sorted(groups, key=lambda g: (-len(groups[g]), g)):
            cells = [f"{_pk(recs, groups[g], k).mean():.1%}" for recs in by_id.values() for k in shown]
            lines.append(f"| {g} | {len(groups[g])} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def failures_table(models: dict[str, list[dict]], field: str) -> str:
    """Share of all answers that were correct, ran but were wrong, or failed with each kind of error, per
    group of questions (field = "set", "difficulty" or "db"), every model on the same questions."""
    lines = []
    for name in sorted({r["set"] for rs in models.values() for r in rs}):
        ids, by_id = aligned({m: [r for r in rs if r.get("kinds")] for m, rs in models.items()}, name)
        groups: dict[str, list[str]] = defaultdict(list)
        for i in ids:
            groups[next(iter(by_id.values()))[i][field]].append(i)
        if not groups or (field != "set" and len(groups) < 2):
            continue
        lines += [f"### {name}: why answers fail, by {field}", "",
                  f"| {field} | model | questions | " + " | ".join(FAILURES) + " | other errors |",
                  "|---|---|---|" + "---|" * (len(FAILURES) + 1)]
        for g in sorted(groups, key=lambda g: (-len(groups[g]), g)):
            for m, recs in by_id.items():
                kinds = [k for i in groups[g] for k in recs[i]["kinds"]]
                shares = [sum(k in members for k in kinds) / len(kinds) for members in FAILURES.values()]
                cells = " | ".join(f"{s:.1%}" for s in [*shares, max(0.0, 1 - sum(shares))])
                lines.append(f"| {g} | {m} | {len(groups[g])} | {cells} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--baseline", default="base", help="model label the others are compared with")
    ap.add_argument("--by", action="append", default=[], choices=["difficulty", "db"],
                    help="also break pass@1 and pass@16 down by this field (repeatable)")
    ap.add_argument("--failures", action="append", default=[], choices=["set", "difficulty", "db"],
                    help="why answers fail, as shares of all answers, by this field (repeatable)")
    ap.add_argument("--transitions", action="append", default=[], metavar="BEFORE:AFTER",
                    help="per-question changes between two models, e.g. run2:grpo (repeatable)")
    ap.add_argument("--robust", action="store_true",
                    help="count only answers that stayed correct on altered databases (*_robust.jsonl files)")
    args = ap.parse_args()
    models = load(args.files)
    if args.robust:
        try:
            robust = use_robust(models)
        except ValueError as e:
            ap.error(str(e))
        print(robustness_table(models) + "\n")
        models = robust
    named = [args.baseline] + [m for pair in args.transitions for m in pair.split(":")]
    unknown = [m for m in named if m not in models]
    if unknown or any(pair.count(":") != 1 for pair in args.transitions):
        ap.error(f"unknown models {unknown}; the files have {sorted(models)}" if unknown
                 else "--transitions needs BEFORE:AFTER")
    print(compare_table(models, args.baseline))
    for field in args.by:
        print(breakdown_table(models, field))
    for field in args.failures:
        print(failures_table(models, field))
    for pair in args.transitions:
        before, _, after = pair.partition(":")
        for name in sorted({r["set"] for rs in models.values() for r in rs}):
            ids, by_id = aligned({m: models[m] for m in (before, after)}, name)
            if ids:
                print(transitions.table(transitions.compare(by_id[before], by_id[after], ids), before, after, name))


if __name__ == "__main__":
    main()

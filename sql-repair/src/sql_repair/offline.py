"""Test the fallback (sample and vote only when the first query fails) on answers that are already saved,
so no model has to run: greedy predictions from duckdb-text2sql and samples from rl_study.sample.

    uv run python -m sql_repair.offline --greedy <predictions>.jsonl
    uv run python -m sql_repair.offline --greedy <predictions>.jsonl --samples samples_run2_<id>.jsonl

Without --samples it reports only how often the fallback would trigger, and how many of those first
queries were right (questions it could lose). With --samples it adds the accuracy for 1 to --n samples.
The queries are run again here, because the trigger and the vote need their results and the files
store only scores. Those scores are reused, so correct means the same as in the two source projects.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from rl_study.greedy import short
from rl_study.score import normalize_sql

from .feedback import ROWS, run_feedback
from .run import load_examples
from .sampling import CORRECT, fallback, fallback_markdown, mcnemar, read
from .vote import pick, result_of

GREEDY_SETS = {"bird_hint": "bird_dev_hint", "spider_val": "spider_val"}  # rl-study name -> name in the predictions
PLANNED_K = 5  # samples after a failure in the browser demo; fixed before the BIRD samples existed
MAJORITY = 3  # agreeing samples from which the demo shows an answer without a warning


def check_db(row: dict, ex: dict) -> None:
    if row["db"] != ex["db"]:
        raise ValueError(f"{row['id']}: the file says {row['db']}, the dataset has {ex['db']}; "
                         "it was made on another version of the dataset")


def first_rounds(rows: list[dict], examples: dict[str, dict], timeout_s: float = 10.0) -> dict[str, dict]:
    """{id: greedy round} in the form sampling.fallback reads."""
    out = {}
    for i, r in enumerate(rows, 1):
        ex = examples[r["id"]]
        check_db(r, ex)
        out[r["id"]] = {"feedback": run_feedback(ex["db_path"], r["pred_sql"], timeout_s).status,
                        "status": r["status"]}
        if i % 200 == 0 or i == len(rows):
            print(f"ran {i}/{len(rows)} first queries", flush=True)
    return out


def trigger_summary(first: dict[str, dict]) -> str:
    n = len(first)
    failed = [r for r in first.values() if r["feedback"] != ROWS]
    kinds = ", ".join(f"{k} {c}" for k, c in Counter(r["feedback"] for r in failed).most_common())
    right = sum(r["status"] == CORRECT for r in first.values())
    return (f"{n} questions, first query right on {right} ({right / n:.1%})\n"
            f"fallback triggers on {len(failed)} ({len(failed) / n:.1%}): {kinds or 'none'}\n"
            f"already right among those: {sum(r['status'] == CORRECT for r in failed)}")


def vote_record(row: dict, ex: dict, n: int, timeout_s: float = 10.0) -> dict:
    """One rl-study samples line as a voting record. picks[k - 1] is the vote over the first k samples
    and agree[k - 1] how many of them returned the picked result (0 if none returned rows)."""
    check_db(row, ex)
    cache: dict = {}
    results = []
    for sql in row["sqls"][:n]:
        key = normalize_sql(sql) if sql.strip() else ""
        if key not in cache:
            cache[key] = result_of(ex["db_path"], sql, timeout_s)
        results.append(cache[key])
    picks = [pick(results[:k]) for k in range(1, len(results) + 1)]
    agree = [0 if results[p] is None else results[:k].count(results[p]) for k, p in enumerate(picks, 1)]
    return {"id": row["id"], "samples": [{"status": s} for s in row["statuses"][:n]], "picks": picks, "agree": agree}


def agreement(records: list[dict], k: int) -> dict[str, tuple[int, int]]:
    """{group: (right, answered)} for retried questions, by how many of the k samples agree."""
    out = {f"{MAJORITY} or more": (0, 0), f"fewer than {MAJORITY}": (0, 0)}
    for r in records:
        votes = r["agree"][k - 1]
        if votes:
            group = f"{MAJORITY} or more" if votes >= MAJORITY else f"fewer than {MAJORITY}"
            right, total = out[group]
            out[group] = (right + (r["samples"][r["picks"][k - 1]]["status"] == CORRECT), total + 1)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=sorted(GREEDY_SETS), default="bird_hint")
    ap.add_argument("--model", default="run2", help="model name in the predictions: base, run2 or grpo")
    ap.add_argument("--greedy", type=Path, required=True, help="*_predictions.jsonl from duckdb-text2sql")
    ap.add_argument("--samples", type=Path, help="samples_*.jsonl of the same model from rl_study.sample")
    ap.add_argument("--n", type=int, default=8, help="use the first N samples of each question")
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds per query")
    args = ap.parse_args(argv)

    examples = {ex["id"]: ex for ex in load_examples(args.set)}
    rows = [r for r in read(args.greedy) if r["set"] == GREEDY_SETS[args.set] and short(r["model"]) == args.model]
    if not rows:
        ap.error(f"no {args.model} predictions for {GREEDY_SETS[args.set]} in {args.greedy}")
    sampled = None
    if args.samples:
        sampled = {r["id"]: r for r in read(args.samples) if r["set"] == args.set}
        labels = {r["label"] for r in sampled.values()}
        if labels != {args.model}:
            ap.error(f"{args.samples} has samples from {sorted(labels) or 'no model'} for {args.set}, not {args.model}")
        missing = sum(r["id"] not in sampled for r in rows)
        if missing:
            print(f"{missing} of {len(rows)} questions have no samples and are left out")
        rows = [r for r in rows if r["id"] in sampled]
    first = first_rounds(rows, examples, args.timeout)
    print(trigger_summary(first))
    if sampled is None:
        return

    retried = [i for i, r in first.items() if r["feedback"] != ROWS]
    voted = {i: vote_record(sampled[i], examples[i], args.n, args.timeout) for i in retried}
    # the other questions keep their first answer, so their samples are not run
    kept = [{"id": i, "samples": [{"status": s} for s in sampled[i]["statuses"][:args.n]],
             "picks": [0] * min(args.n, len(sampled[i]["statuses"]))} for i in first if i not in voted]
    table = fallback([*voted.values(), *kept], first)
    print("\n" + fallback_markdown(table))
    if len(table) >= PLANNED_K:
        r = table[PLANNED_K - 1]
        print(f"\n{PLANNED_K} samples (the planned setting): gained {r['gained']}, lost {r['lost']}, "
              f"p = {mcnemar(r['gained'], r['lost']):.2g}")
        for group, (right, total) in agreement(list(voted.values()), PLANNED_K).items():
            print(f"{group} samples agree: {right} of {total} right")


if __name__ == "__main__":
    main()

"""Tables from repair results: accuracy after each round, fixed and broken questions, which first-try
failures get fixed, and the token cost.

    uv run python -m sql_repair.report results/repair_spider_val_<id>.jsonl [--json]

The answer after round r is the last query the loop produced at or before round r: a question that
stopped at round 1 keeps its round 1 query for rounds 2 and 3.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

CORRECT = "correct"


def answer_at(rec: dict, r: int) -> dict:
    return rec["rounds"][min(r, len(rec["rounds"]) - 1)]


def first_failure(rec: dict) -> str:
    """Why the first try failed: its kind (unknown_column, wrong_values, ...), or correct."""
    return rec["rounds"][0]["kind"]


def summarize(records: list[dict], max_rounds: int = 3) -> dict:
    n = len(records)
    acc = [sum(answer_at(x, r)["status"] == CORRECT for x in records) for r in range(max_rounds + 1)]
    first = [answer_at(x, 0)["status"] == CORRECT for x in records]
    last = [answer_at(x, max_rounds)["status"] == CORRECT for x in records]
    fixed_by = Counter(first_failure(x) for x, a, b in zip(records, first, last) if not a and b)
    failed_by = Counter(first_failure(x) for x, a in zip(records, first) if not a)
    repaired = [x for x in records if len(x["rounds"]) > 1]
    return {
        "questions": n,
        "correct_after_round": acc,
        "accuracy_after_round": [round(c / n, 4) if n else 0.0 for c in acc],
        "fixed": sum(not a and b for a, b in zip(first, last)),
        "broken": sum(a and not b for a, b in zip(first, last)),
        "repaired_questions": len(repaired),
        "stops": dict(Counter(x["stop"] for x in records)),
        "empty_triggers": sum(x["rounds"][0]["feedback"] == "empty" for x in records),
        "empty_triggers_gold_empty": sum(x["rounds"][0]["feedback"] == "empty" and x["gold_empty"] for x in records),
        "first_failures": {k: {"failed": v, "fixed": fixed_by.get(k, 0)} for k, v in failed_by.most_common()},
        "tokens_per_question": {
            "prompt": round(sum(r["prompt_tokens"] for x in records for r in x["rounds"]) / max(n, 1), 1),
            "completion": round(sum(r["completion_tokens"] for x in records for r in x["rounds"]) / max(n, 1), 1),
            "completion_first_try": round(sum(x["rounds"][0]["completion_tokens"] for x in records) / max(n, 1), 1)},
        "seconds_per_question": round(sum(x["seconds"] for x in records) / max(n, 1), 2),
    }


def markdown(s: dict) -> str:
    n = s["questions"]
    lines = ["| After round | Correct | Accuracy |", "|---|---|---|"]
    for r, (c, a) in enumerate(zip(s["correct_after_round"], s["accuracy_after_round"])):
        lines.append(f"| {r}{' (first try)' if r == 0 else ''} | {c} of {n} | {a:.1%} |")
    lines += ["", f"Fixed {s['fixed']}, broken {s['broken']}; {s['repaired_questions']} questions got at least "
              f"one repair round. Empty-result repairs: {s['empty_triggers']}, of which "
              f"{s['empty_triggers_gold_empty']} had an empty gold result.",
              "", "| First try failed with | Questions | Fixed |", "|---|---|---|"]
    lines += [f"| `{k}` | {v['failed']} | {v['fixed']} |" for k, v in s["first_failures"].items()]
    t = s["tokens_per_question"]
    lines += ["", f"Per question: {t['prompt']} prompt and {t['completion']} generated tokens "
              f"({t['completion_first_try']} for the first try alone), {s['seconds_per_question']} s on CPU."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    records = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    s = summarize(records, args.max_rounds)
    print(json.dumps(s, indent=2) if args.json else markdown(s))


if __name__ == "__main__":
    main()

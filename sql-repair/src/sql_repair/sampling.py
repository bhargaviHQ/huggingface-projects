"""Sample n queries per question, score each, and record which one the majority vote picks for every
number of samples from 1 to n. Needs the same llama-server as sql_repair.run.

    uv run python -m sql_repair.sampling --set spider_val --n 8
    uv run python -m sql_repair.sampling --report results/vote_spider_val_<id>.jsonl \\
        --greedy results/repair_spider_val_<id>.jsonl

Sampling is plain temperature 1 with llama.cpp's default top-k, top-p and min-p cuts switched off, the
settings rl-study samples with. The vote never sees the gold query; scores are added afterwards.
"""

from __future__ import annotations

import argparse
import json
import time
from math import comb
from pathlib import Path

from rl_study.score import score_one
from text2sql.prompt import extract_sql

from .client import ChatClient
from .prompt import first_messages
from .run import RESULTS, SETS, done_ids, load_examples
from .vote import pick, result_of

CORRECT = "correct"


def sampler(base_url: str, seed: int) -> ChatClient:
    return ChatClient(base_url, temperature=1.0, extra={"seed": seed, "top_p": 1.0, "top_k": 0, "min_p": 0.0})


def sample_question(models: list, ex: dict, timeout_s: float = 10.0) -> dict:
    messages = first_messages(ex["schema"], ex["question"], ex.get("evidence", ""))
    samples, results = [], []
    for model in models:
        reply = model(messages)
        sql = extract_sql(reply.text)
        s = score_one(ex["db_path"], ex["gold_sql"], ex.get("ordered", False), sql, timeout_s)
        results.append(result_of(ex["db_path"], sql, timeout_s))
        samples.append({"sql": sql, "status": s.status, "kind": s.kind, "prompt_tokens": reply.prompt_tokens,
                        "completion_tokens": reply.completion_tokens})
    return {"samples": samples, "picks": [pick(results[:k]) for k in range(1, len(results) + 1)]}


def mcnemar(gained: int, lost: int) -> float:
    """Exact two-sided p-value for paired right/wrong answers."""
    n = gained + lost
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n) if n else 1.0


def summarize(records: list[dict], greedy: dict[str, bool] | None = None) -> list[dict]:
    """One row per number of samples k: the vote's accuracy, how often any of the k is right (the most
    a perfect picker could get), generated tokens, and the change from the greedy first try."""
    rows = []
    for k in range(1, min(len(r["samples"]) for r in records) + 1):
        voted = {r["id"]: r["samples"][r["picks"][k - 1]]["status"] == CORRECT for r in records}
        row = {"k": k, "questions": len(records), "voted": sum(voted.values()),
               "any_correct": sum(any(s["status"] == CORRECT for s in r["samples"][:k]) for r in records),
               "tokens": round(sum(s["completion_tokens"] for r in records for s in r["samples"][:k])
                               / len(records), 1)}
        if greedy is not None:
            row["gained"] = sum(ok and not greedy[i] for i, ok in voted.items())
            row["lost"] = sum(greedy[i] and not ok for i, ok in voted.items())
            row["p"] = mcnemar(row["gained"], row["lost"])
        rows.append(row)
    return rows


def fallback(records: list[dict], first: dict[str, dict]) -> list[dict]:
    """Keep the greedy answer when it returns rows; only when it fails or comes back empty, answer with
    the vote over k samples. `first` maps a question to its greedy round from sql_repair.run. The
    trigger is the one the repair loop uses, so the two spend tokens on the same questions. Tokens are
    None when the answers were saved without token counts."""
    failed = {i for i, r in first.items() if r["feedback"] != "rows"}
    counted = all("completion_tokens" in a for r in records for a in (first[r["id"]], *r["samples"]))
    base = sum(first[r["id"]]["completion_tokens"] for r in records) if counted else 0
    rows = []
    for k in range(1, min(len(r["samples"]) for r in records) + 1):
        row = {"k": k, "questions": len(records), "correct": 0, "gained": 0, "lost": 0}
        tokens = base
        for r in records:
            before = now = first[r["id"]]["status"] == CORRECT
            if r["id"] in failed:
                now = r["samples"][r["picks"][k - 1]]["status"] == CORRECT
                if counted:
                    tokens += sum(s["completion_tokens"] for s in r["samples"][:k])
            row["correct"] += now
            row["gained"] += now and not before
            row["lost"] += before and not now
        row["tokens"] = round(tokens / len(records), 1) if counted else None
        rows.append(row)
    return rows


def fallback_markdown(rows: list[dict]) -> str:
    counted = rows[0]["tokens"] is not None
    lines = ["| Samples after a failure | Correct |" + (" Generated tokens |" if counted else "") + " Gained / lost |",
             "|---|---|---|" + ("---|" if counted else "")]
    lines += [f"| {r['k']} | {r['correct']} ({r['correct'] / r['questions']:.1%}) |"
              + (f" {r['tokens']} |" if counted else "") + f" {r['gained']} / {r['lost']} |" for r in rows]
    return "\n".join(lines)


def markdown(rows: list[dict]) -> str:
    paired = "p" in rows[0]
    lines = ["| Samples | Vote correct | Any correct | Generated tokens |" + (" Gained / lost | p |" if paired else ""),
             "|---|---|---|---|" + ("---|---|" if paired else "")]
    for r in rows:
        n = r["questions"]
        line = f"| {r['k']} | {r['voted']} ({r['voted'] / n:.1%}) | {r['any_correct']} ({r['any_correct'] / n:.1%}) | {r['tokens']} |"
        lines.append(line + (f" {r['gained']} / {r['lost']} | {r['p']:.2g} |" if paired else ""))
    return "\n".join(lines)


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=SETS, default="handwritten")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--n", type=int, default=8, help="samples per question")
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds per query")
    ap.add_argument("--resume", type=Path, help="append to this file, skipping questions in it")
    ap.add_argument("--report", type=Path, help="print the table for this file instead of sampling")
    ap.add_argument("--greedy", type=Path, help="sql_repair.run results whose first try is the greedy answer")
    args = ap.parse_args(argv)

    if args.report:
        records = read(args.report)
        first = {r["id"]: r["rounds"][0] for r in read(args.greedy)} if args.greedy else None
        greedy = {i: r["status"] == CORRECT for i, r in first.items()} if first else None
        print(markdown(summarize(records, greedy)))
        if first:
            print("\n" + fallback_markdown(fallback(records, first)))
        return args.report

    RESULTS.mkdir(exist_ok=True)
    out = args.resume or RESULTS / f"vote_{args.set}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    skip = done_ids(args.resume)
    todo = [ex for ex in load_examples(args.set) if ex["id"] not in skip]
    models = [sampler(args.base_url, seed) for seed in range(args.n)]
    start = time.time()
    with open(out, "a") as f:
        for i, ex in enumerate(todo, 1):
            rec = {"set": args.set, "id": ex["id"], "db": ex["db"], **sample_question(models, ex, args.timeout)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{args.set} {i}/{len(todo)}  {(time.time() - start) / i:.1f}s per question", flush=True)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()

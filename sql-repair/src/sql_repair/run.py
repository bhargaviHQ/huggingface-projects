"""Run the repair loop over an evaluation set against a running llama-server, scoring every round.

The loop itself never sees the gold query; scoring happens here, afterwards, so each round's
query gets a status (correct, wrong_result, exec_error, no_sql) and an rl-study kind.

    llama-server -m Qwen3.5-0.8B-text2sql-run2-Q8_0.gguf --port 8080 -c 8192 --jinja \
        --reasoning off -ngl 0 --device none
    uv run python -m sql_repair.run --set handwritten
    uv run python -m sql_repair.run --set spider_val --resume results/repair_spider_val_<id>.jsonl

One JSON line per question, written as it finishes, so an interrupted run continues with --resume.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rl_study.score import score_one
from text2sql.compare import run_query

from .client import ChatClient
from .loop import repair
from .prompt import STYLES

RESULTS = Path(__file__).resolve().parents[2] / "results"
SETS = ("handwritten", "spider_val", "bird_hint")


def load_examples(name: str) -> list[dict]:
    if name == "handwritten":
        from text2sql.evaluate import DEFAULT_EVAL, load_eval
        from text2sql.schemas import DEFAULT_DIR, schema_ddl

        schemas: dict[str, str] = {}
        out = []
        for ex in load_eval(DEFAULT_EVAL):
            db = DEFAULT_DIR / f"{ex['db']}.duckdb"
            out.append({**ex, "db_path": str(db), "schema": schemas.setdefault(ex["db"], schema_ddl(db))})
        return out
    from rl_study.data import load_set

    return load_set(name)


def gold_is_empty(ex: dict) -> bool:
    return not run_query(Path(ex["db_path"]), ex["gold_sql"], threads=1)


def record(ex: dict, set_name: str, rounds, stop: str, seconds: float, timeout_s: float) -> dict:
    scored = []
    for r in rounds:
        s = score_one(ex["db_path"], ex["gold_sql"], ex.get("ordered", False), r.sql, timeout_s)
        scored.append({"sql": r.sql, "feedback": r.feedback.status, "message": r.feedback.message,
                       "status": s.status, "kind": s.kind, "prompt_tokens": r.prompt_tokens,
                       "completion_tokens": r.completion_tokens})
    return {"set": set_name, "id": ex["id"], "db": ex["db"], "difficulty": ex.get("difficulty", ""),
            "stop": stop, "gold_empty": gold_is_empty(ex), "seconds": round(seconds, 2), "rounds": scored}


def done_ids(path: Path | None) -> set[str]:
    if not path or not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()}


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=SETS, default="handwritten")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--max-rounds", type=int, default=3, help="repair rounds after the first try")
    ap.add_argument("--style", choices=STYLES, default="chat", help="how repair turns are prompted")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds per query")
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (0 = all)")
    ap.add_argument("--resume", type=Path, help="append to this file, skipping questions in it")
    args = ap.parse_args(argv)

    exs = load_examples(args.set)
    if args.limit:
        exs = exs[:args.limit]
    RESULTS.mkdir(exist_ok=True)
    out = args.resume or RESULTS / f"repair_{args.set}_{args.style}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    skip = done_ids(args.resume)
    todo = [ex for ex in exs if ex["id"] not in skip]
    model = ChatClient(args.base_url, max_tokens=args.max_tokens)
    t_start = time.time()
    with open(out, "a") as f:
        for i, ex in enumerate(todo, 1):
            t0 = time.time()
            rounds, stop = repair(model, ex, args.max_rounds, args.timeout, args.style)
            f.write(json.dumps(record(ex, args.set, rounds, stop, time.time() - t0, args.timeout)
                               | {"style": args.style}) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{args.set} {i}/{len(todo)}  {(time.time() - t_start) / i:.1f}s per question", flush=True)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()

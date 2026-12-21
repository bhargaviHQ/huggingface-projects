"""Execution reward for reinforcement learning (phase 3).

Each completion gets one number:
    1.0  the SQL returns the same rows as the gold query (compare.results_match)
    0.1  the SQL runs but returns different rows
    0.0  no SQL, a syntax or execution error, a timeout, or anything other than one SELECT

The small reward for SQL that runs gives a signal on hard questions where no sample in a group is
correct yet. Nothing else is rewarded: no credit for matching the column count or row count, since
the model could learn to game those without getting closer to the answer. This is the same shape
as the reward in Arctic-Text2SQL-R1 (Snowflake, 2025), which found that richer partial rewards did
not help.

Model-written SQL runs in a sandbox (compare.run_query with sandbox=True): read-only database, no
file or network access, one statement only, a timeout, and at most len(gold) + 1 rows fetched.
In training, scoring and the monitor's parsing also run in a worker process that is killed if it hangs.

`execution_reward` has the signature TRL's GRPOTrainer expects of a reward function: it receives
the completions plus the dataset columns (db_path, gold_sql, ordered) as keyword lists.

Offline check against the predictions of a fine-tuning run (needs huggingface_hub for --data-revision):
    python -m text2sql.reward results/sft_<run_id>_predictions.jsonl [--data-revision v1]
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .compare import results_match, run_query
from .longrun import START_S, Guard, Hung
from .monitor import is_fallback, step_signals
from .prompt import extract_sql

CORRECT, RUNS, FAILS = 1.0, 0.1, 0.0
TIMEOUT_S = 5.0
SYNTH_REPO = "bhargavis/duckdb-text2sql-synth"


@lru_cache(maxsize=4096)
def gold_rows(db_path: str, gold_sql: str) -> tuple:
    """Gold results are computed once per question; GRPO scores many completions per question."""
    return tuple(run_query(Path(db_path), gold_sql, threads=1))


def score(db_path: str, gold_sql: str, ordered: bool, sql: str) -> tuple[float, str]:
    """(reward, status) for one predicted query; status is correct, wrong_result or exec_error."""
    if not sql.strip():
        return FAILS, "exec_error"
    gold = list(gold_rows(db_path, gold_sql))
    try:
        pred = run_query(Path(db_path), sql, timeout_s=TIMEOUT_S, threads=1, sandbox=True,
                         max_rows=len(gold) + 1)
    except Exception:
        return FAILS, "exec_error"
    if results_match(gold, pred, ordered):
        return CORRECT, "correct"
    return RUNS, "wrong_result"


_guard = Guard()  # its worker starts at the first call and keeps the cache of gold results


def _limited(fn, *args, if_hung):
    """fn(*args) in the worker, or if_hung when it had to be killed; the query is printed."""
    try:
        return _guard.call(fn, *args, limit_s=TIMEOUT_S + START_S)
    except Hung as e:
        print(f"killed while scoring: {e}; arguments: {args!r}", flush=True)
        return if_hung


def _score(db_path: str, gold_sql: str, ordered: bool, sql: str) -> tuple[float, str]:
    return _limited(score, db_path, gold_sql, ordered, sql, if_hung=(FAILS, "exec_error"))


def _is_fallback(pred_sql: str, gold_sql: str, status: str) -> bool:
    if status != "wrong_result":  # nothing to parse
        return False
    return _limited(is_fallback, pred_sql, gold_sql, status, if_hung=False)


def _text(completion) -> str:
    """TRL passes plain strings, or a list of chat messages for conversational datasets."""
    if isinstance(completion, str):
        return completion
    return "".join(m.get("content", "") for m in completion if m.get("role") == "assistant")


def execution_reward(completions: list, db_path: list[str], gold_sql: list[str], ordered: list[bool],
                     prompts: list | None = None, log_metric=None, **_) -> list[float]:
    """TRL reward function: one reward per completion. TRL also passes the prompts and a log_metric
    callback; the monitor signals (monitor.py) come from the same scoring pass, so no query runs twice."""
    sqls = [extract_sql(_text(c)) for c in completions]
    scored = [_score(str(d), g, bool(o), s) for s, d, g, o in zip(sqls, db_path, gold_sql, ordered)]
    if log_metric is not None:
        groups = [str(p) for p in prompts] if prompts is not None else [""] * len(sqls)
        for name, value in step_signals(groups, sqls, [st for _, st in scored], list(gold_sql),
                                        fallback=_is_fallback).items():
            log_metric(name, value)
    return [r for r, _ in scored]


# --------------------------------------------------------------------------- offline check
def _validation_at(revision: str | None, work: Path) -> tuple[dict[str, Path], Path]:
    """Spider and synthetic validation splits as eval_sets expects them. Question ids are row
    positions, so a run must be checked against the data version it was evaluated on: revision is a
    tag on both Hub datasets (v1, v2), or None for the local build. The databases are the same in
    every version; only the questions and SQL changed."""
    root = Path(__file__).resolve().parents[2] / "data" / "processed"
    spider = {"validation": root / "spider_duckdb" / "validation.parquet",
              "databases": root / "spider_duckdb" / "databases"}
    synth_dir = root / "duckdb_synth"
    if revision is None:
        return spider, synth_dir
    from huggingface_hub import hf_hub_download

    from .sft import SPIDER_REPO

    spider["validation"] = Path(hf_hub_download(SPIDER_REPO, "data/validation.parquet", repo_type="dataset",
                                                revision=revision))
    synth_at = work / f"synth_{revision}"
    synth_at.mkdir(parents=True, exist_ok=True)
    (synth_at / "validation.parquet").write_bytes(Path(hf_hub_download(
        SYNTH_REPO, "data/validation.parquet", repo_type="dataset", revision=revision)).read_bytes())
    if not (synth_at / "databases").exists():
        (synth_at / "databases").symlink_to((synth_dir / "databases").resolve())
    return spider, synth_at


def check(predictions: Path, revision: str | None = None) -> str:
    """Re-score every prediction with the reward and compare with the status recorded at evaluation."""
    from .sft import WORK, Config, eval_sets  # torch-free at import time

    spider, synth_dir = _validation_at(revision, WORK)
    examples = {(s, ex["id"]): ex for s, exs in eval_sets(Config(), spider, synth_dir).items() for ex in exs}

    rewards: dict[tuple[str, str], list[float]] = defaultdict(list)
    agree, disagree, skipped = 0, Counter(), Counter()
    slowest = 0.0
    for line in predictions.read_text().splitlines():
        p = json.loads(line)
        ex = examples.get((p["set"], p["id"]))
        if ex is None:
            skipped[p["set"]] += 1
            continue
        t0 = time.perf_counter()
        r, status = score(ex["db_path"], ex["gold_sql"], ex["ordered"], p["pred_sql"])
        slowest = max(slowest, time.perf_counter() - t0)
        rewards[(p["model"], p["set"])].append(r)
        if status == p["status"]:
            agree += 1
        else:
            disagree[(p["status"], status)] += 1

    lines = [f"{'model':<55}{'set':<12}{'n':>5}{'mean':>7}{'=1.0':>6}{'=0.1':>6}{'=0.0':>6}"]
    for (model, s), rs in sorted(rewards.items()):
        c = Counter(rs)
        lines.append(f"{model:<55}{s:<12}{len(rs):>5}{sum(rs) / len(rs):>7.3f}"
                     f"{c[CORRECT]:>6}{c[RUNS]:>6}{c[FAILS]:>6}")
    lines += ["", f"status agrees with the recorded evaluation: {agree}",
              "disagrees (recorded -> now): " + (", ".join(f"{a} -> {b}: {n}" for (a, b), n in disagree.items())
                                                 or "none"),
              "skipped (question not in the current data): " + (", ".join(f"{s} {n}" for s, n in skipped.items())
                                                                 or "none"),
              f"slowest single score: {slowest:.2f}s"]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--data-revision", default=None, metavar="TAG",
                    help="Hub dataset tag the run was evaluated on (run 1: v1); default: local data")
    args = ap.parse_args()
    print(check(args.predictions, args.data_revision))

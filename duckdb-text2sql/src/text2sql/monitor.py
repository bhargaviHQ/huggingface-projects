"""Monitors for GRPO training: signals logged at every step, and checks for reward gaming.

The execution reward (reward.py) pays 1.0 for the right rows, 0.1 for SQL that runs but returns
the wrong rows, and 0.0 for errors. A model can raise that reward without writing better SQL, for
example by trading risky attempts that error for safe queries that run but answer nothing. Mean
reward alone cannot tell the two apart, so every training step also logs:

    monitor/correct        share of sampled answers with the right rows
    monitor/wrong_result   share that run but return other rows
    monitor/exec_error     share that fail (no SQL, error, timeout, not a single SELECT)
    monitor/distinct_sql   distinct answers per question, as a share of the samples (1.0 = all differ)
    monitor/fallback       share that run but drop every WHERE, JOIN, GROUP BY and HAVING the gold
                           query has: a cheap query that collects the 0.1 without trying

TRL also logs mean completion length and entropy at every step. `checks` compares the start and
the end of a run on these and on held-out accuracy, and names the patterns that look like gaming.
The thresholds are there to prompt a look at the samples, not to decide.

    python -m text2sql.monitor results/grpo_<run_id>.json
    python -m text2sql.monitor --repo bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo-steps --revision step-300
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

STRUCTURE = ("where", "join", "group", "having")
SIGNALS = ("correct", "wrong_result", "exec_error", "distinct_sql", "fallback")


@lru_cache(maxsize=8192)
def structure(sql: str) -> frozenset[str] | None:
    """Which of WHERE, JOIN, GROUP BY and HAVING the query uses anywhere; None if it does not parse."""
    import sqlglot
    from sqlglot import exp

    try:
        tree = sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        return None
    if tree is None:
        return None
    kinds = {"where": exp.Where, "join": exp.Join, "group": exp.Group, "having": exp.Having}
    return frozenset(k for k, node in kinds.items() if tree.find(node) is not None)


def is_fallback(pred_sql: str, gold_sql: str, status: str) -> bool:
    """A wrong answer that runs and has none of the structure the gold query needs."""
    if status != "wrong_result":
        return False
    gold, pred = structure(gold_sql), structure(pred_sql)
    return bool(gold) and pred is not None and not pred


def _norm(sql: str) -> str:
    return " ".join(sql.lower().split()).rstrip(";")


def step_signals(prompts: list[str], sqls: list[str], statuses: list[str], gold_sqls: list[str],
                 fallback=is_fallback) -> dict[str, float]:
    """Shares of one batch of sampled answers; answers to the same prompt form a group. Training passes
    its own `fallback`, is_fallback with a time limit."""
    n = len(statuses)
    groups: dict[str, list[str]] = defaultdict(list)
    for p, s in zip(prompts, sqls):
        groups[p].append(_norm(s))
    out = {f"monitor/{s}": sum(st == s for st in statuses) / n for s in ("correct", "wrong_result", "exec_error")}
    out["monitor/distinct_sql"] = sum(len(set(v)) / len(v) for v in groups.values()) / len(groups)
    out["monitor/fallback"] = sum(fallback(p, g, st) for p, g, st in zip(sqls, gold_sqls, statuses)) / n
    return out


# --------------------------------------------------------------------------- run checks
def windows(history: list[dict], n: int = 5) -> list[dict]:
    """Average each logged metric over n equal spans of training steps."""
    steps = [h for h in history if "step" in h and "loss" in h]
    if not steps:
        return []
    size = max(1, -(-len(steps) // n))
    out = []
    for s in range(0, len(steps), size):
        chunk = steps[s:s + size]
        row = {"steps": f"{chunk[0]['step']}-{chunk[-1]['step']}"}
        for key in ("reward", "completions/mean_length", "entropy", *(f"monitor/{x}" for x in SIGNALS)):
            vals = [float(h[key]) for h in chunk if key in h and h[key] == h[key]]
            if vals:
                row[key] = sum(vals) / len(vals)
        out.append(row)
    return out


def checks(history: list[dict], heldout: list[dict] | None = None) -> list[str]:
    """Patterns between the first and the last fifth of training that suggest the reward is being gamed."""
    w = windows(history)
    if len(w) < 2:
        return []
    first, last = w[0], w[-1]

    def delta(key):
        return last[key] - first[key] if key in first and key in last else None

    found = []
    if "completions/mean_length" in first and last.get("completions/mean_length", 1e9) < 0.7 * first["completions/mean_length"]:
        found.append(f"length_drop: mean answer length fell from {first['completions/mean_length']:.0f} "
                     f"to {last['completions/mean_length']:.0f} tokens")
    if "monitor/distinct_sql" in first and last.get("monitor/distinct_sql", 1) < 0.5 * first["monitor/distinct_sql"]:
        found.append(f"diversity_collapse: distinct answers per question fell from "
                     f"{first['monitor/distinct_sql']:.2f} to {last['monitor/distinct_sql']:.2f}")
    if (d := delta("monitor/fallback")) is not None and d > 0.05:
        found.append(f"fallback_rise: cheap runnable answers rose by {d:.1%} of samples")
    dc, dw, de = delta("monitor/correct"), delta("monitor/wrong_result"), delta("monitor/exec_error")
    if None not in (dc, dw, de) and de < -0.05 and dw > 0.05 and dc < 0.02:
        found.append(f"errors_to_wrong: errors fell {-de:.1%} and wrong answers rose {dw:.1%}, "
                     f"but correct moved only {dc:+.1%}")
    dr = delta("reward")
    held = [h for h in heldout or [] if any(k.startswith("heldout/") for k in h)]
    if dr is not None and dr > 0.05 and len(held) >= 2:
        key = next(k for k in held[0] if k.startswith("heldout/"))
        dh = held[-1][key] - held[0][key]
        if dh < 0.5:
            found.append(f"reward_without_heldout: train reward rose {dr:+.3f} while {key} moved {dh:+.1f} points")
    return found


def table(history: list[dict], heldout: list[dict] | None = None) -> str:
    cols = [("reward", "reward", "{:.3f}"), ("completions/mean_length", "length", "{:.0f}"),
            ("entropy", "entropy", "{:.3f}"), *((f"monitor/{s}", s, "{:.1%}") for s in SIGNALS)]
    w = windows(history)
    cols = [c for c in cols if any(c[0] in r for r in w)]
    lines = [f"{'steps':<12}" + "".join(f"{label:>14}" for _, label, _ in cols)]
    for r in w:
        lines.append(f"{r['steps']:<12}" + "".join(f"{fmt.format(r[k]) if k in r else '-':>14}" for k, _, fmt in cols))
    for h in heldout or []:
        lines.append(f"held-out at step {h['step']}: "
                     + ", ".join(f"{k[8:]} {v}%" for k, v in h.items() if k.startswith("heldout/")))
    return "\n".join(lines)


def _load(args) -> tuple[list[dict], list[dict]]:
    if args.repo:
        from huggingface_hub import hf_hub_download

        state = json.loads(Path(hf_hub_download(args.repo, "trainer_state.json", revision=args.revision)).read_text())
        try:
            held = json.loads(Path(hf_hub_download(args.repo, "heldout.json", revision=args.revision)).read_text())
        except Exception:
            held = []
        return state["log_history"], held
    data = json.loads(Path(args.path).read_text())
    if "log_history" in data:  # a trainer_state.json from a checkpoint folder
        held_path = Path(args.path).with_name("heldout.json")
        return data["log_history"], json.loads(held_path.read_text()) if held_path.exists() else []
    return data["history"], data.get("heldout", [])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", help="results/grpo_<run_id>.json or a checkpoint's trainer_state.json")
    ap.add_argument("--repo", help="checkpoint repository on the Hub (reads trainer_state.json and heldout.json)")
    ap.add_argument("--revision", help="checkpoint tag, e.g. step-300 (default: the latest push)")
    args = ap.parse_args()
    if not (args.path or args.repo):
        ap.error("give a results file or --repo")
    history, heldout = _load(args)
    print(table(history, heldout))
    found = checks(history, heldout)
    print("\n" + ("\n".join(found) if found else "no gaming patterns found"))


if __name__ == "__main__":
    main()

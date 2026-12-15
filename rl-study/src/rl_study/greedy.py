"""Greedy results under the right-by-accident check: do GRPO's gains survive?

duckdb-text2sql scored run 2 and the GRPO adapter with greedy decoding on Spider validation (v1.1:
66.0% to 68.4%, exact McNemar p = 0.02) and on BIRD dev (with hints 17.9% to 19.7%, p = 0.011).
If some of the questions GRPO gained were answered right by accident (rl_study.robust), the gain
is smaller than it looks. This reruns every correct greedy answer on the altered databases and
recomputes accuracy and the paired test with only robust answers counted as correct.

    python -m rl_study.greedy --hub
    python -m rl_study.greedy results/grpo_<run_id>_predictions.jsonl results/bird_eval_<run_id>_predictions.jsonl

--hub downloads the two prediction files from the GRPO model repository (private: needs a token).
Only spider_val, bird_dev and bird_dev_hint are checked; bird_dev and bird_dev_hint are the same
questions with and without BIRD's hint in the prompt.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from .robust import CACHE, DEFAULT_KINDS, check_answer, is_robust, variants_for

GRPO_REPO = "bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo"
HUB_FILES = ("results/grpo_20261207-170919_predictions.jsonl", "results/bird_eval_20261214-015708_predictions.jsonl")
SETS = ("spider_val", "bird_dev", "bird_dev_hint")


def short(model: str) -> str:
    """"repo@run2" -> "run2"; ".../...-grpo" -> "grpo"; "base" and "grpo" stay."""
    if "@" in model:
        return model.rsplit("@", 1)[1]
    name = model.rsplit("/", 1)[-1]
    return "grpo" if name.endswith("-grpo") else name


def load_examples(sets=SETS) -> dict[str, dict[str, dict]]:
    """{set: {id: example}}; bird_dev reuses the bird_hint examples (same questions and gold SQL)."""
    from .data import load_set

    out = {}
    if "spider_val" in sets:
        out["spider_val"] = {ex["id"]: ex for ex in load_set("spider_val")}
    if {"bird_dev", "bird_dev_hint"} & set(sets):
        bird = {ex["id"]: ex for ex in load_set("bird_hint")}
        out.update({s: bird for s in ("bird_dev", "bird_dev_hint") if s in sets})
    return out


def read_predictions(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r["set"] in SETS:
                rows.append({**r, "model": short(r["model"])})
    return rows


def check(rows: list[dict], examples: dict[str, dict[str, dict]], kinds=DEFAULT_KINDS, timeout_s: float = 10.0,
          cache: Path = CACHE, log=print) -> list[dict]:
    """Each row with robust: True/False for correct answers, None otherwise. Each distinct
    (question, SQL) pair is checked once, whichever model and set it came from."""
    verdicts: dict[tuple[str, str], bool] = {}
    out = []
    todo = sum(r["correct"] for r in rows)
    done = 0
    for r in rows:
        ex = examples[r["set"]][r["id"]]
        if ex["db"] != r["db"]:
            raise ValueError(f"{r['set']} {r['id']}: predictions are for {r['db']}, the dataset has {ex['db']}; "
                             "they were made on another version of the dataset")
        if not r["correct"]:
            out.append({**r, "robust": None})
            continue
        key = (r["id"] if not r["set"].startswith("bird") else "bird:" + r["id"], r["pred_sql"])
        if key not in verdicts:
            outcomes = check_answer(ex["gold_sql"], r["pred_sql"], ex["ordered"],
                                    variants_for(ex["db_path"], cache=cache, kinds=kinds), timeout_s)
            verdicts[key] = is_robust(outcomes)
        out.append({**r, "robust": verdicts[key]})
        done += 1
        if done % 200 == 0 or done == todo:
            log(f"checked {done}/{todo} correct answers ({len(verdicts)} distinct)")
    return out


def mcnemar_p(gained: int, lost: int) -> float:
    """Exact two-sided McNemar test: the binomial test of gained against gained + lost at 1/2."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, j) for j in range(min(gained, lost) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summary(checked: list[dict]) -> dict:
    """Per set and model: questions, correct, robust; per set and pair of models: gained, lost and
    p, counting all correct answers and only robust ones."""
    by = defaultdict(dict)
    for r in checked:
        by[(r["set"], r["model"])][r["id"]] = r
    out: dict = {}
    for name in SETS:
        models = [m for (s, m) in by if s == name]
        if not models:
            continue
        acc = {}
        for m in models:
            rs = by[(name, m)].values()
            acc[m] = {"questions": len(rs), "correct": sum(r["correct"] for r in rs),
                      "robust": sum(r["robust"] is True for r in rs)}
        pairs = {}
        for a, b in zip(models, models[1:]):
            ids = sorted(set(by[(name, a)]) & set(by[(name, b)]))
            res = {}
            for mode in ("correct", "robust"):
                def ok(r):
                    return bool(r["correct"]) if mode == "correct" else r["robust"] is True
                g = sum(ok(by[(name, b)][i]) and not ok(by[(name, a)][i]) for i in ids)
                lo = sum(ok(by[(name, a)][i]) and not ok(by[(name, b)][i]) for i in ids)
                res[mode] = {"gained": g, "lost": lo, "p": round(mcnemar_p(g, lo), 4)}
            pairs[f"{a}:{b}"] = res
        out[name] = {"accuracy": acc, "pairs": pairs}
    return out


def table(s: dict) -> str:
    lines = []
    for name, d in s.items():
        lines += [f"### {name}", "", "| model | questions | accuracy | robust accuracy | fragile |", "|---|---|---|---|---|"]
        for m, a in d["accuracy"].items():
            q = a["questions"]
            lines.append(f"| {m} | {q} | {100 * a['correct'] / q:.1f}% | {100 * a['robust'] / q:.1f}% | "
                         f"{a['correct'] - a['robust']} |")
        lines += ["", "| pair | gained | lost | p | robust gained | robust lost | robust p |", "|---|---|---|---|---|---|---|"]
        for pair, r in d["pairs"].items():
            c, rb = r["correct"], r["robust"]
            lines.append(f"| {pair.replace(':', ' to ')} | {c['gained']} | {c['lost']} | {c['p']} | "
                         f"{rb['gained']} | {rb['lost']} | {rb['p']} |")
        lines.append("")
    return "\n".join(lines)


def _model_order(rows: list[dict]) -> list[dict]:
    """Rows in training order (base, run2, grpo) so pairs compare consecutive models."""
    rank = {"base": 0, "run2": 1, "grpo": 2}
    return sorted(rows, key=lambda r: rank.get(r["model"], 3))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="*_predictions.jsonl files from duckdb-text2sql")
    ap.add_argument("--hub", action="store_true", help=f"download the v1.1 and BIRD predictions from {GRPO_REPO}")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--out", type=Path, help="also write the summary as JSON")
    args = ap.parse_args()
    paths = list(args.files)
    if args.hub:
        from huggingface_hub import hf_hub_download

        paths += [Path(hf_hub_download(GRPO_REPO, f)) for f in HUB_FILES]
    if not paths:
        ap.error("give prediction files or --hub")
    rows = _model_order(read_predictions(paths))
    checked = check(rows, load_examples(sorted({r["set"] for r in rows})), timeout_s=args.timeout)
    s = summary(checked)
    print(table(s))
    if args.out:
        args.out.write_text(json.dumps(s, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Does the effect of GRPO change with model size? The same before/after comparison at each size.

    python -m rl_study.sizes results/samples_*.jsonl \\
        --effect 0.8B=run2:grpo --effect 2B=run2-2b:grpo-2b

An effect is AFTER minus BEFORE in pass@k, per question, for every k from 1 to the samples per
question. All effects are measured on the questions that every named model answered, so the sizes
are compared on the same questions. For each k the table shows each effect with a 95% paired
bootstrap interval, then each later effect minus the first (also paired over questions: the
per-question difference of differences is resampled).

The study's question in this shape: if GRPO only sharpens, its effect is positive at pass@1 and
falls to zero or below at large k. The k where it first stops being positive is reported per size;
a larger model reaching zero later (or never) would suggest RL helps it find answers it could not
sample before. Add --effect SFT-0.8B=base:run2 and so on to compare SFT the same way.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .passk import bootstrap_ci, ks_for, paired_diff_ci
from .report import _pk, aligned, load


def parse_effect(spec: str) -> tuple[str, str, str]:
    """"NAME=BEFORE:AFTER" -> (name, before, after)."""
    name, eq, pair = spec.partition("=")
    before, colon, after = pair.partition(":")
    if not (eq and colon and name and before and after):
        raise ValueError(f"expected NAME=BEFORE:AFTER, got {spec!r}")
    return name, before, after


def _row(mean: float, low: float, high: float) -> dict:
    return {"mean": round(mean, 4), "low": round(low, 4), "high": round(high, 4)}


def first_nonpositive_k(rows: list[dict], ks: list[int]) -> int | None:
    """Smallest k whose effect is zero or below, or None if it stays positive."""
    return next((k for k, r in zip(ks, rows) if r["mean"] <= 0), None)


def size_effects(models: dict[str, list[dict]], effects: list[tuple[str, str, str]], set_name: str,
                 n_boot: int = 10_000) -> dict | None:
    """Per k: each effect, and each later effect minus the first, on the questions all models answered.
    None if no question was answered by all of them."""
    names = {m for _, b, a in effects for m in (b, a)}
    ids, by_id = aligned({m: models[m] for m in names}, set_name)
    if not ids:
        return None
    kmax = min(by_id[m][i]["n"] for m in names for i in ids)
    ks = ks_for(kmax)
    per_k = {name: {k: _pk(by_id[a], ids, k) - _pk(by_id[b], ids, k) for k in ks} for name, b, a in effects}
    out = {"set": set_name, "questions": len(ids), "ks": ks, "effects": {}, "versus_first": {}}
    for name, b, a in effects:
        rows = [_row(*bootstrap_ci(per_k[name][k], n_boot)) for k in ks]
        out["effects"][name] = {"before": b, "after": a, "rows": rows,
                                "first_nonpositive_k": first_nonpositive_k(rows, ks)}
    first = effects[0][0]
    for name, _, _ in effects[1:]:
        out["versus_first"][name] = [_row(*paired_diff_ci(per_k[name][k], per_k[first][k], n_boot)) for k in ks]
    return out


def _pct(r: dict) -> str:
    return f"{100 * r['mean']:+.1f} ({100 * r['low']:+.1f} to {100 * r['high']:+.1f})"


def table(result: dict) -> str:
    effects, versus = result["effects"], result["versus_first"]
    first = next(iter(effects))
    heads = [f"{n}: {e['after']} - {e['before']}" for n, e in effects.items()]
    heads += [f"{n} minus {first}" for n in versus]
    lines = [f"### {result['set']} ({result['questions']} questions answered by every model)", "",
             "Points of pass@k, 95% paired bootstrap intervals.", "",
             "| k | " + " | ".join(heads) + " |", "|---|" + "---|" * len(heads)]
    for j, k in enumerate(result["ks"]):
        cells = [_pct(e["rows"][j]) for e in effects.values()] + [_pct(v[j]) for v in versus.values()]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines.append("")
    for n, e in effects.items():
        k = e["first_nonpositive_k"]
        lines.append(f"{n}: " + (f"the gain is gone by k={k}." if k else "still positive at the largest k."))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--effect", action="append", required=True, metavar="NAME=BEFORE:AFTER",
                    help="a before/after pair of model labels, e.g. 2B=run2-2b:grpo-2b (repeatable; "
                         "later ones are compared with the first)")
    ap.add_argument("--json", type=Path, help="also write the numbers here")
    args = ap.parse_args()
    try:
        effects = [parse_effect(s) for s in args.effect]
    except ValueError as e:
        ap.error(str(e))
    models = load(args.files)
    unknown = sorted({m for _, b, a in effects for m in (b, a)} - set(models))
    if unknown:
        ap.error(f"unknown models {unknown}; the files have {sorted(models)}")
    results = []
    for name in sorted({r["set"] for rs in models.values() for r in rs}):
        res = size_effects(models, effects, name)
        if res is None:
            print(f"### {name}: no question answered by every model\n")
            continue
        results.append(res)
        print(table(res))
    if args.json:
        args.json.write_text(json.dumps(results, indent=1) + "\n")
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()

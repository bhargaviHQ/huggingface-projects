"""pass@k along a GRPO run: when are questions gained and lost?

The longer GRPO run pushes a checkpoint every 100 steps, tagged step-100, step-200, ... in
bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo-steps. Sampling each one (rl_study.sample with
--model <repo>@step-<N>) gives files labelled step-<N>; run 2, where GRPO starts, is step 0.

    python -m rl_study.trajectory results/samples_run2_*.jsonl results/samples_step-*.jsonl \\
        --out results/trajectory.png

prints, per set:
  - pass@1, pass@4 and pass@16 at each step, on the questions every checkpoint answered;
  - per question, the step where it was first solved (some sample right) and whether it was solved
    at the last step; questions that switch between solved and unsolved more than once are counted,
    since with 16 samples a question near pass@16's edge can switch by chance;
  - the transitions (rl_study.transitions) between each pair of consecutive checkpoints.

If GRPO only sharpens, pass@1 rises along the run while pass@16 stays flat or falls, and few
questions are solved for the first time after step 0. Pass --robust with *_robust.jsonl files to
count only answers that survive the altered databases (rl_study.robust).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from . import transitions
from .passk import bootstrap_ci
from .report import _pk, aligned, load, use_robust

START = "run2"
KS = (1, 4, 16)
# ordinal blue ramp (steps 250, 450 and 650 of the reference palette), light to dark as k grows
K_STYLE = {1: ("#84b9f3", "o"), 4: ("#257de0", "s"), 16: ("#0f4a96", "^")}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def step_of(label: str, start: str = START) -> int | None:
    """Training step of a model label: the start model is 0, step-<N> is N, anything else None."""
    if label == start:
        return 0
    m = re.fullmatch(r"step-(\d+)", label)
    return int(m.group(1)) if m else None


def steps(models: dict[str, list[dict]], start: str = START) -> dict[int, str]:
    """{step: label} for the models on the trajectory, in step order."""
    found = {step_of(m, start): m for m in models if step_of(m, start) is not None}
    return dict(sorted(found.items()))


def curve(models: dict[str, list[dict]], set_name: str, ks=KS, start: str = START, n_boot: int = 2000) -> dict:
    """{"steps", "questions", k: {"mean", "low", "high"}} on the questions every checkpoint answered."""
    by_step = steps(models, start)
    ids, by_id = aligned({m: models[m] for m in by_step.values()}, set_name)
    out: dict = {"steps": list(by_step), "questions": len(ids)}
    if not ids:
        return out
    kmax = min(r["n"] for d in by_id.values() for r in d.values())
    for k in (k for k in ks if k <= kmax):
        rows = [bootstrap_ci(_pk(by_id[m], ids, k), n_boot=n_boot) for m in by_step.values()]
        out[k] = {"mean": [r[0] for r in rows], "low": [r[1] for r in rows], "high": [r[2] for r in rows]}
    return out


def question_paths(models: dict[str, list[dict]], set_name: str, start: str = START) -> dict:
    """Per question: solved (some sample right) at each step; summarized as first-solved step,
    solved at the end, and the number of switches between solved and unsolved."""
    by_step = steps(models, start)
    ids, by_id = aligned({m: models[m] for m in by_step.values()}, set_name)
    order = list(by_step)
    first_solved: dict[int, int] = dict.fromkeys(order, 0)
    never = lost = gained = flipping = 0
    for i in ids:
        solved = [by_id[by_step[s]][i]["n_correct"] > 0 for s in order]
        switches = sum(a != b for a, b in zip(solved, solved[1:]))
        flipping += switches > 1
        if not any(solved):
            never += 1
            continue
        first = order[solved.index(True)]
        first_solved[first] += 1
        gained += first > order[0] and solved[-1]
        lost += solved[0] and not solved[-1]
    return {"questions": len(ids), "first_solved": first_solved, "never": never,
            "solved_at_start": first_solved.get(order[0], 0) if order else 0,
            "new_and_kept": gained, "lost_by_end": lost, "switched_more_than_once": flipping}


def table(models: dict[str, list[dict]], set_name: str, ks=KS, start: str = START) -> str:
    c = curve(models, set_name, ks, start)
    if not c["questions"]:
        return f"### {set_name}: no questions answered at every step"
    shown = [k for k in ks if k in c]
    lines = [f"### {set_name} along the GRPO run ({c['questions']} questions, step 0 = {start})", "",
             "| step | " + " | ".join(f"pass@{k}" for k in shown) + " |", "|---" * (len(shown) + 1) + "|"]
    for j, s in enumerate(c["steps"]):
        cells = [f"{100 * c[k]['mean'][j]:.1f}% ({100 * c[k]['low'][j]:.1f} to {100 * c[k]['high'][j]:.1f})"
                 for k in shown]
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    p = question_paths(models, set_name, start)
    later = {s: n for s, n in p["first_solved"].items() if s and n}
    lines += ["", f"Solved at step 0: {p['solved_at_start']}. First solved later: "
              + (", ".join(f"{n} at step {s}" for s, n in later.items()) or "none")
              + f". Never solved: {p['never']}.",
              f"New and still solved at the last step: {p['new_and_kept']}. Solved at step 0 but not at the last "
              f"step: {p['lost_by_end']}. Switched between solved and unsolved more than once: "
              f"{p['switched_more_than_once']}."]
    by_step = steps(models, start)
    pairs = list(zip(by_step.items(), list(by_step.items())[1:]))
    if pairs:
        lines += ["", "| from | to | newly solved | lost | sharpened | dulled | significant (p < 0.05) |",
                  "|---|---|---|---|---|---|---|"]
        for (s0, m0), (s1, m1) in pairs:
            ids, by_id = aligned({m0: models[m0], m1: models[m1]}, set_name)
            r = transitions.compare(by_id[m0], by_id[m1], ids)
            sig = sum(r["significant"].values())
            n = r["counts"]
            lines.append(f"| {s0} | {s1} | {n['newly_solved']} | {n['lost']} | {n['sharpened']} | {n['dulled']} | {sig} |")
    return "\n".join(lines)


def plot(models: dict[str, list[dict]], out: Path, sets: list[str] | None = None, ks=KS,
         start: str = START) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plot import label_positions

    sets = sets or sorted({r["set"] for rs in models.values() for r in rs})
    data = {s: curve(models, s, ks, start) for s in sets}
    sets = [s for s in sets if data[s]["questions"]]
    fig, axes = plt.subplots(1, len(sets), figsize=(5.2 * len(sets), 4.2), squeeze=False, sharey=True)
    for ax, s in zip(axes[0], sets):
        c = data[s]
        x = np.array(c["steps"])
        ends = []
        for k in (k for k in ks if k in c):
            color, marker = K_STYLE.get(k, ("#257de0", "o"))
            ax.fill_between(x, c[k]["low"], c[k]["high"], color=color, alpha=0.12, linewidth=0)
            ax.plot(x, c[k]["mean"], color=color, marker=marker, markersize=6, linewidth=2,
                    markeredgecolor="white", markeredgewidth=1.5)
            ends.append((c[k]["mean"][-1], f"pass@{k}"))
        span = x.max() - x.min() if len(x) > 1 else 1
        for label, y in label_positions(ends).items():
            ax.text(x[-1] + 0.03 * span, y, label, va="center", ha="left", fontsize=9, color=TEXT)
        ax.set_xlim(x.min() - 0.03 * span, x.max() + 0.2 * span)
        ax.set_title(f"{s} ({c['questions']} questions)", fontsize=11, color=TEXT, loc="left")
        ax.set_xlabel(f"GRPO step (0 = {start})", color=MUTED)
        ax.set_xticks(x)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED)
    axes[0][0].set_ylabel("share of questions solved", color=MUTED)
    fig.text(0.01, 0.01, "Bands: 95% bootstrap intervals over questions. Every checkpoint is scored on the same "
             "questions.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--start", default=START, help="label of the model GRPO started from (step 0)")
    ap.add_argument("--robust", action="store_true", help="count only answers that survive altered databases")
    ap.add_argument("--out", type=Path, help="also save the figure here (needs the plot group)")
    args = ap.parse_args()
    models = load(args.files)
    if len(steps(models, args.start)) < 2:
        ap.error(f"need {args.start} and at least one step-<N> label; the files have {sorted(models)}")
    if args.robust:
        try:
            models = use_robust(models)
        except ValueError as e:
            ap.error(str(e))
    for s in sorted({r["set"] for rs in models.values() for r in rs}):
        print(table(models, s, start=args.start) + "\n")
    if args.out:
        print("wrote", plot(models, args.out, start=args.start))


if __name__ == "__main__":
    main()

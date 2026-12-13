"""pass@k curves: one panel per set, one line per model, k on a log2 axis, 95% bootstrap bands.

    uv run --group plot python -m rl_study.plot results/samples_*.jsonl --out results/passk.png

If GRPO only sharpens, its line starts above the line of the model it was trained from and the two
meet or cross at large k. Each model keeps one color and one marker in every figure; the model
name sits at the end of its line, so identity never depends on color alone. The numbers behind the
figure are the tables of `rl_study.report`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .passk import bootstrap_ci, ks_for
from .report import _pk, aligned, load

# categorical slots 1-3 of the dataviz reference palette (validated, light surface); a model keeps
# its slot whatever else is plotted
STYLE = {"base": ("#257de0", "o"), "run2": ("#f47230", "s"), "grpo": ("#00b894", "^")}
EXTRA = [("#f2a600", "D"), ("#ee7fac", "v"), ("#008a17", "P")]  # slots 4-6, for other labels in order
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def curves(models: dict[str, list[dict]], set_name: str) -> dict[str, dict[str, list[float]]]:
    """{model: {k, mean, low, high}} for one set, every model on the same questions."""
    ids, by_id = aligned(models, set_name)
    if not ids:
        return {}
    kmax = min(r["n"] for d in by_id.values() for r in d.values() if r["id"] in ids)
    out = {}
    for m, recs in by_id.items():
        rows = [bootstrap_ci(_pk(recs, ids, k), n_boot=2000) for k in ks_for(kmax)]
        out[m] = {"k": ks_for(kmax), "mean": [r[0] for r in rows], "low": [r[1] for r in rows],
                  "high": [r[2] for r in rows], "questions": len(ids)}
    return out


def ordered(models: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Training order (base, run2, grpo), then any other labels as given."""
    known = [m for m in STYLE if m in models]
    return {m: models[m] for m in known + [m for m in models if m not in STYLE]}


def style_for(labels: list[str]) -> dict[str, tuple[str, str]]:
    others = iter(EXTRA)
    return {m: STYLE[m] if m in STYLE else next(others) for m in labels}


def plot(models: dict[str, list[dict]], out: Path, sets: list[str] | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = ordered(models)
    sets = sets or sorted({r["set"] for rs in models.values() for r in rs})
    data = {s: curves(models, s) for s in sets}
    styles = style_for(list(models))
    fig, axes = plt.subplots(1, len(sets), figsize=(4.6 * len(sets), 3.8), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], sets):
        cs = data[s]
        for m, c in cs.items():
            color, marker = styles[m]
            ax.fill_between(c["k"], c["low"], c["high"], color=color, alpha=0.12, linewidth=0)
            ax.plot(c["k"], c["mean"], color=color, linewidth=2, marker=marker, markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=m, zorder=3)
        _end_labels(ax, cs)
        n = next(iter(cs.values()))["questions"] if cs else 0
        ax.set_title(f"{s} ({n:,} questions)", color=TEXT, fontsize=11, loc="left")
        ax.set_xscale("log", base=2)
        ks = next(iter(cs.values()))["k"] if cs else [1]
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlim(ks[0] / 1.25, ks[-1] * 2.4)  # room for the end labels
        ax.set_xlabel("k (samples per question)", color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
    axes[0][0].set_ylabel("pass@k", color=MUTED)
    axes[0][0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=len(labels), labelcolor=TEXT)
    fig.text(0.01, 0.01, "Bands: 95% bootstrap interval over questions.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def label_positions(ends: list[tuple[float, str]], gap: float = 0.045) -> dict[str, float]:
    """y for each end label: labels closer than `gap` form a cluster, spread `gap` apart and centred
    on the cluster's line ends, so tied lines get labels on both sides of the shared point."""
    clusters: list[list[tuple[float, str]]] = []
    for y, m in sorted(ends):
        if clusters and y - clusters[-1][-1][0] < gap:
            clusters[-1].append((y, m))
        else:
            clusters.append([(y, m)])
    out = {}
    for cl in clusters:
        centre = sum(y for y, _ in cl) / len(cl)
        for i, (_, m) in enumerate(cl):
            out[m] = centre + (i - (len(cl) - 1) / 2) * gap
    return out


def _end_labels(ax, cs: dict) -> None:
    """Model names at the right end of each line."""
    pos = label_positions([(c["mean"][-1], m) for m, c in cs.items()])
    for m, c in cs.items():
        ax.annotate(m, (c["k"][-1] * 1.12, pos[m]), va="center", color=TEXT, fontsize=9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/passk.png"))
    ap.add_argument("--sets", type=lambda s: s.split(","), help="comma-separated; default all")
    args = ap.parse_args()
    print(plot(load(args.files), args.out, args.sets))


if __name__ == "__main__":
    main()

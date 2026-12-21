"""pass@k curves: one panel per set, one line per model, k on a log2 axis, 95% bootstrap bands.

    uv run --group plot python -m rl_study.plot results/samples_*.jsonl --out results/passk.png

If GRPO only sharpens, its line starts above the line of the model it was trained from and the two
meet or cross at large k. Each model keeps one color and one marker in every figure; the model
name sits at the end of its line, so identity never depends on color alone. The numbers behind the
figure are the tables of `rl_study.report`.

A larger model's runs carry a size suffix (base-2b, run2-2b, grpo-2b): each keeps the color and marker
of the same stage at 0.8B and is drawn dashed, so a stage reads as one color across sizes. With
more than one size the figure gets one row of panels per size, on a shared y axis.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .passk import bootstrap_ci, ks_for
from .report import _pk, aligned, load

# categorical slots 1-3 of the dataviz reference palette (validated, light surface); a model keeps
# its slot whatever else is plotted
STYLE = {"base": ("#257de0", "o"), "run2": ("#f47230", "s"), "grpo": ("#00b894", "^")}
SIZE_SUFFIXES = ("-2b",)  # labels with one of these are the same stage at another size
EXTRA = [("#f2a600", "D"), ("#ee7fac", "v"), ("#008a17", "P")]  # slots 4-6, for other labels in order
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# panel titles, in the order the README tables use; other sets follow, sorted, under their own name
SET_NAMES = {"spider_val": "Spider validation", "bird_hint": "BIRD dev, with hints"}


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


def stage(label: str) -> str:
    """The training stage a label stands for: "run2-2b" -> "run2"; other labels are their own stage."""
    for suffix in SIZE_SUFFIXES:
        if label.endswith(suffix) and label[: -len(suffix)] in STYLE:
            return label[: -len(suffix)]
    return label


def ordered(models: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Training order (base, run2, grpo), each followed by its larger-size runs, then any other labels as given."""
    known = [m for st in STYLE for m in [st] + [st + s for s in SIZE_SUFFIXES] if m in models]
    return {m: models[m] for m in known + [m for m in models if m not in known]}


def style_for(labels: list[str]) -> dict[str, tuple[str, str]]:
    others = iter(EXTRA)
    return {m: STYLE[stage(m)] if stage(m) in STYLE else next(others) for m in labels}


def linestyle(label: str) -> str:
    return "--" if stage(label) != label else "-"


def size_of(label: str) -> str:
    """"" for the 0.8B runs and other labels, the suffix ("-2b") for a larger size."""
    return label[len(stage(label)):]


def by_size(models: dict[str, list[dict]]) -> dict[str, dict[str, list[dict]]]:
    """Models split by size, the default size first; one group when there is one size."""
    groups: dict[str, dict[str, list[dict]]] = {}
    for m, rs in models.items():
        groups.setdefault(size_of(m), {})[m] = rs
    return dict(sorted(groups.items(), key=lambda kv: kv[0] != ""))


def plot(models: dict[str, list[dict]], out: Path, sets: list[str] | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = ordered(models)
    found = {r["set"] for rs in models.values() for r in rs}
    sets = sets or [s for s in SET_NAMES if s in found] + sorted(found - set(SET_NAMES))
    groups = by_size(models)
    styles = style_for(list(models))
    fig, axes = plt.subplots(len(groups), len(sets), figsize=(4.6 * len(sets), 3.8 * len(groups)),
                             sharey=True, squeeze=False)
    for row, (size, group) in zip(axes, groups.items()):
        for ax, s in zip(row, sets):
            cs = curves(group, s)
            for m, c in cs.items():
                color, marker = styles[m]
                ax.fill_between(c["k"], c["low"], c["high"], color=color, alpha=0.12, linewidth=0)
                ax.plot(c["k"], c["mean"], color=color, linewidth=2, linestyle=linestyle(m), marker=marker,
                        markersize=6, markeredgecolor="white", markeredgewidth=1.5, label=m, zorder=3)
            _end_labels(ax, cs)
            n = next(iter(cs.values()))["questions"] if cs else 0
            title = f"{SET_NAMES.get(s, s)} ({n:,} questions)" + (f", {size.lstrip('-').upper()}" if len(groups) > 1 and size else
                                                ", 0.8B" if len(groups) > 1 else "")
            ax.set_title(title, color=TEXT, fontsize=11, loc="left")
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
        row[0].set_ylabel("pass@k", color=MUTED)
    axes[0][0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    handles, labels = [], []
    for row in axes:
        h, lab = row[0].get_legend_handles_labels()
        handles, labels = handles + h, labels + lab
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=len(labels), labelcolor=TEXT)
    fig.text(0.01, 0.01, "Bands: 95% bootstrap interval over questions.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1 - 0.07 / len(groups)))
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
    def spread(cl):
        centre = sum(y for y, _ in cl) / len(cl)
        return [centre + (i - (len(cl) - 1) / 2) * gap for i in range(len(cl))]

    # a spread cluster can reach its neighbour; merge such pairs until every label is `gap` apart
    merged = True
    while merged:
        merged = False
        for i in range(len(clusters) - 1):
            if spread(clusters[i + 1])[0] - spread(clusters[i])[-1] < gap - 1e-12:
                clusters[i:i + 2] = [clusters[i] + clusters[i + 1]]
                merged = True
                break
    return {m: y for cl in clusters for (_, m), y in zip(cl, spread(cl))}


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

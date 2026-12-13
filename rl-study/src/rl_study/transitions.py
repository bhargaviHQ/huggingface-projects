"""What changed, question by question, from one model to the next (for example run2 -> grpo).

Each question falls in one category, from the correct counts c_before / n and c_after / n:
  newly_solved   never right before, right at least once after
  lost           right at least once before, never after
  sharpened      right in both, more often after
  dulled         right in both, less often after
  unchanged      right in both, equally often
  never          never right in either

With 16 samples a question that is right 5% of the time shows 0 of 16 about 44% of the time, so a
category count alone overstates change. Each question also gets a two-sided Fisher exact test on
its 2x2 table (right / wrong x before / after); `significant` counts only the questions with
p < 0.05. Coverage (solved at least once) answers the subset question directly: if GRPO only
sharpens, nearly everything it solves was already solved before.
"""

from __future__ import annotations

from math import comb

CATEGORIES = ("newly_solved", "lost", "sharpened", "dulled", "unchanged", "never")


def category(c_before: int, c_after: int, n_before: int, n_after: int) -> str:
    if c_before == 0 and c_after == 0:
        return "never"
    if c_before == 0:
        return "newly_solved"
    if c_after == 0:
        return "lost"
    rb, ra = c_before / n_before, c_after / n_after
    return "sharpened" if ra > rb else "dulled" if ra < rb else "unchanged"


def fisher_p(c1: int, n1: int, c2: int, n2: int) -> float:
    """Two-sided Fisher exact test p-value for c1 of n1 vs c2 of n2 (sum of tables no likelier
    than the observed one, given the margins)."""
    total_c, total_n = c1 + c2, n1 + n2
    denom = comb(total_n, total_c)

    def prob(x: int) -> float:
        return comb(n1, x) * comb(n2, total_c - x) / denom

    observed = prob(c1)
    lo, hi = max(0, total_c - n2), min(n1, total_c)
    return min(1.0, sum(p for x in range(lo, hi + 1) if (p := prob(x)) <= observed * (1 + 1e-9)))


def compare(before: dict[str, dict], after: dict[str, dict], ids: list[str], alpha: float = 0.05) -> dict:
    """Counts per category (all, and significant at alpha), coverage, and the ids in each category.
    before/after map question id -> sample record (n, n_correct)."""
    counts = dict.fromkeys(CATEGORIES, 0)
    significant = dict.fromkeys(CATEGORIES, 0)
    members: dict[str, list[str]] = {c: [] for c in CATEGORIES}
    for i in ids:
        b, a = before[i], after[i]
        cat = category(b["n_correct"], a["n_correct"], b["n"], a["n"])
        counts[cat] += 1
        members[cat].append(i)
        if cat not in ("never", "unchanged") and fisher_p(b["n_correct"], b["n"], a["n_correct"], a["n"]) < alpha:
            significant[cat] += 1
    solved_before = {i for i in ids if before[i]["n_correct"] > 0}
    solved_after = {i for i in ids if after[i]["n_correct"] > 0}
    return {
        "questions": len(ids),
        "counts": counts,
        "significant": significant,
        "coverage": {"before": len(solved_before), "after": len(solved_after),
                     "both": len(solved_before & solved_after), "either": len(solved_before | solved_after)},
        "ids": members,
    }


def table(result: dict, before: str, after: str, set_name: str) -> str:
    cov = result["coverage"]
    lines = [f"### {set_name}: {before} -> {after} ({result['questions']} questions)", "",
             "| change | questions | significant (Fisher p < 0.05) |", "|---|---|---|"]
    for c in CATEGORIES:
        sig = "" if c in ("never", "unchanged") else str(result["significant"][c])
        lines.append(f"| {c.replace('_', ' ')} | {result['counts'][c]} | {sig} |")
    lines += ["", f"Solved at least once: {before} {cov['before']}, {after} {cov['after']}, "
                  f"both {cov['both']}, either {cov['either']}.", ""]
    return "\n".join(lines)

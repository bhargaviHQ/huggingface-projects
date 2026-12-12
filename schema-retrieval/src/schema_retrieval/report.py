"""Markdown tables for the README from evaluation results (results/<retriever>_<set>.json).

    uv run python -m schema_retrieval.report results/*.json

prints two tables: every result file as a row (sets in a fixed order, then retrievers), and, for
each set, complete@5 by how many tables the questions need. Text-to-SQL summaries
(results/sql_<set>.json, from sql_eval) get their own two tables: accuracy per schema condition, and
accuracy by whether retrieval kept every needed table. The README's numbers are pasted from this
output rather than typed, so they always match a results file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SET_ORDER = ["spider_validation", "wide5_validation", "wide10_validation"]
RETRIEVER_ORDER = ["gold", "random", "schema-order", "keyword", "bm25", "minilm", "bge-small"]  # others after, by name;
# "<name>+joins" follows <name>
COLUMNS = ["complete@3", "complete@5", "complete@10"]


def _order(results: list[dict]) -> list[dict]:
    def key(r):
        s, n = r["set"], r["retriever"]
        return (SET_ORDER.index(s) if s in SET_ORDER else len(SET_ORDER), s,
                RETRIEVER_ORDER.index(base) if (base := n.removesuffix("+joins")) in RETRIEVER_ORDER
                else len(RETRIEVER_ORDER), base, n)
    return sorted(results, key=key)


def _pct(v: float) -> str:
    return f"{v:.1f}%"


def main_table(results: list[dict]) -> str:
    lines = ["| Set | Retriever | " + " | ".join(COLUMNS) + " | Tables needed (median) |",
             "|---|---|" + "---|" * len(COLUMNS) + "---|"]
    for r in _order(results):
        t = r["tables"]
        lines.append(f"| `{r['set']}` | {r['retriever']} | " + " | ".join(_pct(t[c]) for c in COLUMNS)
                     + f" | {t['needed']:g} |")
    return "\n".join(lines)


def by_gold_size_table(results: list[dict], metric: str = "complete@5") -> str:
    buckets = sorted({b for r in results for b in r.get("tables_by_gold_size", {})})
    head = [f"{b} table{'s' if b != '1' else ''}" for b in buckets]
    lines = ["| Set | Retriever | " + " | ".join(head) + " |", "|---|---|" + "---|" * len(buckets)]
    sizes = {}
    for r in _order(results):
        by = r.get("tables_by_gold_size", {})
        sizes.update({b: v["questions"] for b, v in by.items()})
        cells = [_pct(by[b][metric]) if b in by else "" for b in buckets]
        lines.append(f"| `{r['set']}` | {r['retriever']} | " + " | ".join(cells) + " |")
    note = ", ".join(f"{b}: {sizes[b]}" for b in buckets)
    return "\n".join(lines) + f"\n\n{metric}; questions per column: {note}."


def _p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.2g}"


def sql_table(summary: dict) -> str:
    base = "full"
    lines = [f"| Schema in the prompt | Accuracy | Gained / lost vs {base} | p | Prompt tokens (mean) |",
             "|---|---|---|---|---|"]
    for name, c in summary["conditions"].items():
        vs = "" if name == base else f"{c[f'gained_vs_{base}']} / {c[f'lost_vs_{base}']} | {_p(c['p'])}"
        lines.append(f"| {name} | {_pct(c['accuracy'])} | {vs or ' | '} | {c['prompt_tokens']:,} |")
    return "\n".join(lines)


def sql_complete_table(summary: dict) -> str:
    lines = [f"| Retriever | All needed tables in top {summary['k']} | Accuracy | Some missing | Accuracy |",
             "|---|---|---|---|---|"]
    for name, d in summary["retrieval_complete"].items():
        c, i = d.get("complete", {"n": 0}), d.get("incomplete", {"n": 0})
        cells = [f"{x['n']} | {_pct(x['accuracy'])}" if x["n"] else "0 | " for x in (c, i)]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load(paths: list[Path]) -> list[dict]:
    return [json.loads(Path(p).read_text()) for p in paths]


if __name__ == "__main__":
    rs = load([Path(p) for p in sys.argv[1:]])
    sql = [r for r in rs if "conditions" in r]
    rs = [r for r in rs if "conditions" not in r]
    out = [main_table(rs) + "\n\n" + by_gold_size_table(rs)] if rs else []
    out += [f"`{s['set']}`, {s['questions']} questions\n\n" + sql_table(s) + "\n\n" + sql_complete_table(s)
            for s in sql]
    print("\n\n".join(out))

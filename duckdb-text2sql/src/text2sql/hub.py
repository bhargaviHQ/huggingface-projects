"""Assemble dataset folders for upload to the Hugging Face Hub.

Run after the pipeline that produces the dataset (`python -m text2sql.spider` or `python -m text2sql.synth`):
    python -m text2sql.hub spider      # -> data/hf/spider-duckdb
    python -m text2sql.hub synth       # -> data/hf/duckdb-text2sql-synth
Then upload (requires `hf auth login`):
    hf upload <user>/<name> data/hf/<name> --repo-type dataset
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

from . import spider, synth

ROOT = Path(__file__).resolve().parents[2]
CARDS = ROOT / "dataset_cards"
HF_ROOT = ROOT / "data" / "hf"
SPLITS = ("train", "validation")


def _assemble(src: Path, dst: Path, card: str, extra_files: tuple[str, ...] = ()) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "data").mkdir(parents=True)
    for split in SPLITS:
        shutil.copy(src / f"{split}.parquet", dst / "data" / f"{split}.parquet")
    with zipfile.ZipFile(dst / "databases.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for db in sorted((src / "databases").glob("*.duckdb")):
            z.write(db, f"databases/{db.name}")
    for name in extra_files:
        shutil.copy(src / name, dst / name)
    (dst / "README.md").write_text(card)
    return dst


def _fill_counts(card: str, report: dict) -> str:
    for split in SPLITS:
        r = report[split]
        card = card.replace(f"{{{split}_total}}", f"{r['total']:,}")
        card = card.replace(f"{{{split}_verified}}", f"{r['status'].get('verified', 0):,}")
    return card


def _table(header: str, rows: list[tuple[str, int, int]]) -> str:
    lines = [f"| {header} | train | validation |" if header else "| | train | validation |", "|---|---|---|"]
    lines += [f"| {label} | {a:,} | {b:,} |" for label, a, b in rows]
    return "\n".join(lines)


def build(src: Path = spider.OUT, dst: Path = HF_ROOT / "spider-duckdb") -> Path:
    """Spider converted to DuckDB."""
    report = json.loads((src / "report.json").read_text())
    card = _fill_counts((CARDS / "spider-duckdb.md").read_text(), report)
    card = card.replace("{stats_table}", stats_table(report))
    return _assemble(src, dst, card)


def stats_table(report: dict) -> str:
    """Markdown table of Spider pipeline outcomes per split, generated from report.json."""
    rows = [
        ("Spider examples", lambda r: r["total"]),
        ("Kept (verified)", lambda r: r["status"].get("verified", 0)),
        ("  via plain transpile", lambda r: r["verified_by_method"].get("plain", 0)),
        ("  via type-aware transpile", lambda r: r["verified_by_method"].get("typed", 0)
                                                 + r["verified_by_method"].get("qualified", 0)),
        ("Rejected: tie at a LIMIT", lambda r: r["status"].get("tie", 0)),
        ("Rejected: result mismatch", lambda r: r["status"].get("mismatch", 0)),
        ("Rejected: empty result", lambda r: r["status"].get("empty_result", 0)),
        ("Rejected: DuckDB error", lambda r: r["status"].get("duckdb_error", 0)),
        ("Rejected: SQLite error", lambda r: r["status"].get("sqlite_error", 0)),
        ("Rejected: duplicate question", lambda r: r["status"].get("duplicate", 0)),
    ]
    out = _table("", [(label, get(report["train"]), get(report["validation"])) for label, get in rows])
    rewrites = [(f"`{k}`", report["train"]["verified_with_rewrite"].get(k, 0),
                 report["validation"]["verified_with_rewrite"].get(k, 0))
                for k in ("double_quoted_string", "bare_group_by_column", "like_to_ilike",
                          "readable_aliases")]
    return out + "\n\n" + _table("Rewrite applied (kept examples)", rewrites)


def build_synth(src: Path = synth.OUT, dst: Path = HF_ROOT / "duckdb-text2sql-synth") -> Path:
    """Template-generated DuckDB-specific examples."""
    report = json.loads((src / "report.json").read_text())
    card = _fill_counts((CARDS / "duckdb-text2sql-synth.md").read_text(), report)
    card = card.replace("{stats_table}", synth_stats_table(report))
    card = card.replace("{feature_table}", synth_feature_table(report))
    return _assemble(src, dst, card, extra_files=("report.json",))


def synth_stats_table(report: dict) -> str:
    tr, va = report["train"], report["validation"]
    rows = [("Databases", len(tr["databases"]), len(va["databases"])),
            ("Generated candidates", tr["total"], va["total"])]
    labels = {"verified": "Kept (verified)", "mismatch": "Rejected: tie (queries disagree)",
              "trivial_result": "Rejected: trivial result", "empty_result": "Rejected: empty result"}
    statuses = sorted(set(tr["status"]) | set(va["status"]), key=lambda s: (s != "verified", s))
    rows += [(labels.get(s, f"Rejected: {s}"), tr["status"].get(s, 0), va["status"].get(s, 0))
             for s in statuses]
    return _table("", rows)


def synth_feature_table(report: dict) -> str:
    tr, va = report["train"]["verified_by_feature"], report["validation"]["verified_by_feature"]
    feats = sorted(set(tr) | set(va), key=lambda f: (-(tr.get(f, 0) + va.get(f, 0)), f))
    return _table("Feature", [(f"`{f}`", tr.get(f, 0), va.get(f, 0)) for f in feats])


BUILDERS = {"spider": build, "synth": build_synth}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", nargs="?", choices=sorted(BUILDERS), default="spider")
    out = BUILDERS[ap.parse_args().dataset]()
    for p in sorted(out.rglob("*")):
        if p.is_file():
            print(f"{p.stat().st_size / 1e6:8.1f} MB  {p.relative_to(out)}")

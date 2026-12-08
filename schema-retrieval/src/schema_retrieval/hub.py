"""Assemble the evaluation set for the Hugging Face Hub.

    uv run python -m schema_retrieval.data      # builds data/eval/
    uv run python -m schema_retrieval.hub       # writes data/hf/schema-retrieval-eval/

The output folder has one Parquet file per config and split, report.json and the README filled
from dataset_cards/schema-retrieval-eval.md. Uploading is a separate, manual step.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .data import DATA_DIR, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
CARD = ROOT / "dataset_cards" / "schema-retrieval-eval.md"
FILES = {  # (config, split) -> file in data/eval
    ("spider", "train"): "spider_train",
    ("spider", "validation"): "spider_validation",
    ("wide5", "validation"): "wide5_validation",
    ("wide10", "validation"): "wide10_validation",
}


def report_key(name: str) -> str:
    """Key of a file's entry in data/eval/report.json (the plain Spider sets are under the split name)."""
    return name.removeprefix("spider_")


def fill_card(card: str, report: dict) -> str:
    rows = []
    for (config, split), name in FILES.items():
        r = report[report_key(name)]
        t = r["tables_per_database"]
        rows.append(f"| `{config}` | {split} | {r['examples']:,} | {r['databases']} | {t['mean']:g} / {t['max']} |")
    sizes = report["validation"]["gold_tables_per_question"]
    gold = ", ".join(f"{k}: {v:,}" for k, v in sizes.items())
    return (card.replace("{shape_table}", "\n".join(rows)).replace("{gold_sizes}", gold)
            .replace("{revision}", report["source"]["revision"]))


def assemble(data_dir: Path = DATA_DIR, card_path: Path = CARD) -> Path:
    out = data_dir / "hf" / "schema-retrieval-eval"
    shutil.rmtree(out, ignore_errors=True)
    for (config, split), name in FILES.items():
        rows = [asdict(e) for e in read_jsonl(data_dir / "eval" / f"{name}.jsonl")]
        (out / config).mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), out / config / f"{split}.parquet")
    report = json.loads((data_dir / "eval" / "report.json").read_text())
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "README.md").write_text(fill_card(card_path.read_text(), report))
    return out


if __name__ == "__main__":
    print(f"wrote {assemble()}")

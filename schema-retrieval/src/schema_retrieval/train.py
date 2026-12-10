"""Fine-tune a small embedding model to retrieve tables, on triplets from schema_retrieval.pairs.

    uv run --group embed python -m schema_retrieval.train --out models/bge-small-tables
    uv run --group embed python -m schema_retrieval.train --out models/smoke --max-rows 512   # CPU check

Starts from one of the pinned models in schema_retrieval.embed (bge-small by default) and trains
with MultipleNegativesRankingLoss: for each question, its gold table has to score above the hard
negative of its row and above every other table in the batch. Rows that share a question are
kept out of the same batch, since another gold table of the same question is not a negative.

Settings are fixed, not tuned on the evaluation sets: one epoch, batch 64, learning rate 2e-5,
10% warmup, seed 0. The query instruction is saved with the model (as its "query" prompt), so
the evaluation uses the same one as training. On a GPU (Kaggle T4) the full set takes a few
minutes with fp16; on a laptop CPU `--max-rows` trains on a slice to check that everything runs.

Writes the model to --out with training_info.json (data, settings, steps, loss, time, device).
`--push REPO` uploads it to the Hugging Face Hub as a private repository.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from .data import DATA_DIR
from .embed import MODELS

ROOT = Path(__file__).resolve().parents[2]


def load_rows(path: Path, max_rows: int | None = None, seed: int = 0) -> list[dict]:
    """Triplets without their ids, in a seeded random order, the first `max_rows` of them."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    random.Random(seed).shuffle(rows)
    rows = rows[:max_rows] if max_rows else rows
    return [{k: r[k] for k in ("anchor", "positive", "negative")} for r in rows]


def train(rows: list[dict], base: str, out: Path, epochs: float = 1.0, batch_size: int = 64,
          lr: float = 2e-5, seed: int = 0) -> dict:
    import torch
    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    from sentence_transformers.training_args import BatchSamplers

    spec = MODELS[base]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(spec.repo, revision=spec.revision, device=device)
    model.prompts = {"query": spec.query_prefix} if spec.query_prefix else {}
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=epochs, per_device_train_batch_size=batch_size,
        learning_rate=lr, warmup_steps=0.1, seed=seed, fp16=device == "cuda",
        batch_sampler=BatchSamplers.NO_DUPLICATES, save_strategy="no", logging_steps=10, report_to="none")
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=Dataset.from_list(rows),
                                         loss=losses.MultipleNegativesRankingLoss(model))
    start = time.time()
    result = trainer.train()
    seconds = round(time.time() - start)
    model.save(str(out))
    losses_logged = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    info = {"base": spec.repo, "base_revision": spec.revision, "query_prompt": spec.query_prefix,
            "rows": len(rows), "epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed,
            "steps": result.global_step, "train_loss": round(result.training_loss, 4),
            "loss_first_logged": losses_logged[0] if losses_logged else None,
            "loss_last_logged": losses_logged[-1] if losses_logged else None,
            "seconds": seconds, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    (out / "training_info.json").write_text(json.dumps(info, indent=2))
    return info


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="bge-small", choices=sorted(MODELS))
    ap.add_argument("--triplets", type=Path, default=DATA_DIR / "train" / "triplets_wide10.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "bge-small-tables")
    ap.add_argument("--max-rows", type=int, help="train on the first N shuffled triplets (CPU check)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--push", metavar="REPO", help="upload to this Hub repository (private)")
    args = ap.parse_args(argv)

    rows = load_rows(args.triplets, args.max_rows)
    info = train(rows, args.base, args.out, args.epochs, args.batch_size, args.lr)
    print(json.dumps(info, indent=2))
    if args.push:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer(str(args.out)).push_to_hub(args.push, private=True,
                                                         commit_message="Fine-tuned table retriever")
    return info


if __name__ == "__main__":
    main()

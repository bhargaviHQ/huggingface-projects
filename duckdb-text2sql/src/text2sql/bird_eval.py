"""Greedy execution accuracy on BIRD-DuckDB dev, with and without BIRD's evidence hint.

Scores the base model and any number of LoRA adapters under identical conditions (the prompt,
greedy decoding and precision used by sft.py), on two sets built from the same questions:
  bird_dev        question only
  bird_dev_hint   question plus BIRD's `evidence` hint (the usual BIRD setting)

Run (one GPU, e.g. a Kaggle T4; the GRPO adapter is private, so HF_TOKEN must be set):
    python -m text2sql.bird_eval --smoke
    python -m text2sql.bird_eval \\
        --adapter bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora@run2 \\
        --adapter bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo --push
"""

from __future__ import annotations

import argparse
import json
import random
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

from .sft import RESULTS, WORK, Config, _read_parquet, evaluate_adapter, evaluate_model, load_model

BIRD_REPO = "bhargavis/bird-duckdb"
BIRD_REVISION = "v1"  # tag on the Hub; pinned so a dataset update cannot change a run silently
RESULTS_REPO = "bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo"


def bird_files(work: Path = WORK) -> dict[str, Path]:
    """Download BIRD-DuckDB from the Hub (the validation parquet and the databases)."""
    from huggingface_hub import hf_hub_download

    files = {"validation": Path(hf_hub_download(BIRD_REPO, "data/validation.parquet", repo_type="dataset",
                                                revision=BIRD_REVISION))}
    db_dir = work / "bird_databases"
    if not db_dir.exists():
        z = hf_hub_download(BIRD_REPO, "databases.zip", repo_type="dataset", revision=BIRD_REVISION)
        tmp = work / "bird_unzip"
        with zipfile.ZipFile(z) as f:
            f.extractall(tmp)
        (tmp / "databases").rename(db_dir)
        tmp.rmdir()
    files["databases"] = db_dir
    return files


def bird_sets(rows: list[dict], db_dir: Path, sample: int = 0, seed: int = 42) -> dict[str, list[dict]]:
    """The same questions twice: without and with the evidence hint. Each example has the fields
    sft.evaluate_model and evaluate.score_sql expect; `difficulty` is BIRD's label."""
    if sample:
        rows = random.Random(seed).sample(rows, min(sample, len(rows)))
    plain = [{"id": r["id"], "db": r["db_id"], "db_path": str(db_dir / f"{r['db_id']}.duckdb"),
              "schema": r["schema"], "question": r["question"], "gold_sql": r["sql"],
              "ordered": r["ordered"], "difficulty": r["difficulty"]} for r in rows]
    hinted = [{**ex, "evidence": r["evidence"]} for ex, r in zip(plain, rows)]
    return {"bird_dev": plain, "bird_dev_hint": hinted}


def by_difficulty(records: list[dict]) -> dict[str, dict[str, float]]:
    """Execution accuracy per (set, difficulty), from evaluate_model's records."""
    out: dict[str, dict[str, float]] = {}
    groups: dict[tuple[str, str], list[bool]] = {}
    for r in records:
        groups.setdefault((r["set"], r["difficulty"]), []).append(bool(r["correct"]))
    for (s, d), ok in sorted(groups.items()):
        out.setdefault(s, {})[d] = round(100 * sum(ok) / len(ok), 1)
    return out


def run(cfg: Config, adapters: tuple[str, ...], sample: int = 0, push: bool = False) -> dict:
    import torch

    torch.manual_seed(cfg.seed)
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    files = bird_files()
    sets = bird_sets(_read_parquet(files["validation"]), files["databases"], sample, cfg.seed)
    if cfg.smoke:
        sets = {k: v[:8] for k, v in sets.items()}
    model, tok = load_model(cfg)
    results = {"base": evaluate_model(model, tok, sets, cfg, "base")}
    for spec in adapters:
        results[spec], model = evaluate_adapter(model, tok, sets, cfg, spec)

    run_id = time.strftime("%Y%m%d-%H%M%S") + ("-smoke" if cfg.smoke else "")
    summary = {"run_id": run_id, "config": asdict(cfg), "dataset": f"{BIRD_REPO}@{BIRD_REVISION}",
               "questions": len(sets["bird_dev"]),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "models": {k: {"summary": v["summary"], "by_difficulty": by_difficulty(v["records"])}
                          for k, v in results.items()}}
    paths = [RESULTS / f"bird_eval_{run_id}.json", RESULTS / f"bird_eval_{run_id}_predictions.jsonl"]
    paths[0].write_text(json.dumps(summary, indent=2))
    with open(paths[1], "w") as f:
        for which, res in results.items():
            for rec in res["records"]:
                f.write(json.dumps({"model": which, **rec}) + "\n")
    print_table(summary)
    if push and not cfg.smoke:
        from huggingface_hub import upload_file

        for p in paths:
            upload_file(path_or_fileobj=str(p), path_in_repo=f"results/{p.name}", repo_id=RESULTS_REPO)
        print(f"results uploaded to https://huggingface.co/{RESULTS_REPO} (private)")
    return summary


def print_table(summary: dict) -> None:
    models = summary["models"]
    labels = [k.rsplit("@", 1)[-1] if "@" in k else k.rsplit("/", 1)[-1] for k in models]
    print("\n" + f"{'set':<28}" + "".join(f"{lab[-14:]:>15}" for lab in labels))
    first = next(iter(models.values()))
    for name in first["summary"]:
        rows = [(name, lambda m, n=name: m["summary"][n]["execution_accuracy"])]
        rows += [(f"  {d}", lambda m, n=name, d=d: m["by_difficulty"][n].get(d, 0.0))
                 for d in ("simple", "moderate", "challenging") if d in first["by_difficulty"][name]]
        for label, get in rows:
            print(f"{label:<28}" + "".join(f"{get(m):>14}%" for m in models.values()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="8 questions per set")
    ap.add_argument("--model-id", default=Config.model_id)
    ap.add_argument("--adapter", action="append", default=[], metavar="REPO[@REVISION]",
                    help="LoRA adapter to score after the base model (repeatable)")
    ap.add_argument("--sample", type=int, default=0, help="random subset of N questions (0 = all)")
    ap.add_argument("--max-new-tokens", type=int, default=Config.max_new_tokens)
    ap.add_argument("--push", action="store_true", help=f"upload results to {RESULTS_REPO}")
    args = ap.parse_args()
    cfg = Config(model_id=args.model_id, smoke=args.smoke, max_new_tokens=args.max_new_tokens)
    run(cfg, tuple(args.adapter), args.sample, args.push)


if __name__ == "__main__":
    main()

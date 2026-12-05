"""Reinforcement learning with execution rewards (phase 3): GRPO on top of the run 2 adapter.

GRPO samples several answers per question, scores each with the execution reward (reward.py), and
pushes the model towards the answers that scored above the group's average. A question where all
samples score the same (all right, or all wrong) gives no learning signal. Run 2 was trained on
these exact questions, so most of them are probably answered right every time; a scan finds the
ones that are not.

Two jobs, each on one GPU (the Kaggle notebook notebooks/kaggle_grpo.ipynb runs them):

    python -m text2sql.grpo scan --push
        Samples answers from the run 2 adapter for a random set of training questions and records
        how many come out right. Also measures how long sampling takes, to size the training run.

    python -m text2sql.grpo train --scan results/grpo_scan_<run_id>.jsonl --push
        Continues training the run 2 adapter with TRL's GRPOTrainer on the questions the scan found
        mixed (some samples right, some wrong). Scores run 2 and the new adapter on the same
        evaluation sets as phase 2, before and after training, in the same session.

torch, transformers, peft and trl are imported inside functions, like in sft.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from . import sft
from .reward import execution_reward, score

HUB_REPO = "bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo"


@dataclass
class Config:
    model_id: str = "Qwen/Qwen3.5-0.8B"
    start_adapter: str = "bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora@run2"
    hub_repo: str = HUB_REPO
    seed: int = 42
    # scan
    scan_questions: int = 1000      # random training questions to sample answers for
    scan_batch: int = 4             # questions per generate call (each gives num_generations sequences)
    # GRPO
    num_generations: int = 8        # answers sampled per question
    temperature: float = 1.0
    max_completion_length: int = 256
    questions_per_step: int = 4     # 4 x 8 = 32 completions per optimizer step
    lr: float = 1e-5
    beta: float = 0.0               # no KL penalty and no reference model (TRL's default)
    max_steps: int = 0              # 0 = one pass over the selected questions
    fp16: bool = True
    smoke: bool = False
    eval_batch_size: int = 8
    max_new_tokens: int = 256       # evaluation, as in sft.py


# --------------------------------------------------------------------------- questions
def question_pool(spider_train: Path, spider_dbs: Path, synth_dir: Path) -> list[dict]:
    """All training questions (Spider-DuckDB and the DuckDB-specific set) with what the reward needs."""
    rows = []
    for path, db_dir in ((spider_train, spider_dbs), (synth_dir / "train.parquet", synth_dir / "databases")):
        for r in sft._read_parquet(path):
            rows.append({"id": r["id"], "source": r["source"], "db": r["db_id"],
                         "db_path": str(db_dir / f"{r['db_id']}.duckdb"), "schema": r["schema"],
                         "question": r["question"], "gold_sql": r["sql"], "ordered": bool(r["ordered"])})
    return rows


def sample_questions(pool: list[dict], n: int, seed: int) -> list[dict]:
    return random.Random(seed).sample(pool, min(n, len(pool)))


def mixed(scan: list[dict]) -> list[str]:
    """Ids of questions where some sampled answers were right and some were not."""
    return [s["id"] for s in scan if 0 < s["n_correct"] < s["n"]]


def scan_summary(scan: list[dict]) -> dict:
    out = {}
    for source in sorted({s["source"] for s in scan}) + ["all"]:
        rows = [s for s in scan if source in ("all", s["source"])]
        out[source] = {"questions": len(rows),
                       "always_right": sum(s["n_correct"] == s["n"] for s in rows),
                       "never_right": sum(s["n_correct"] == 0 for s in rows),
                       "mixed": sum(0 < s["n_correct"] < s["n"] for s in rows),
                       "mean_reward": round(sum(sum(s["rewards"]) / s["n"] for s in rows) / max(1, len(rows)), 3)}
    return out


# --------------------------------------------------------------------------- model
def load_with_adapter(cfg: Config, trainable: bool):
    from peft import PeftModel

    model, tok = sft.load_model(sft.Config(model_id=cfg.model_id))
    repo, rev = sft.parse_adapter(cfg.start_adapter)
    model = PeftModel.from_pretrained(model, repo, revision=rev, is_trainable=trainable)
    return model, tok


def sample(model, tok, prompts: list[str], k: int, batch_size: int, max_new_tokens: int,
           temperature: float) -> list[list[str]]:
    """k sampled completions per prompt."""
    import torch

    tok.padding_side = "left"
    device = next(model.parameters()).device
    out: list[list[str]] = []
    for s in range(0, len(prompts), batch_size):
        enc = tok(prompts[s:s + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                             enabled=device.type == "cuda"):
            gen = model.generate(**enc, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                                 num_return_sequences=k, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [texts[i * k:(i + 1) * k] for i in range(len(texts) // k)]
    return out


def run_scan(cfg: Config, questions: list[dict], model, tok, log=print) -> list[dict]:
    from .prompt import extract_sql

    model.eval()
    prompts = [sft.prompt_text(tok, q["schema"], q["question"]) for q in questions]
    records, t0 = [], time.time()
    for s in range(0, len(questions), 50):
        chunk = questions[s:s + 50]
        texts = sample(model, tok, prompts[s:s + 50], cfg.num_generations, cfg.scan_batch,
                       cfg.max_completion_length, cfg.temperature)
        for q, answers in zip(chunk, texts):
            rewards = [score(q["db_path"], q["gold_sql"], q["ordered"], extract_sql(a))[0] for a in answers]
            records.append({"id": q["id"], "source": q["source"], "db": q["db"], "n": len(rewards),
                            "n_correct": sum(r == 1.0 for r in rewards), "rewards": rewards})
        done = len(records)
        log(f"scan {done}/{len(questions)}  {(time.time() - t0) / done:.1f}s per question")
    return records


def grpo_args(cfg: Config, out_dir: Path, steps: int, on_gpu: bool):
    from trl import GRPOConfig

    return GRPOConfig(
        output_dir=str(out_dir), seed=cfg.seed, report_to="none", save_strategy="no",
        logging_steps=1,
        per_device_train_batch_size=cfg.num_generations, gradient_accumulation_steps=cfg.questions_per_step,
        num_generations=cfg.num_generations, max_completion_length=cfg.max_completion_length,
        temperature=cfg.temperature, top_p=1.0, beta=cfg.beta,
        learning_rate=cfg.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=min(10, steps // 10),
        max_steps=steps, fp16=cfg.fp16 and on_gpu, bf16=False, use_cpu=not on_gpu,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
    )


def update_check(history: list[dict], before: dict, model) -> dict:
    """Did training change the model? With fp16, the gradient scaler skips steps whose gradients
    overflow (logged as grad_norm nan) while it lowers its scale; if every step is skipped, the
    adapter is unchanged and the evaluation after training only repeats the one before."""
    import torch

    norms = [float(h["grad_norm"]) for h in history if "grad_norm" in h]
    changed = sum(not torch.equal(p.detach().float(), before[n]) for n, p in model.named_parameters() if n in before)
    return {"steps": len(norms), "finite_grad_steps": sum(math.isfinite(x) for x in norms),
            "lora_tensors_changed": changed, "lora_tensors": len(before)}


def grpo_train(cfg: Config, model, tok, questions: list[dict], out_dir: Path,
               reward_funcs=None) -> tuple[list[dict], dict]:
    """Continue training `model` (a trainable PeftModel) with GRPO. Prompts are passed as text already
    run through the chat template, so they are exactly the prompts used in SFT and evaluation.
    Returns the trainer's log history and update_check()."""
    import torch
    from datasets import Dataset
    from trl import GRPOTrainer

    ds = Dataset.from_list([{"prompt": sft.prompt_text(tok, q["schema"], q["question"]), "db_path": q["db_path"],
                             "gold_sql": q["gold_sql"], "ordered": q["ordered"]} for q in questions])
    steps = cfg.max_steps or max(1, len(questions) // cfg.questions_per_step)
    trainer = GRPOTrainer(model=model, reward_funcs=reward_funcs or [execution_reward], train_dataset=ds,
                          args=grpo_args(cfg, out_dir, steps, torch.cuda.is_available()), processing_class=tok)
    before = {n: p.detach().float().clone() for n, p in model.named_parameters() if "lora_" in n}
    trainer.train()
    model.eval()
    check = update_check(trainer.state.log_history, before, model)
    print(f"steps with finite gradients: {check['finite_grad_steps']} of {check['steps']}; "
          f"LoRA tensors changed: {check['lora_tensors_changed']} of {check['lora_tensors']}")
    return trainer.state.log_history, check


# --------------------------------------------------------------------------- jobs
def _push(cfg: Config, paths: list[Path], model=None, tok=None) -> None:
    from huggingface_hub import create_repo, upload_file

    create_repo(cfg.hub_repo, private=True, exist_ok=True)
    if model is not None:
        model.push_to_hub(cfg.hub_repo, private=True)
        tok.push_to_hub(cfg.hub_repo, private=True)
    for p in paths:
        upload_file(path_or_fileobj=str(p), path_in_repo=f"results/{p.name}", repo_id=cfg.hub_repo)
    print(f"pushed to https://huggingface.co/{cfg.hub_repo} (private)")


def _spider_and_synth():
    spider = sft.spider_files()
    return spider, sft.synth_files()


def scan_job(cfg: Config, push: bool) -> dict:
    spider, synth_dir = _spider_and_synth()
    pool = question_pool(spider["train"], spider["databases"], synth_dir)
    questions = sample_questions(pool, 16 if cfg.smoke else cfg.scan_questions, cfg.seed)
    model, tok = load_with_adapter(cfg, trainable=False)
    t0 = time.time()
    records = run_scan(cfg, questions, model, tok)
    seconds = time.time() - t0
    run_id = time.strftime("%Y%m%d-%H%M%S") + ("-smoke" if cfg.smoke else "")
    summary = {"run_id": run_id, "config": asdict(cfg), "seconds": round(seconds),
               "seconds_per_question": round(seconds / len(records), 2), "summary": scan_summary(records)}
    sft.RESULTS.mkdir(exist_ok=True)
    scan_path, summary_path = sft.RESULTS / f"grpo_scan_{run_id}.jsonl", sft.RESULTS / f"grpo_scan_{run_id}.json"
    scan_path.write_text("".join(json.dumps(r) + "\n" for r in records))
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["summary"], indent=2))
    print(f"{summary['seconds_per_question']}s per question for {cfg.num_generations} samples; wrote {scan_path}")
    if push and not cfg.smoke:
        _push(cfg, [scan_path, summary_path])
    return summary


def _scan_file(spec: str, cfg: Config) -> Path:
    """A local path, or a file name under results/ in the GRPO Hub repository."""
    p = Path(spec)
    if p.exists():
        return p
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(cfg.hub_repo, f"results/{p.name}"))


def train_job(cfg: Config, scan_spec: str, push: bool) -> dict:
    import torch

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    spider, synth_dir = _spider_and_synth()
    pool = {q["id"]: q for q in question_pool(spider["train"], spider["databases"], synth_dir)}
    scan = [json.loads(line) for line in _scan_file(scan_spec, cfg).read_text().splitlines()]
    questions = [pool[i] for i in mixed(scan)]
    if cfg.smoke:
        # enough steps for the fp16 gradient scaler to settle, so the smoke test shows whether training
        # actually updates the adapter (see update_check)
        questions, cfg.max_steps = questions[:24], 6
    print(f"GRPO questions: {len(questions)} of {len(scan)} scanned (mixed results)")

    ecfg = sft.Config(smoke=cfg.smoke, eval_batch_size=cfg.eval_batch_size, max_new_tokens=cfg.max_new_tokens)
    sets = sft.eval_sets(ecfg, spider, synth_dir)
    model, tok = load_with_adapter(cfg, trainable=True)
    model.print_trainable_parameters()
    label = cfg.start_adapter
    before = sft.evaluate_model(model, tok, sets, ecfg, label)

    run_id = time.strftime("%Y%m%d-%H%M%S") + ("-smoke" if cfg.smoke else "")
    out_dir = sft.WORK / f"grpo-{run_id}"
    t0 = time.time()
    history, check = grpo_train(cfg, model, tok, questions, out_dir)
    train_seconds = round(time.time() - t0)
    after = sft.evaluate_model(model, tok, sets, ecfg, "grpo")

    model.save_pretrained(out_dir / "adapter")
    tok.save_pretrained(out_dir / "adapter")
    result = {"run_id": run_id, "config": asdict(cfg), "scan": scan_spec, "train_questions": len(questions),
              "train_seconds": train_seconds, "update_check": check, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available()
              else "cpu", "history": history, "before": before["summary"], "after": after["summary"]}
    sft.RESULTS.mkdir(exist_ok=True)
    res_path, pred_path = sft.RESULTS / f"grpo_{run_id}.json", sft.RESULTS / f"grpo_{run_id}_predictions.jsonl"
    res_path.write_text(json.dumps(result, indent=2, default=str))
    with open(pred_path, "w") as f:
        for which, res in ((label, before), ("grpo", after)):
            for rec in res["records"]:
                f.write(json.dumps({"model": which, **rec}) + "\n")
    print(f"\n{'set':<12}{'before':>10}{'after':>10}")
    for name in result["before"]:
        print(f"{name:<12}{result['before'][name]['execution_accuracy']:>9}%{result['after'][name]['execution_accuracy']:>9}%")
    if push and not cfg.smoke:
        _push(cfg, [res_path, pred_path], model, tok)
    return result


def main() -> None:
    # Kaggle's T4 x2 shows two GPUs; transformers' Trainer then wraps the model in nn.DataParallel,
    # which GRPOTrainer refuses. One GPU is enough for a 0.8B model. Set before torch sees CUDA.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=("scan", "train"))
    ap.add_argument("--scan", help="scan file (train job): a local path or a results/ file name in the Hub repo")
    ap.add_argument("--smoke", action="store_true", help="a few questions and 2 GRPO steps, to check the setup")
    ap.add_argument("--push", action="store_true", help="upload results (and the adapter) to the Hub, private")
    ap.add_argument("--questions", type=int, default=Config.scan_questions, help="scan: questions to sample")
    ap.add_argument("--max-steps", type=int, default=0, help="train: optimizer steps (0 = one pass)")
    ap.add_argument("--lr", type=float, default=Config.lr)
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args()
    cfg = Config(scan_questions=args.questions, max_steps=args.max_steps, lr=args.lr, fp16=not args.no_fp16,
                 smoke=args.smoke)
    if args.job == "scan":
        scan_job(cfg, args.push)
    else:
        if not args.scan:
            ap.error("train needs --scan")
        train_job(cfg, args.scan, args.push)


if __name__ == "__main__":
    main()

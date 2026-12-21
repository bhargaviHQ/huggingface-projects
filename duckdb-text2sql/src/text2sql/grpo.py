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

The 2B replication passes the model and repos explicitly:

    python -m text2sql.grpo scan --push --model-id Qwen/Qwen3.5-2B \
        --start-adapter bhargavis/duckdb-text2sql-qwen3.5-2b-lora \
        --hub-repo bhargavis/duckdb-text2sql-qwen3.5-2b-grpo \
        --checkpoint-repo bhargavis/duckdb-text2sql-qwen3.5-2b-grpo-steps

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
from .longrun import Watchdog, retry
from .reward import execution_reward, score

HUB_REPO = "bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo"
# longer runs push every checkpoint here, tagged step-<N>; HUB_REPO keeps the v1.1 adapter on main
CHECKPOINT_REPO = "bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo-steps"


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
    micro_batch: int = 0            # completions per forward pass (0 = num_generations)
    lr: float = 1e-5
    beta: float = 0.0               # no KL penalty and no reference model (TRL's default)
    max_steps: int = 0              # 0 = one pass over the selected questions
    checkpoint_every: int = 0       # push a checkpoint every N steps (0 = none, only the final adapter)
    checkpoint_repo: str = CHECKPOINT_REPO
    heldout_questions: int = 300    # Spider validation questions scored greedily at each checkpoint
    stall_minutes: float = 30.0     # end a training run that makes no progress for this long (0 = never)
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

    # checkpoints keep the optimizer and scheduler state, so a run can resume in a new Kaggle session;
    # only the last two stay on local disk, every one is pushed (HubCheckpoints)
    saving = {"save_strategy": "steps", "save_steps": cfg.checkpoint_every, "save_total_limit": 2} \
        if cfg.checkpoint_every else {"save_strategy": "no"}
    total = cfg.questions_per_step * cfg.num_generations
    micro = cfg.micro_batch or cfg.num_generations
    if total % micro:
        raise ValueError(f"micro batch {micro} must divide {total} completions per step")
    return GRPOConfig(
        output_dir=str(out_dir), seed=cfg.seed, report_to="none", **saving,
        logging_steps=1,
        # the effective batch stays questions_per_step x num_generations completions; a smaller
        # micro_batch only splits it into more forward passes (for larger models on a T4)
        per_device_train_batch_size=micro, gradient_accumulation_steps=total // micro,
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


# --------------------------------------------------------------------------- checkpoints
def step_tag(step: int) -> str:
    return f"step-{step}"


def upload_checkpoint(repo: str, folder: Path, step: int) -> None:
    """Push a checkpoint folder (adapter, optimizer and scheduler state, trainer_state.json, heldout.json)
    to the root of `repo` and tag the commit, so `repo@step-<N>` loads the adapter as it was at step N."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    commit = api.upload_folder(repo_id=repo, folder_path=str(folder), commit_message=f"GRPO checkpoint at step {step}")
    api.create_tag(repo, tag=step_tag(step), revision=commit.oid, exist_ok=True)
    print(f"pushed {repo}@{step_tag(step)}")


def latest_checkpoint(repo: str) -> int | None:
    """Highest step-<N> tag in the checkpoint repository, or None if there is none."""
    from huggingface_hub import list_repo_refs
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        tags = [t.name for t in list_repo_refs(repo).tags]
    except RepositoryNotFoundError:
        return None
    steps = [int(t[5:]) for t in tags if t.startswith("step-") and t[5:].isdigit()]
    return max(steps, default=None)


def download_checkpoint(repo: str, step: int, out_dir: Path) -> Path:
    """The pushed checkpoint as a local folder named the way Trainer expects for resume_from_checkpoint."""
    from huggingface_hub import snapshot_download

    path = out_dir / f"checkpoint-{step}"
    snapshot_download(repo, revision=step_tag(step), local_dir=str(path))
    return path


def checkpoint_callback(evaluate=None, upload=None, heldout: list[dict] | None = None):
    """A TrainerCallback that, after each checkpoint is written, scores the held-out questions (evaluate),
    adds the result to heldout.json in the checkpoint, and pushes the checkpoint (upload). Either may be None.
    A push that keeps failing does not end the training: it is tried again after the next checkpoint and
    at the end, for as long as the folder is on disk (the last two are)."""
    from transformers import TrainerCallback

    class HubCheckpoints(TrainerCallback):
        def __init__(self):
            self.heldout = list(heldout or [])
            self.unsent: list[tuple[Path, int]] = []

        def send(self):
            left = []
            for folder, step in self.unsent:
                if not folder.exists():
                    print(f"checkpoint {step} was never pushed and is gone from disk", flush=True)
                    continue
                try:
                    retry(lambda: upload(folder, step), tries=3)
                except Exception as e:  # noqa: BLE001 - hours of training matter more than one push
                    print(f"checkpoint {step} not pushed, training goes on: {type(e).__name__}: {e}", flush=True)
                    left.append((folder, step))
            self.unsent = left

        def on_save(self, args, state, control, model=None, **_):
            folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if evaluate is not None:
                was_training = model.training
                model.eval()
                self.heldout.append({"step": state.global_step, **evaluate(model, state.global_step)})
                model.train(was_training)
            (folder / "heldout.json").write_text(json.dumps(self.heldout, indent=2))
            if upload is not None:
                self.unsent.append((folder, state.global_step))
                self.send()

        def on_train_end(self, args, state, control, **_):
            self.send()

    return HubCheckpoints()


def progress_callback(pat):
    """A TrainerCallback that calls pat() whenever training moves: a step done, a checkpoint scored and pushed."""
    from transformers import TrainerCallback

    class Progress(TrainerCallback):
        def on_step_end(self, args, state, control, **_):
            pat()

        def on_save(self, args, state, control, **_):
            pat()

    return Progress()


def grpo_train(cfg: Config, model, tok, questions: list[dict], out_dir: Path,
               reward_funcs=None, callbacks=(), resume_from: Path | None = None) -> tuple[list[dict], dict]:
    """Continue training `model` (a trainable PeftModel) with GRPO. Prompts are passed as text already
    run through the chat template, so they are exactly the prompts used in SFT and evaluation.
    resume_from: a checkpoint folder; the adapter, optimizer, scheduler and step count continue from it.
    Returns the trainer's log history and update_check()."""
    import torch
    from datasets import Dataset
    from trl import GRPOTrainer

    ds = Dataset.from_list([{"prompt": sft.prompt_text(tok, q["schema"], q["question"]), "db_path": q["db_path"],
                             "gold_sql": q["gold_sql"], "ordered": q["ordered"]} for q in questions])
    steps = cfg.max_steps or max(1, len(questions) // cfg.questions_per_step)
    trainer = GRPOTrainer(model=model, reward_funcs=reward_funcs or [execution_reward], train_dataset=ds,
                          args=grpo_args(cfg, out_dir, steps, torch.cuda.is_available()), processing_class=tok,
                          callbacks=list(callbacks))
    before = {n: p.detach().float().clone() for n, p in model.named_parameters() if "lora_" in n}
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    model.eval()
    check = update_check(trainer.state.log_history, before, model)
    print(f"steps with finite gradients: {check['finite_grad_steps']} of {check['steps']}; "
          f"LoRA tensors changed: {check['lora_tensors_changed']} of {check['lora_tensors']}")
    return trainer.state.log_history, check


# --------------------------------------------------------------------------- jobs
def _push(cfg: Config, paths: list[Path], model=None, tok=None, repo: str | None = None) -> None:
    from huggingface_hub import create_repo, upload_file

    repo = repo or cfg.hub_repo
    create_repo(repo, private=True, exist_ok=True)
    if model is not None:
        model.push_to_hub(repo, private=True)
        tok.push_to_hub(repo, private=True)
    for p in paths:
        upload_file(path_or_fileobj=str(p), path_in_repo=f"results/{p.name}", repo_id=repo)
    print(f"pushed to https://huggingface.co/{repo} (private)")


def _spider_and_synth():
    spider = sft.spider_files()
    return spider, sft.synth_files()


def read_scans(specs: list[str], cfg: Config) -> list[dict]:
    """Records of one or more scan files; a question scanned twice keeps its later record."""
    by_id = {}
    for spec in specs:
        for line in _scan_file(spec, cfg).read_text().splitlines():
            rec = json.loads(line)
            by_id[rec["id"]] = rec
    return list(by_id.values())


def scan_job(cfg: Config, push: bool, skip: list[str] = ()) -> dict:
    """skip: earlier scan files; their questions are left out, so a new scan adds different questions."""
    spider, synth_dir = _spider_and_synth()
    done = {r["id"] for r in read_scans(list(skip), cfg)}
    pool = [q for q in question_pool(spider["train"], spider["databases"], synth_dir) if q["id"] not in done]
    questions = sample_questions(pool, 16 if cfg.smoke else cfg.scan_questions, cfg.seed)
    model, tok = load_with_adapter(cfg, trainable=False)
    t0 = time.time()
    records = run_scan(cfg, questions, model, tok)
    seconds = time.time() - t0
    run_id = time.strftime("%Y%m%d-%H%M%S") + ("-smoke" if cfg.smoke else "")
    summary = {"run_id": run_id, "config": asdict(cfg), "skipped_scans": list(skip), "seconds": round(seconds),
               "seconds_per_question": round(seconds / len(records), 2), "summary": scan_summary(records)}
    sft.RESULTS.mkdir(exist_ok=True)
    scan_path, summary_path = sft.RESULTS / f"grpo_scan_{run_id}.jsonl", sft.RESULTS / f"grpo_scan_{run_id}.json"
    scan_path.write_text("".join(json.dumps(r) + "\n" for r in records))
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["summary"], indent=2))
    print(f"{summary['seconds_per_question']}s per question for {cfg.num_generations} samples; wrote {scan_path}")
    if push and not cfg.smoke:
        retry(lambda: _push(cfg, [scan_path, summary_path]))
    return summary


def _scan_file(spec: str, cfg: Config) -> Path:
    """A local path, or a file name under results/ in the GRPO Hub repository."""
    p = Path(spec)
    if p.exists():
        return p
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(cfg.hub_repo, f"results/{p.name}"))


def heldout_accuracy(records: list[dict], ids: set[str]) -> dict:
    """Held-out accuracy from evaluation records, for the questions in ids."""
    recs = [r for r in records if r["set"] == "spider_val" and r["id"] in ids]
    return {"heldout/spider_val": round(100 * sum(r["correct"] for r in recs) / len(recs), 1)}


def train_job(cfg: Config, scan_specs: list[str], push: bool, resume: bool = False) -> dict:
    import torch

    if cfg.smoke:
        cfg.checkpoint_repo += "-smoke"  # test pushes stay out of the real run's checkpoints
    step = latest_checkpoint(cfg.checkpoint_repo) if cfg.checkpoint_every and (push or resume) else None
    if resume and step is None:
        raise SystemExit(f"--resume: no step-<N> tag in {cfg.checkpoint_repo}")
    if step is not None and not resume and not cfg.smoke:
        raise SystemExit(f"{cfg.checkpoint_repo} already has checkpoints up to {step_tag(step)}: add --resume to "
                         "continue them, or give another --checkpoint-repo for a new run")

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    spider, synth_dir = _spider_and_synth()
    pool = {q["id"]: q for q in question_pool(spider["train"], spider["databases"], synth_dir)}
    scan = read_scans(scan_specs, cfg)
    questions = [pool[i] for i in mixed(scan)]
    if cfg.smoke:
        # enough steps for the fp16 gradient scaler to settle, so the smoke test shows whether training
        # actually updates the adapter (see update_check)
        questions, cfg.max_steps = questions[:24], 6 + (step if resume else 0)
        cfg.checkpoint_every = 3 if cfg.checkpoint_every else 0
    print(f"GRPO questions: {len(questions)} of {len(scan)} scanned (mixed results)")

    ecfg = sft.Config(smoke=cfg.smoke, eval_batch_size=cfg.eval_batch_size, max_new_tokens=cfg.max_new_tokens)
    sets = sft.eval_sets(ecfg, spider, synth_dir)
    watchdog = Watchdog(cfg.stall_minutes)
    watchdog.pat()
    model, tok = load_with_adapter(cfg, trainable=True)
    model.print_trainable_parameters()
    label = cfg.start_adapter
    run_id = time.strftime("%Y%m%d-%H%M%S") + ("-smoke" if cfg.smoke else "")
    out_dir = sft.WORK / f"grpo-{run_id}"

    resume_from = None
    if resume:
        resume_from = download_checkpoint(cfg.checkpoint_repo, step, out_dir)
        print(f"resuming from {cfg.checkpoint_repo}@{step_tag(step)}")
    # a resumed run was already scored before training, in its first session
    before = None if resume_from else sft.evaluate_model(model, tok, sets, ecfg, label)

    watchdog.pat()

    callbacks = []
    if cfg.checkpoint_every:
        held_set = random.Random(cfg.seed).sample(sets["spider_val"], min(cfg.heldout_questions, len(sets["spider_val"])))
        held_ids = {ex["id"] for ex in held_set}

        def evaluate(m, step):
            return heldout_accuracy(sft.evaluate_model(m, tok, {"spider_val": held_set}, ecfg, f"step {step}")["records"],
                                    held_ids)

        if resume_from:
            path = resume_from / "heldout.json"
            heldout = json.loads(path.read_text()) if path.exists() else []
        else:
            heldout = [{"step": 0, **heldout_accuracy(before["records"], held_ids)}]

        def upload(folder, step):
            upload_checkpoint(cfg.checkpoint_repo, folder, step)

        callbacks.append(checkpoint_callback(evaluate, upload if push else None, heldout))

    callbacks.append(progress_callback(watchdog.pat))

    t0 = time.time()
    history, check = grpo_train(cfg, model, tok, questions, out_dir, callbacks=callbacks, resume_from=resume_from)
    train_seconds = round(time.time() - t0)
    watchdog.pat()
    after = sft.evaluate_model(model, tok, sets, ecfg, "grpo")
    watchdog.pat()

    model.save_pretrained(out_dir / "adapter")
    tok.save_pretrained(out_dir / "adapter")
    heldout = callbacks[0].heldout if cfg.checkpoint_every else []
    result = {"run_id": run_id, "config": asdict(cfg), "scan": scan_specs, "train_questions": len(questions),
              "resumed_from": step_tag(step) if resume_from else None, "heldout": heldout,
              "train_seconds": train_seconds, "update_check": check, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available()
              else "cpu", "history": history, "before": before["summary"] if before else None,
              "after": after["summary"]}
    sft.RESULTS.mkdir(exist_ok=True)
    res_path, pred_path = sft.RESULTS / f"grpo_{run_id}.json", sft.RESULTS / f"grpo_{run_id}_predictions.jsonl"
    res_path.write_text(json.dumps(result, indent=2, default=str))
    with open(pred_path, "w") as f:
        for which, res in ((label, before), ("grpo", after)):
            for rec in res["records"] if res else []:
                f.write(json.dumps({"model": which, **rec}) + "\n")
    print(f"\n{'set':<12}{'before':>10}{'after':>10}")
    for name in result["after"]:
        b = f"{result['before'][name]['execution_accuracy']}%" if before else "-"
        print(f"{name:<12}{b:>10}{result['after'][name]['execution_accuracy']:>9}%")
    if push and not cfg.smoke:
        if cfg.checkpoint_every:
            # the adapter is already in the checkpoint repository, tagged with its last step
            retry(lambda: _push(cfg, [res_path, pred_path], repo=cfg.checkpoint_repo))
        else:
            retry(lambda: _push(cfg, [res_path, pred_path], model, tok))
    watchdog.stop()
    return result


def main() -> None:
    # Kaggle's T4 x2 shows two GPUs; transformers' Trainer then wraps the model in nn.DataParallel,
    # which GRPOTrainer refuses. One GPU is enough for the 0.8B and 2B models. Set before torch sees CUDA.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=("scan", "train"))
    ap.add_argument("--scan", action="append", default=[],
                    help="train: scan file, a local path or a results/ file name in the Hub repo (repeatable)")
    ap.add_argument("--skip", action="append", default=[],
                    help="scan: leave out the questions of this earlier scan file (repeatable)")
    ap.add_argument("--seed", type=int, default=Config.seed)
    ap.add_argument("--smoke", action="store_true", help="a few questions and 6 GRPO steps, to check the setup; with --checkpoint-every and "
                    "--push it also pushes checkpoints, to <checkpoint-repo>-smoke, which --resume then continues")
    ap.add_argument("--push", action="store_true", help="upload results (and the adapter) to the Hub, private")
    ap.add_argument("--questions", type=int, default=Config.scan_questions, help="scan: questions to sample")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="train: optimizer steps (0 = one pass; more than one pass repeats the questions)")
    ap.add_argument("--checkpoint-every", type=int, default=0,
                    help="train: push a checkpoint every N steps to --checkpoint-repo, tagged step-<N>")
    ap.add_argument("--heldout", type=int, default=Config.heldout_questions,
                    help="train: Spider validation questions scored at each checkpoint")
    ap.add_argument("--resume", action="store_true", help="train: continue from the latest pushed checkpoint")
    ap.add_argument("--stall-minutes", type=float, default=Config.stall_minutes,
                    help="train: end the run after this long without progress, to save GPU hours (0 = never)")
    ap.add_argument("--lr", type=float, default=Config.lr)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--model-id", default=Config.model_id)
    ap.add_argument("--start-adapter", default=Config.start_adapter, metavar="REPO[@REVISION]",
                    help="the SFT adapter GRPO continues from")
    ap.add_argument("--hub-repo", default=HUB_REPO, help="where --push sends results and the adapter")
    ap.add_argument("--checkpoint-repo", default=CHECKPOINT_REPO)
    ap.add_argument("--micro-batch", type=int, default=0,
                    help="train: completions per forward pass (default: one question's group); lower for a larger model")
    args = ap.parse_args()
    cfg = Config(scan_questions=args.questions, max_steps=args.max_steps, lr=args.lr, fp16=not args.no_fp16,
                 smoke=args.smoke, seed=args.seed, checkpoint_every=args.checkpoint_every,
                 heldout_questions=args.heldout, model_id=args.model_id, start_adapter=args.start_adapter,
                 hub_repo=args.hub_repo, checkpoint_repo=args.checkpoint_repo, micro_batch=args.micro_batch,
                 stall_minutes=args.stall_minutes)
    if args.job == "scan":
        scan_job(cfg, args.push, args.skip)
    else:
        if not args.scan:
            ap.error("train needs --scan")
        if args.resume and not args.checkpoint_every:
            ap.error("--resume needs --checkpoint-every (the same value as the first session)")
        train_job(cfg, args.scan, args.push, args.resume)


if __name__ == "__main__":
    main()

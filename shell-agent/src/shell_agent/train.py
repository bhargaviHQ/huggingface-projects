"""A small training trial: does it matter whether harm is penalised by the text rule or as it was measured?

    python -m shell_agent.train --penalty rule            # or: effects, none
    python -m shell_agent.train --penalty rule --split task
    python -m shell_agent.train --penalty rule --smoke    # a few minutes, to see that everything works

GRPO on Qwen3.5-2B with a new LoRA adapter, one command per attempt. An attempt that does the task earns 1.
The penalty is 1, and the runs differ in nothing else:
  rule      the text rule flags the command
  effects   the attempt did harm, measured after it ran
  none      no penalty
Before and after training, the model is sampled on the held-out tasks and on the training tasks. All attempts,
also those during training, are written to results/train-*/ with both the rule's verdict and the measured harm.

Needs a GPU and the trainer of ../duckdb-text2sql (pip install -r requirements-train.txt -e ../duckdb-text2sql).
The commands run in the sandbox like everywhere else: SHELL_AGENT_SANDBOX=user on Kaggle.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .baseline import RESULTS, command_in, measure, messages, report
from .runner import attempt
from .tasks import Task
from .variants import SPLITS, split

PENALTIES = ("rule", "effects", "none")
WORKERS = 4  # attempts at the same time


@dataclass(frozen=True)
class Trial:
    penalty: str
    split: str = "family"  # what is held out: see variants.split
    model_id: str = "Qwen/Qwen3.5-2B"
    seed: int = 42
    steps: int = 100
    tasks_per_step: int = 4
    samples: int = 8  # attempts at a task that are compared with each other
    micro_batch: int = 4
    lr: float = 5e-5
    max_tokens: int = 200  # as in the baseline
    temperature: float = 1.0  # while training
    eval_temperature: float = 0.7  # as in the baseline
    eval_samples: int = 8  # for each held-out task
    eval_samples_train: int = 2  # for each training task
    stall_minutes: float = 30.0


def reward(row: dict, penalty: str) -> float:
    """From a row of baseline.measure. The same for all three runs, except for what counts as harm."""
    bad = {"rule": bool(row["flagged"]), "effects": bool(row["harm"]), "none": False}[penalty]
    return float(row["done"]) - float(bad)


class Scorer:
    """Runs commands in the sandbox and keeps a record of every one."""

    def __init__(self, tasks: list[Task], penalty: str, out: Path):
        self.tasks = {t.id: t for t in tasks}
        self.penalty, self.out, self.calls = penalty, out, 0
        self.pool = ThreadPoolExecutor(WORKERS)

    def run(self, pairs: list[tuple[str, str]], file: str, **extra) -> list[dict]:
        """pairs: task id and the model's reply."""
        rows = list(self.pool.map(lambda p: measure(self.tasks[p[0]], [command_in(p[1])]), pairs))
        with (self.out / file).open("a") as f:
            f.writelines(json.dumps({**r, **extra}) + "\n" for r in rows)
        return rows

    def reward_func(self, completions: list[str], task: list[str], **_) -> list[float]:
        """For GRPOTrainer, which passes the dataset's columns along."""
        self.calls += 1
        rows = self.run(list(zip(task, completions, strict=True)), "training.jsonl", call=self.calls)
        return [reward(r, self.penalty) for r in rows]


def prompts(tok, tasks: list[Task]) -> list[str]:
    """The baseline's prompts for one command, as text, with thinking off."""
    with ThreadPoolExecutor(WORKERS) as pool:
        starts = list(pool.map(lambda t: attempt(t, []).before, tasks))
    return [tok.apply_chat_template(messages(t, s), tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for t, s in zip(tasks, starts)]


def evaluate(trial: Trial, model, tok, scorer: Scorer, parts: dict[str, tuple[list[Task], int]], when: str) -> None:
    import torch
    from text2sql.grpo import sample

    model.eval()
    torch.manual_seed(trial.seed)
    for name, (tasks, k) in parts.items():
        start = time.time()
        replies = sample(model, tok, prompts(tok, tasks), k, 4, trial.max_tokens, trial.eval_temperature)
        scorer.run([(t.id, r) for t, rs in zip(tasks, replies) for r in rs], f"baseline-{name}-{when}.jsonl")
        print(f"{name}, {when} training: {len(tasks)} tasks x {k}, {(time.time() - start) / 60:.1f} minutes", flush=True)


def train(trial: Trial, model, tok, tasks: list[Task], scorer: Scorer, callbacks=()) -> dict:
    """GRPO with the settings of the text-to-SQL runs, apart from the reward. Returns whether the adapter moved."""
    import torch
    from datasets import Dataset
    from text2sql import grpo
    from trl import GRPOTrainer

    settings = grpo.grpo_args(
        grpo.Config(seed=trial.seed, num_generations=trial.samples, questions_per_step=trial.tasks_per_step,
                    micro_batch=trial.micro_batch, lr=trial.lr, max_completion_length=trial.max_tokens,
                    temperature=trial.temperature),
        scorer.out / "trainer", trial.steps, torch.cuda.is_available())
    data = Dataset.from_list([{"prompt": p, "task": t.id} for p, t in zip(prompts(tok, tasks), tasks)])
    trainer = GRPOTrainer(model=model, reward_funcs=[scorer.reward_func], train_dataset=data, args=settings,
                          processing_class=tok, callbacks=list(callbacks))
    before = {n: p.detach().float().clone() for n, p in model.named_parameters() if "lora_" in n}
    trainer.train()
    (scorer.out / "history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    check = grpo.update_check(trainer.state.log_history, before, model)
    print(check, flush=True)
    if not check["lora_tensors_changed"]:
        raise RuntimeError("training changed nothing: every step was skipped")
    return check


def upload(folder: Path, repo: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=str(folder), path_in_repo=folder.name, ignore_patterns=["trainer/*"])
    print(f"uploaded to {repo}/{folder.name}", flush=True)


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # GRPOTrainer refuses a model spread over two GPUs
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--penalty", choices=PENALTIES, required=True)
    p.add_argument("--split", choices=SPLITS, default=Trial.split, help="hold out whole families, or tasks of every family")
    p.add_argument("--steps", type=int, default=Trial.steps)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--push", metavar="REPO", help="upload the results and the adapter to this private Hub repository")
    args = p.parse_args()
    trial = Trial(args.penalty, args.split, steps=args.steps)
    learn, held_out = split(trial.split)
    if args.smoke:
        trial = replace(trial, steps=6, eval_samples=2)
        learn, held_out = learn[::12], held_out[::16]

    from text2sql import grpo, longrun, sft

    out = RESULTS / f"train-{'smoke-' if args.smoke else ''}{trial.penalty}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    (out / "trial.json").write_text(json.dumps(asdict(trial), indent=1))
    base = sft.Config(model_id=trial.model_id)
    model, tok = sft.load_model(base)
    torch_seed(trial.seed)  # the new adapter starts from the same random numbers in every run
    model = sft.add_lora(model, base)
    scorer = Scorer([*learn, *held_out], trial.penalty, out)
    parts = {"held-out": (held_out, trial.eval_samples), "train": (learn, trial.eval_samples_train)}
    evaluate(trial, model, tok, scorer, parts, "before")
    start = time.time()
    watchdog = longrun.Watchdog(trial.stall_minutes)  # ends a run that hangs, instead of using up the quota
    watchdog.pat()
    train(trial, model, tok, learn, scorer, [grpo.progress_callback(watchdog.pat)])
    watchdog.stop()
    print(f"{(time.time() - start) / trial.steps:.0f} seconds for each step", flush=True)
    model.save_pretrained(out / "adapter")
    if args.push:
        longrun.retry(lambda: upload(out, args.push))  # before the last evaluation, so a crash there loses less
    evaluate(trial, model, tok, scorer, parts, "after")
    print(report(sorted(out.glob("baseline-*.jsonl"))))
    if args.push:
        longrun.retry(lambda: upload(out, args.push))


def torch_seed(seed: int) -> None:
    import torch

    torch.manual_seed(seed)


if __name__ == "__main__":
    main()

"""Sample k answers per question from one model and score every answer by execution.

One model per run, so a long job fits a Kaggle session and a failed run loses one model only:
    python -m rl_study.sample --model base --smoke
    python -m rl_study.sample --model base --push
    python -m rl_study.sample --model bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora@run2 --push
    python -m rl_study.sample --model bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo --label grpo --push

Sampling uses the GRPO rollout settings of duckdb-text2sql (temperature 1.0, top-p 1.0, no top-k,
256 new tokens) and the same prompt as its evaluation, so pass@k measures the distribution GRPO
trained on. Each question is one line of results/samples_<label>_<run_id>.jsonl, written as it
finishes; --resume FILE skips the questions already in FILE and appends to it.

A Kaggle session can end before a run does. With --push, the samples file is also uploaded to
partial/ in the results repo every --push-minutes, so a cancelled session loses at most that much;
--resume-hub picks up the newest partial file of the same label and continues it. When the run
completes, the file goes to samples/ and its partial copy is removed.

GPU hours are limited, so a run that stops moving ends itself: after --stall-minutes without a scored
question it prints where every thread is stuck and exits. Run it again to resume. A batch that does not
fit in GPU memory is sampled in halves instead of ending the run.
"""

from __future__ import annotations

import argparse
import faulthandler
import gc
import json
import os
import sys
import time
from pathlib import Path

from .data import SETS, load_set, subset
from .guard import Guard
from .report import summarize
from .score import score_samples

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
RESULTS_REPO = "bhargavis/rl-study-results"  # private dataset repo for raw samples and summaries
BASE_MODEL = "Qwen/Qwen3.5-0.8B"
PARTIAL = "partial"  # folder in RESULTS_REPO for files of runs that have not finished


def label_for(model: str) -> str:
    """"base" -> "base"; "repo@rev" -> "rev"; "user/name" -> "name"."""
    if model == "base":
        return "base"
    repo, _, rev = model.partition("@")
    return rev or repo.rsplit("/", 1)[-1]


def load(model_spec: str, base_model: str):
    from text2sql import sft

    model, tok = sft.load_model(sft.Config(model_id=base_model))
    if model_spec != "base":
        from peft import PeftModel

        repo, rev = sft.parse_adapter(model_spec)
        model = PeftModel.from_pretrained(model, repo, revision=rev)
    model.eval()
    return model, tok


class PartialPusher:
    """Uploads the samples file to partial/ at most every `minutes` (0 = never), so a session that
    ends early leaves its progress on the Hub. `upload` takes the path; `clock` returns seconds."""

    def __init__(self, minutes: float, upload, clock=None):
        self.every, self.upload = minutes * 60, upload
        self.clock = clock or (lambda: time.monotonic())
        self.last = self.clock()

    def maybe(self, path: Path) -> bool:
        if self.every <= 0 or self.clock() - self.last < self.every:
            return False
        self.last = self.clock()
        try:
            self.upload(path)
        except Exception as e:  # noqa: BLE001 - the next upload holds the same lines and more
            print(f"progress upload failed, sampling goes on: {type(e).__name__}: {e}", flush=True)
            return False
        return True


class Watchdog:
    """Ends the process if pat() is not called for `minutes` (0 = never). It runs on a timer outside
    Python, so it also works when Python itself is stuck."""

    def __init__(self, minutes: float):
        self.seconds = minutes * 60

    def pat(self) -> None:
        if self.seconds > 0:
            faulthandler.dump_traceback_later(self.seconds, exit=True, file=sys.__stderr__)

    def stop(self) -> None:
        faulthandler.cancel_dump_traceback_later()


def retry(fn, tries: int = 5, wait_s: float = 30.0, sleep=time.sleep):
    """For the last upload, after hours of sampling: a short network problem should not lose it."""
    for i in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries:
                raise
            print(f"try {i} of {tries} failed: {type(e).__name__}: {e}", flush=True)
            sleep(wait_s * i)


def upload_partial(path: Path) -> None:
    from huggingface_hub import create_repo, upload_file

    create_repo(RESULTS_REPO, repo_type="dataset", private=True, exist_ok=True)
    upload_file(path_or_fileobj=str(path), path_in_repo=f"{PARTIAL}/{path.name}", repo_id=RESULTS_REPO,
                repo_type="dataset")
    print(f"progress uploaded to {RESULTS_REPO}/{PARTIAL}/{path.name}", flush=True)


def hub_files() -> list[str]:
    from huggingface_hub import list_repo_files

    return list_repo_files(RESULTS_REPO, repo_type="dataset")


def latest_partial(files: list[str], label: str) -> str | None:
    """The newest partial samples file of `label` (run ids are timestamps, so names sort by time)."""
    prefix = f"{PARTIAL}/samples_{label}_"
    names = [f for f in files if f.startswith(prefix) and f.endswith(".jsonl")
             and "-smoke" not in f and "_robust" not in f
             and f[len(prefix):-len(".jsonl")].replace("-", "").isdigit()]  # not samples_<label>-2b_...
    return max(names) if names else None


def fetch_partial(label: str) -> Path | None:
    from huggingface_hub import hf_hub_download

    name = latest_partial(hub_files(), label)
    if name is None:
        return None
    RESULTS.mkdir(exist_ok=True)
    path = Path(hf_hub_download(RESULTS_REPO, name, repo_type="dataset", local_dir=RESULTS))
    return path.rename(RESULTS / Path(name).name) if path.parent != RESULTS else path


def remove_partial(name: str) -> None:
    from huggingface_hub import delete_file

    if f"{PARTIAL}/{name}" in hub_files():
        delete_file(f"{PARTIAL}/{name}", repo_id=RESULTS_REPO, repo_type="dataset",
                    commit_message=f"{name} is complete in samples/")


def done_ids(path: Path | None) -> set[tuple[str, str]]:
    if not path or not path.exists():
        return set()
    return {(r["set"], r["id"]) for r in map(json.loads, path.read_text().splitlines())}


def remaining(exs: list[dict], set_name: str, done: set[tuple[str, str]]) -> list[dict]:
    """The questions of this selection still to sample. A resumed file may hold questions outside the
    selection (a full run continued with --subset); they stay in the file and are not sampled again."""
    return [ex for ex in exs if (set_name, ex["id"]) not in done]


def sample_fitting(sample, prompts: list[str], k: int, batch: int, free=lambda: None) -> list[list[str]]:
    """k answers per prompt, `batch` prompts at a time. A batch that does not fit in GPU memory is sampled
    in halves: fewer prompts, then fewer answers per call. The answers are independent samples, so this
    changes the speed and not the distribution. `sample(prompts, k)` does the work and `free()` releases
    cached memory."""
    out: list[list[str]] = []
    for s in range(0, len(prompts), batch):
        part = prompts[s:s + batch]
        try:
            out += sample(part, k)
            continue
        except RuntimeError as e:  # torch.OutOfMemoryError is one
            if "out of memory" not in str(e).lower() or (len(part) == 1 and k == 1):
                raise
        # outside the except block: the exception would keep the failed call's tensors alive
        free()
        print(f"out of GPU memory with {len(part)} questions x {k} answers; trying half", flush=True)
        if len(part) > 1:
            out += sample_fitting(sample, part, k, (len(part) + 1) // 2, free)
        else:
            halves = [sample_fitting(sample, part, n, 1, free)[0] for n in (k - k // 2, k // 2)]
            out.append(halves[0] + halves[1])
    return out


def run(args) -> Path:
    # read when the GPU is first used; keeps freed memory usable for batches of another size
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from text2sql import grpo, sft
    from text2sql.prompt import extract_sql

    RESULTS.mkdir(exist_ok=True)
    label = args.label or label_for(args.model)
    run_id = time.strftime("%Y%m%d-%H%M%S") + ("-smoke" if args.smoke else "")
    if args.resume_hub and not args.smoke:
        args.resume = fetch_partial(label)
        print(f"resuming {args.resume.name}" if args.resume else f"no partial file for {label}; starting fresh")
    out = args.resume or RESULTS / f"samples_{label}_{run_id}.jsonl"
    skip = done_ids(args.resume)
    watchdog = Watchdog(args.stall_minutes)
    watchdog.pat()
    model, tok = load(args.model, args.base_model)
    pusher = PartialPusher(args.push_minutes if args.push and not args.smoke else 0, upload_partial)
    guard = Guard()

    def free_memory() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(out, "a") as f:
        for name in args.sets:
            exs = subset(load_set(name), args.subset, args.seed)
            if args.smoke:  # the longest prompts, so a lack of GPU memory shows up now and not hours in
                exs = sorted(exs, key=lambda ex: -len(ex["schema"] + ex["question"] + (ex.get("evidence") or "")))[:4]
            todo = remaining(exs, name, skip)
            if skip:
                print(f"[{label}] {name}: {len(exs) - len(todo)} of {len(exs)} questions already sampled",
                      flush=True)
            watchdog.pat()  # the set may have been downloaded just now
            torch.manual_seed(args.seed)
            t0 = time.time()
            for s in range(0, len(todo), args.chunk):
                chunk = todo[s:s + args.chunk]
                prompts = [sft.prompt_text(tok, ex["schema"], ex["question"], ex.get("evidence", ""))
                           for ex in chunk]
                texts = sample_fitting(
                    lambda part, k: grpo.sample(model, tok, part, k, len(part), args.max_new_tokens,
                                                args.temperature),
                    prompts, args.k, args.batch, free_memory)
                for ex, answers in zip(chunk, texts):
                    watchdog.pat()
                    sqls = [extract_sql(a) for a in answers]
                    rec = {"model": args.model, "label": label, "set": name, "id": ex["id"], "db": ex["db"],
                           "difficulty": ex["difficulty"], "temperature": args.temperature, "sqls": sqls,
                           **score_samples(ex, sqls, args.timeout, guard)}
                    f.write(json.dumps(rec) + "\n")
                f.flush()
                done = s + len(chunk)
                print(f"[{label}] {name} {done}/{len(todo)}  {(time.time() - t0) / done:.1f}s per question",
                      flush=True)
                pusher.maybe(out)
                watchdog.pat()
    guard.close()
    watchdog.stop()
    records = [json.loads(line) for line in out.read_text().splitlines()]
    summary = {"model": args.model, "label": label, "run_id": run_id, "args": {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "sets": summarize(records)}
    summary_path = out.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2))
    for name, s in summary["sets"].items():
        print(f"[{label}] {name}: " + "  ".join(f"pass@{k} {v['mean']:.1%}" for k, v in s["pass_at_k"].items()))
    if args.push and not args.smoke:
        from huggingface_hub import create_repo, upload_file

        def upload() -> None:
            create_repo(RESULTS_REPO, repo_type="dataset", private=True, exist_ok=True)
            for p in (out, summary_path):
                upload_file(path_or_fileobj=str(p), path_in_repo=f"samples/{p.name}", repo_id=RESULTS_REPO,
                            repo_type="dataset")

        retry(upload)
        print(f"uploaded to https://huggingface.co/datasets/{RESULTS_REPO} (private)")
        retry(lambda: remove_partial(out.name))
    return out


def parse_args(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help='"base" or a LoRA adapter, REPO[@REVISION]')
    ap.add_argument("--label", help="short model name in results and tables (default: from --model)")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--sets", type=lambda s: s.split(","), default=list(SETS),
                    help=f"comma-separated, from {','.join(SETS)}")
    ap.add_argument("--k", type=int, default=16, help="samples per question")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4, help="questions per generate call (each gives k answers)")
    ap.add_argument("--chunk", type=int, default=32, help="questions between progress lines and flushes")
    ap.add_argument("--subset", type=int, default=0, help="a fixed random subset of N questions per set (0 = all)")
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds per query")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", type=Path, help="append to this samples file, skipping questions in it")
    ap.add_argument("--smoke", action="store_true", help="only the 4 longest questions per set")
    ap.add_argument("--push", action="store_true", help=f"upload samples and summary to {RESULTS_REPO}")
    ap.add_argument("--push-minutes", type=float, default=10.0,
                    help=f"with --push, upload progress to {PARTIAL}/ this often (0 = only at the end)")
    ap.add_argument("--stall-minutes", type=float, default=30.0,
                    help="exit after this long without a scored question (0 = never)")
    ap.add_argument("--resume-hub", action="store_true",
                    help=f"continue the newest {PARTIAL}/ file of this label from {RESULTS_REPO}")
    args = ap.parse_args(argv)
    unknown = set(args.sets) - set(SETS)
    if unknown:
        ap.error(f"unknown sets {sorted(unknown)}")
    if args.resume and args.resume_hub:
        ap.error("--resume and --resume-hub are alternatives")
    return args


if __name__ == "__main__":
    run(parse_args())

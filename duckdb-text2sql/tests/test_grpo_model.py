"""Model tests for the GRPO code, on the tiny Qwen3.5 from conftest.py.

    uv run --with torch==2.11.0 --with transformers==5.23.0 --with peft==0.21.3 --with trl==1.19.0 \\
        --with accelerate pytest tests/test_grpo_model.py
"""

import json

import duckdb
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("trl")

from peft import LoraConfig, get_peft_model  # noqa: E402

from text2sql import grpo, sft  # noqa: E402
from text2sql.grpo import Config  # noqa: E402

CFG = Config(num_generations=4, questions_per_step=2, max_completion_length=12, max_steps=2, lr=5e-2,
             fp16=False, smoke=True)


@pytest.fixture
def questions(tmp_path):
    path = tmp_path / "q.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE singer AS SELECT * FROM (VALUES (1, 'Ada'), (2, 'Bo')) t(singer_id, name)")
    return [{"id": f"q{i}", "source": "spider", "db": "q", "db_path": str(path),
             "schema": "CREATE TABLE singer(singer_id INTEGER, name VARCHAR);",
             "question": f"How many singers are there? ({i})", "gold_sql": "SELECT count(*) FROM singer",
             "ordered": False} for i in range(4)]


def _lora(model):
    lcfg = LoraConfig(r=4, lora_alpha=8, target_modules=sft.LORA_TARGETS, task_type="CAUSAL_LM")
    return get_peft_model(model, lcfg)


def test_sample_returns_k_answers_per_prompt(tok, tiny):
    prompts = [sft.prompt_text(tok, "CREATE TABLE t(a INT);", q) for q in ("How many rows?", "List a.", "Max a?")]
    out = grpo.sample(tiny, tok, prompts, k=3, batch_size=2, max_new_tokens=5, temperature=1.0)
    assert len(out) == 3 and all(len(o) == 3 and all(isinstance(t, str) for t in o) for o in out)


def test_grpo_moves_only_the_lora_weights(tok, tiny, questions, tmp_path):
    model = _lora(tiny)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    def shorter_is_better(completions, **_):
        # any reward that differs within a group gives GRPO a signal; execution reward on a random
        # model is 0 for every sample, so this test uses completion length instead
        return [-float(len(c)) for c in completions]

    history, check = grpo.grpo_train(CFG, model, tok, questions, tmp_path / "out",
                                     reward_funcs=[shorter_is_better])
    assert any("loss" in h for h in history)
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert changed and all("lora_" in n for n in changed)
    assert check["steps"] == CFG.max_steps and check["finite_grad_steps"] == CFG.max_steps
    assert check["lora_tensors_changed"] == len(changed) > 0


def test_grpo_passes_the_dataset_columns_to_the_reward(tok, tiny, questions, tmp_path):
    seen = []

    def spy(completions, db_path, gold_sql, ordered, **kwargs):
        seen.append((len(completions), set(db_path), set(gold_sql), set(ordered)))
        return grpo.execution_reward(completions, db_path=db_path, gold_sql=gold_sql, ordered=ordered)

    grpo.grpo_train(CFG, _lora(tiny), tok, questions, tmp_path / "out", reward_funcs=[spy])
    assert seen
    n, dbs, golds, ordered = seen[0]
    assert n == CFG.num_generations * CFG.questions_per_step
    assert dbs == {questions[0]["db_path"]} and golds == {"SELECT count(*) FROM singer"} and ordered == {False}


def test_micro_batch_keeps_the_completions_per_step(tok, tiny, questions, tmp_path):
    from dataclasses import replace

    cfg = replace(CFG, micro_batch=2)
    args = grpo.grpo_args(cfg, tmp_path / "out", steps=2, on_gpu=False)
    assert args.per_device_train_batch_size == 2
    assert args.per_device_train_batch_size * args.gradient_accumulation_steps == 8
    with pytest.raises(ValueError):
        grpo.grpo_args(replace(CFG, micro_batch=3), tmp_path / "out", steps=2, on_gpu=False)

    seen = []

    def spy(completions, **_):
        seen.append(len(completions))
        return [-float(len(c)) for c in completions]

    _, check = grpo.grpo_train(cfg, _lora(tiny), tok, questions, tmp_path / "out", reward_funcs=[spy])
    assert check["steps"] == cfg.max_steps
    assert sum(seen) == cfg.max_steps * cfg.questions_per_step * cfg.num_generations


def test_update_check_counts_skipped_steps(tok, tiny):
    model = _lora(tiny)
    before = {n: p.detach().float().clone() for n, p in model.named_parameters() if "lora_" in n}
    history = [{"grad_norm": float("nan"), "loss": 0.1}, {"grad_norm": 0.5, "loss": 0.1}, {"train_loss": 0.1}]
    assert grpo.update_check(history, before, model) == {"steps": 2, "finite_grad_steps": 1,
                                                          "lora_tensors_changed": 0, "lora_tensors": len(before)}


def _shorter_is_better(completions, **_):
    return [-float(len(c)) for c in completions]


def test_checkpoints_are_scored_and_handed_to_the_uploader(tok, tiny, questions, tmp_path):
    from dataclasses import replace

    cfg = replace(CFG, max_steps=3, checkpoint_every=2)
    uploaded, modes = [], []

    def evaluate(model, step):
        modes.append(model.training)
        return {"heldout/spider_val": float(step)}

    def upload(folder, step):
        uploaded.append((step, sorted(p.name for p in folder.iterdir())))

    cb = grpo.checkpoint_callback(evaluate=evaluate, upload=upload)
    model = _lora(tiny)
    grpo.grpo_train(cfg, model, tok, questions, tmp_path / "out", reward_funcs=[_shorter_is_better], callbacks=[cb])
    # a checkpoint every 2 steps, and one at the end
    assert [s for s, _ in uploaded] == [2, 3]
    files = uploaded[-1][1]
    for name in ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt",
                 "trainer_state.json", "heldout.json"):
        assert name in files
    held = json.loads((tmp_path / "out" / "checkpoint-3" / "heldout.json").read_text())
    assert held == [{"step": 2, "heldout/spider_val": 2.0}, {"step": 3, "heldout/spider_val": 3.0}]
    assert modes == [False, False]  # scored in eval mode; training mode is restored after


def test_a_failed_push_is_sent_later_and_training_goes_on(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from text2sql import longrun

    monkeypatch.setattr(grpo, "retry", lambda fn, tries: longrun.retry(fn, tries, sleep=lambda s: None))
    down, sent = {1, 3}, []

    def upload(folder, step):
        if at["step"] in down:
            raise ConnectionError("hub is down")
        sent.append(step)

    at = {}
    cb = grpo.checkpoint_callback(upload=upload)
    args = SimpleNamespace(output_dir=str(tmp_path))
    for step in (1, 2, 3):
        at["step"] = step
        (tmp_path / f"checkpoint-{step}").mkdir()
        cb.on_save(args, SimpleNamespace(global_step=step), None)
    assert sent == [1, 2] and "checkpoint 3 not pushed" in capsys.readouterr().out
    at["step"] = 4
    cb.on_train_end(args, None, None)
    assert sent == [1, 2, 3] and cb.unsent == []


def test_resume_continues_from_the_checkpoint(tok, tiny, questions, tmp_path):
    from dataclasses import replace

    from safetensors.torch import load_file

    first = replace(CFG, max_steps=2, checkpoint_every=2)
    grpo.grpo_train(first, _lora(tiny), tok, questions, tmp_path / "a", reward_funcs=[_shorter_is_better])
    ckpt = tmp_path / "a" / "checkpoint-2"
    saved = load_file(str(ckpt / "adapter_model.safetensors"))

    from transformers import TrainerCallback

    at_start = {}

    class FirstStep(TrainerCallback):
        def on_step_begin(self, args, state, control, model=None, **_):
            if not at_start:
                at_start["step"] = state.global_step
                at_start["weights"] = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}

    fresh = _lora(tiny)  # untrained adapter: resume must load the checkpoint's weights into it
    resumed = replace(CFG, max_steps=4, checkpoint_every=2)
    history, _ = grpo.grpo_train(resumed, fresh, tok, questions, tmp_path / "b", reward_funcs=[_shorter_is_better],
                                 callbacks=[FirstStep()], resume_from=ckpt)
    assert at_start["step"] == 2
    # the log of steps 1-2 comes back from the checkpoint; steps 3-4 are new
    assert [h["step"] for h in history if "loss" in h] == [1, 2, 3, 4]
    assert (tmp_path / "b" / "checkpoint-4").exists()
    # resumed from the saved weights, not from the fresh adapter
    names = {k.replace(".default", "") for k in at_start["weights"]}
    assert len(saved) == len(names)
    for name, w in at_start["weights"].items():
        key = next(k for k in saved if name.replace(".default", "").endswith(k.split("base_model.model.", 1)[-1]))
        assert torch.equal(w.cpu().float(), saved[key].float()), name


def test_latest_checkpoint_reads_step_tags(monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    refs = SimpleNamespace(tags=[SimpleNamespace(name=n) for n in ("v1", "step-100", "step-1200", "step-x")])
    monkeypatch.setattr(huggingface_hub, "list_repo_refs", lambda repo: refs)
    assert grpo.latest_checkpoint("any/repo") == 1200
    monkeypatch.setattr(huggingface_hub, "list_repo_refs",
                        lambda repo: SimpleNamespace(tags=[SimpleNamespace(name="v1")]))
    assert grpo.latest_checkpoint("any/repo") is None


def test_every_step_and_checkpoint_counts_as_progress(tok, tiny, questions, tmp_path):
    from dataclasses import replace

    pats = []
    grpo.grpo_train(replace(CFG, checkpoint_every=2), _lora(tiny), tok, questions, tmp_path / "out",
                    reward_funcs=[_shorter_is_better], callbacks=[grpo.progress_callback(lambda: pats.append(1))])
    assert len(pats) == 3  # two steps and one checkpoint


def test_monitor_signals_reach_the_training_log(tok, tiny, questions, tmp_path):
    history, _ = grpo.grpo_train(CFG, _lora(tiny), tok, questions, tmp_path / "out")  # the execution reward
    steps = [h for h in history if "loss" in h]
    assert steps and all(k in steps[0] for k in ("monitor/correct", "monitor/exec_error", "monitor/distinct_sql",
                                                 "monitor/fallback"))
    # a random tiny model writes no valid SQL
    assert steps[0]["monitor/exec_error"] == 1.0

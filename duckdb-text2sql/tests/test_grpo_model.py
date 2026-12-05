"""Model tests for the GRPO code, on the tiny Qwen3.5 from conftest.py.

    uv run --with torch==2.11.0 --with transformers==5.23.0 --with peft==0.21.3 --with trl==1.19.0 \\
        --with accelerate pytest tests/test_grpo_model.py
"""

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


def test_update_check_counts_skipped_steps(tok, tiny):
    model = _lora(tiny)
    before = {n: p.detach().float().clone() for n, p in model.named_parameters() if "lora_" in n}
    history = [{"grad_norm": float("nan"), "loss": 0.1}, {"grad_norm": 0.5, "loss": 0.1}, {"train_loss": 0.1}]
    assert grpo.update_check(history, before, model) == {"steps": 2, "finite_grad_steps": 1,
                                                          "lora_tensors_changed": 0, "lora_tensors": len(before)}

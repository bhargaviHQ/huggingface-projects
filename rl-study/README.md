# rl-study

Does reinforcement learning teach a small text-to-SQL model to write queries it could not write before, or does it only make it more reliable at queries it could already write?

The [duckdb-text2sql](../duckdb-text2sql/) GRPO adapter raised greedy accuracy on Spider-DuckDB validation from 66.0% to 68.4%. Greedy accuracy cannot tell the two explanations apart. pass@k can: if GRPO only sharpens, the GRPO model wins at pass@1 and the model it started from catches up or wins at large k, because sampling enough answers from the starting model already finds what GRPO made likely. This is the test Yue et al. (2025, "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?") ran on math and code; here it runs on text-to-SQL with execution-verified answers.

Status: Day 2 of the plan, the sampling and statistics harness. No results yet.

## Models and sets

| Model | What it is |
|---|---|
| base | Qwen3.5-0.8B, no fine-tuning |
| run2 | LoRA SFT on Spider-DuckDB and DuckDB-specific examples ([adapter](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora), tag `run2`) |
| grpo | run2 continued with GRPO and an execution reward ([adapter](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo), v1.1) |

| Set | Questions | Notes |
|---|---|---|
| `spider_val` | 895 | [Spider-DuckDB](https://huggingface.co/datasets/bhargavis/spider-duckdb) validation v2, databases unseen in training |
| `bird_hint` | 1,389 | [BIRD-DuckDB](https://huggingface.co/datasets/bhargavis/bird-duckdb) dev v1, with BIRD's evidence hint; nothing from BIRD was used in training |

## Method

- **Sampling.** k = 16 answers per question, temperature 1.0, top-p 1.0, no top-k, 256 new tokens: the settings GRPO sampled with during training, so pass@k describes the distribution it trained on. The prompt is the one duckdb-text2sql evaluates with.
- **Scoring.** Each answer runs in the sandbox used for the GRPO reward (read-only, one SELECT, a timeout, a row cap) and is correct when it returns the gold rows. Each distinct query runs once per question.
- **pass@k.** The unbiased estimator of Chen et al. (2021), `1 - C(n-c, k) / C(n, k)` for n samples with c correct, averaged over questions, for k = 1, 2, 4, 8, 16.
- **Uncertainty.** 95% percentile bootstrap over questions (10,000 resamples). Models are compared on the same questions with a paired bootstrap of the per-question differences.
- **Diversity.** Per question, the number of distinct queries (after normalizing with sqlglot) and of distinct result sets. Sharpening should show up as fewer distinct queries.
- **Per-question changes.** Category counts with a two-sided Fisher exact test per question, so changes that 16 samples cannot distinguish from noise are not counted as changes.

## Running

Sampling needs a GPU; the notebook [`notebooks/kaggle_passk.ipynb`](notebooks/kaggle_passk.ipynb) runs one model per session on a Kaggle T4 and uploads the samples to a private dataset repository. Then, locally:

```bash
uv run python -m rl_study.report results/samples_*.jsonl --baseline base \
    --by difficulty --by db --transitions base:run2 --transitions run2:grpo
```

- `--by` splits pass@1 and pass@16 by BIRD difficulty or by database.
- `--transitions BEFORE:AFTER` sorts every question into newly solved, lost, sharpened, dulled, unchanged or never solved, and counts how many of those changes pass a Fisher exact test (with 16 samples, 0 to 3 correct is still noise; 0 to 5 is not). It also reports how many questions each model solves at least once: if GRPO only sharpens, what it solves is a subset of what run2 already solved.
- `uv run --group plot python -m rl_study.plot results/samples_*.jsonl --out results/passk.png` draws the pass@k curves, one panel per set, with 95% bands.
- Every sampled answer has a kind: correct, wrong columns, wrong row count, wrong values, or the error class (unknown column, unknown table, unknown function, GROUP BY, type mismatch, syntax, timeout, not a SELECT).

The statistics, scoring and report code is tested without a GPU: `uv run pytest -q`.

## Plan

| Day | Work | Status |
|---|---|---|
| 1 | BIRD dev converted to DuckDB as a second, harder set | Done |
| 2 | Sampling harness, pass@k, bootstrap intervals, diversity; Kaggle run k = 16 for base, run2, grpo | In progress |
| 3 | Longer GRPO run with checkpoints on the Hub; reward and reward-gaming monitors | Planned |
| 4 | pass@k across checkpoints; per question: newly solved, sharpened, lost; perturbed-database check for answers right by accident | Planned |
| 5-6 | The same on Qwen3.5-2B | Planned |
| 7 | Write-up and release | Planned |

# duckdb-text2sql

[![tests](https://github.com/bhargaviHQ/huggingface-projects/actions/workflows/duckdb-text2sql.yml/badge.svg)](https://github.com/bhargaviHQ/huggingface-projects/actions/workflows/duckdb-text2sql.yml)

Small, **execution-verified** text-to-SQL models for [DuckDB](https://duckdb.org): ask a question in English, get DuckDB SQL that actually runs and returns the right answer, locally.

## Status

Phases 0 and 1 are done: a baseline evaluation and two execution-verified training sets. Phase 2 (fine-tuning) is in progress: the first LoRA run roughly doubled execution accuracy on unseen databases (Spider validation 31% to 63%, hand-written questions 30% to 56%); see [Fine-tuning results](#fine-tuning-results). The plan, next steps and known limitations are in [ROADMAP.md](ROADMAP.md).

| Phase | What | Status |
|---|---|---|
| 0 | Eval harness + 50 hand-written questions, baseline off-the-shelf models | Done |
| 1a | Spider converted to DuckDB, every query verified by execution | Done |
| 1b | DuckDB-specific examples (`LIST`/`STRUCT` columns, `QUALIFY`, dates) | Done |
| 2 | Fine-tune a small model (LoRA / SFT) | In progress |
| 3 | RL with execution-based rewards | In progress |
| 4 | Hugging Face Space demo + CI/CD | Planned (CI done) |

## Training data: Spider-DuckDB

`src/text2sql/spider.py` converts [Spider](https://yale-lily.github.io/spider) (SQLite) into a DuckDB dataset and keeps an example only if the DuckDB query returns the same result as the original SQLite query on the same data. The dataset card in [`dataset_cards/spider-duckdb.md`](dataset_cards/spider-duckdb.md) describes every step. Published as [bhargavis/spider-duckdb](https://huggingface.co/datasets/bhargavis/spider-duckdb).

| | train | validation |
|---|---|---|
| Spider examples | 7,000 | 1,034 |
| Kept after execution check | 6,195 (88.5%) | 895 (86.6%) |

A plain sqlglot transpile kept only 4,515 train examples (64.5%). Most of the gap came from SQLite behaviour that DuckDB rejects or treats differently, fixed in the query AST before transpiling:

- double-quoted strings (`WHERE status != "Village"`), which SQLite reads as string literals
- selecting columns that are neither grouped nor aggregated
- `LIKE`, which ignores case in SQLite but not in DuckDB (sqlglot chose not to translate this: [tobymao/sqlglot#9226](https://github.com/tobymao/sqlglot/issues/9226))
- integer division, which needs column types to transpile correctly

Each fix is still checked by execution, so a wrong rewrite cannot slip in. A bug in an early version of the `GROUP BY` fix was caught this way: the rewritten queries returned different results and were rejected.

Version 2 of the dataset made two more changes after the first fine-tuning run:

- **Ties at a `LIMIT` are rejected.** In `ORDER BY count(*) DESC LIMIT 1` with two rows tied for first, SQLite and DuckDB can return different rows, and DuckDB can even change its pick between runs. In version 1 about 50 such examples flipped between kept and rejected from one build to the next. Now the pipeline checks whether the last kept row ties with the first dropped one and rejects the example if so (116 train, 23 validation), and it runs DuckDB single-threaded, so two builds are byte-identical. This also showed that the type-aware transpile had never rescued anything for a type reason: 35 of the 38 examples credited to it were ties that happened to match.
- **`T1`/`T2` aliases are replaced with table names** (`src/text2sql/aliases.py`), re-verified by execution (2,332 train and 344 validation queries). The first fine-tuned model copied Spider's aliases and then often attached a column to the wrong one.

Spider's databases are not in this repo. To rebuild:

```bash
mkdir -p data/raw && cd data/raw
curl -LO https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/main/spider_data.zip
unzip -q spider_data.zip 'spider_data/database/*' spider_data/train_spider.json spider_data/dev.json
cd ../..
uv run python -m text2sql.spider   # about 6 minutes; writes data/processed/spider_duckdb/
uv run python -m text2sql.hub spider   # assembles data/hf/spider-duckdb/ for the Hub
```

The mirrored `spider_data.zip` was checked against the official Spider questions ([xlangai/spider](https://huggingface.co/datasets/xlangai/spider)): all 7,000 train and 1,034 dev rows are identical.

## Training data: DuckDB-specific examples

Spider never uses DuckDB features, and that is where the small models in the baseline failed most (8% and 17% on the `web` database, which has `LIST` columns). `src/text2sql/synth.py` generates examples that need those features, over four new databases built by `src/text2sql/synth_dbs.py`: music streaming, recipes, IoT sensors and code repositories. None of them is an evaluation database, so the evaluation stays held out.

Each template has a target query that uses a DuckDB feature and a second query that answers the same question another way, often in plain SQL. For example, `list_contains(tags, 'live')` is checked against an `EXISTS` over `unnest(tags)`. An example is kept only if both queries run, the result is not empty or a single zero, and the two results match. "Top 1" questions with ties are dropped automatically: the target query returns one row, but its `rank()`-based check returns every tied row.

| | train | validation |
|---|---|---|
| Databases | music, recipes, iot | repos (unseen schema) |
| Candidates | 435 | 227 |
| Kept | 408 | 220 |
| Rejected: tie | 22 | 5 |
| Rejected: zero or empty result | 5 | 2 |

Version 2 added two ranking families after the first fine-tuned model failed on per-group questions: top or bottom N per group with an explicit tie-breaker (`top_n_tiebreak`, often through a join to name the group), and "which Y has the most X in each group" (`count_rank`). Their check queries count better-ranked rows with a correlated subquery instead of using a window function. Together they add 66 train and 27 validation examples.

Features covered: `list_contains`, `list_has_all`/`list_has_any`, `len`, `unnest` (in `SELECT` and as a lateral join), `list_filter` and `list_transform` with lambdas, `LIST` of `STRUCT` columns, struct field access, `QUALIFY`, `arg_max`/`arg_min`, `FILTER`, `GROUP BY ALL`, `* EXCLUDE`, `list(... ORDER BY ...)`, `lag` and running totals, `date_trunc`, `date_diff`, `dayname` and other date functions. Lambdas use the `lambda x: ...` syntax, because DuckDB 2.0 rejects the older `x -> ...` form by default.

```bash
uv run python -m text2sql.synth       # about 30 seconds; writes data/processed/duckdb_synth/
uv run python -m text2sql.hub synth    # assembles data/hf/duckdb-text2sql-synth/ for the Hub
```

Published as [bhargavis/duckdb-text2sql-synth](https://huggingface.co/datasets/bhargavis/duckdb-text2sql-synth), with the card in [`dataset_cards/duckdb-text2sql-synth.md`](dataset_cards/duckdb-text2sql-synth.md). The set is small next to Spider-DuckDB, so fine-tuning repeats it 4 times in the training mix.

## Fine-tuning

`src/text2sql/sft.py` trains a LoRA adapter for Qwen3.5-0.8B on one GPU. The notebook [`notebooks/kaggle_sft.ipynb`](notebooks/kaggle_sft.ipynb) runs it on a free Kaggle T4.

- **Data:** Spider-DuckDB v2 train (6,195; pinned to the `v2` tag on the Hub) plus the DuckDB-specific train set repeated 4 times (1,632), 7,827 examples, 1 epoch. Run 1 used v1 of both sets (7,707 examples) and 2 epochs. Examples over 2,048 tokens would be skipped; the script prints how many (none so far).
- **Model:** only the text model is loaded (752M parameters; the vision encoder is skipped). LoRA (r=16) goes on the attention, linear-attention and MLP projections.
- **Loss:** on the answer tokens only. The vocabulary has 248k entries, so the output layer runs only at answer positions instead of over the whole schema, which saves most of the activation memory.
- **Prompt:** the same system prompt and chat template as the evaluation, with thinking off.
- **Evaluation:** the base and fine-tuned models are scored under identical conditions (same precision, greedy decoding) on the 50 baseline questions, the DuckDB-specific validation set (unseen `repos` database) and all 895 Spider-DuckDB validation questions (unseen databases). Run 1 used a sample of 300. `--compare-adapter REPO@REVISION` also scores an earlier adapter on the same questions before training, so runs are compared like for like. Before batching generation, the script checks that batched and one-at-a-time outputs match, since left padding could affect the linear-attention layers.

The code is tested on CPU with a tiny randomly initialised Qwen3.5. The tests check the answer-only loss against the model's own full loss, check that the LoRA layers attach and training lowers the loss, and check that batched generation matches single generation:

```bash
uv run --with torch==2.11.0 --with transformers==5.23.0 --with peft==0.21.3 --with accelerate \
    pytest tests/test_sft_model.py
```

### Fine-tuning results

First run: 2 epochs on a Kaggle T4, about 80 minutes of training. The adapter is [bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora) (private for now). Base and fine-tuned are scored in the same setup; none of the evaluation databases were used for training.

| Evaluation set | Questions | Base | Fine-tuned |
|---|---|---|---|
| Hand-written baseline (4 databases) | 50 | 30.0% | 56.0% |
| Spider-DuckDB validation (20 databases) | 300 | 31.0% | 62.7% |
| DuckDB-specific validation (`repos`) | 193 | 3.1% | 89.1% |

What changed, from `python -m text2sql.analyze_sft` on the predictions file:

- **Most of the gain is SQL that runs.** Queries failing with an error dropped from 124 to 59 on Spider validation and from 22 to 10 on the baseline set. The `web` database, which has `LIST` columns, went from 8% to 67%; easy questions from 58% to 100%.
- **Hard questions did not improve** (2 of 13, then 1 of 13). The model copied the style of Spider's reference SQL: 138 of its 543 answers use `T1`/`T2` aliases (the base model used none), CTEs disappeared, and window functions became rarer. Questions such as "the top 3 per department" now often get a plain `ORDER BY` instead of a per-group ranking.
- **The aliases cost accuracy.** Answers with `T1`/`T2` aliases are right 35% of the time (49 of 138); most remaining errors are a column attached to the wrong alias.
- **The DuckDB-specific score is optimistic**: its questions come from the same templates as training, on a new schema.
- The training loss fell sharply at the start of epoch 2, a sign of memorization.

The next run targets these with data changes: readable aliases in the Spider SQL (re-verified by execution), more per-group ranking examples, and one epoch. Details in [ROADMAP.md](ROADMAP.md).

## How evaluation works

- `src/text2sql/schemas.py` builds four deterministic DuckDB databases (ecommerce, flights, hr, web analytics) covering joins, dates, self-joins, recursive hierarchies, and DuckDB `LIST` columns.
- `evals/baseline_v0.jsonl` holds 50 questions (easy / medium / hard) with reference SQL.
- A model's SQL is **executed** and its result compared to the reference result (**execution accuracy**). Column names and column order are ignored, numbers are compared to 2 decimals, and row order only matters when the question asks for an ordering.

### Reward for reinforcement learning

`src/text2sql/reward.py` turns the same comparison into a reward for phase 3: 1.0 when the SQL returns the reference rows, 0.1 when it runs but returns something else, 0 otherwise. Nothing else earns partial credit, so the model cannot gain reward by matching the column or row count without getting the answer right. Model-written SQL runs in a sandbox: a read-only database, no file or network access, exactly one `SELECT`, a 5 second timeout, and at most one row more than the reference result is fetched.

As a check, re-scoring every prediction from the first fine-tuning run with the reward gives the same status as its evaluation for all 1,086 predictions:

```bash
uv run --with huggingface_hub python -m text2sql.reward results/sft_<run_id>_predictions.jsonl --data-revision v1
```

## Quickstart

```bash
uv sync
uv run pytest                                   # eval set sanity checks
uv run python -m text2sql.evaluate --backend gold   # must be 100%

# any OpenAI-compatible server (llama.cpp llama-server, Ollama, LM Studio, vLLM, HF Inference Providers)
uv run python -m text2sql.evaluate --backend openai \
    --model <model-name> --base-url http://localhost:8080/v1
```

Results are written to `results/` (git-ignored). After changing comparison rules, re-score saved predictions without calling the model again:

```bash
uv run python -m text2sql.evaluate --rescore results/<run>.jsonl
```

## Baseline results

Off-the-shelf [Qwen3.5](https://huggingface.co/Qwen) instruct models, no fine-tuning. Setup: 4-bit GGUF (`Q4_K_M` from [unsloth](https://huggingface.co/unsloth)), llama.cpp `llama-server` on CPU (Apple M-series, 8 GB RAM), thinking mode off, temperature 0.

| Model | Overall | Easy (12) | Medium (25) | Hard (13) | Median latency |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | 30.0% | 66.7% | 28.0% | 0.0% | 4.2 s |
| Qwen3.5-2B | 50.0% | 75.0% | 48.0% | 30.8% | 6.1 s |
| Qwen3.5-4B | 88.0% | 100.0% | 96.0% | 61.5% | 14.3 s |

What goes wrong for the small models:

- **Hallucinated columns** are the most common failure (e.g. `orders.product_id`, which lives in `order_items`). 22 of the 0.8B model's 35 failures are binder errors like this.
- **DuckDB `LIST` columns** are handled badly: `LIKE` on a list, `avg()` over a list, indexing `pages[0]` (DuckDB lists are 1-based). The web analytics schema, which uses lists, is the weakest area for both small models (8.3% and 16.7%).
- **Hard questions** (window functions with `QUALIFY`, recursive CTEs, per-group top-N) are near zero below 4B.

The fine-tuning target is to bring the 0.8B or 2B model close to the 4B model, while keeping their speed advantage (2.3x and 3.4x lower median latency than the 4B on this machine).

### Reproduce

llama.cpp's Homebrew formula needs macOS 14+, so on older macOS build it from source (takes a few minutes):

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build --target llama-server -j 8
```

Download the models (e.g. `Qwen3.5-2B-Q4_K_M.gguf` from [unsloth/Qwen3.5-2B-GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF)) and run:

```bash
LLAMA_SERVER=~/llama.cpp/build/bin/llama-server \
  scripts/run_baseline.sh ~/models/Qwen3.5-0.8B-Q4_K_M.gguf ~/models/Qwen3.5-2B-Q4_K_M.gguf
```

The script runs on CPU by default (`LLAMA_ARGS="-ngl 0 --device none"`). On macOS 13 the Metal backend crashed while loading these models, so GPU offload is opt-in (`LLAMA_ARGS="-ngl 99"`).

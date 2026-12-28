# duckdb-text2sql

[![tests](https://github.com/bhargaviHQ/huggingface-projects/actions/workflows/duckdb-text2sql.yml/badge.svg)](https://github.com/bhargaviHQ/huggingface-projects/actions/workflows/duckdb-text2sql.yml)

Small, **execution-verified** text-to-SQL models for [DuckDB](https://duckdb.org): ask a question in English, get DuckDB SQL that actually runs and returns the right answer, locally.

**Release:** v1.1 adds the GRPO adapter ([bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo)); the GGUF and the demo still run run 2. See [CHANGELOG.md](CHANGELOG.md). **Try it:** [the demo runs in your browser](https://huggingface.co/spaces/bhargavis/duckdb-text2sql) (no server; the model downloads once, 812 MB). **Why it is built this way:** [DESIGN.md](DESIGN.md) explains the decisions, the alternatives and what did not work.

## Status

Phases 0 and 1 are done: a baseline evaluation and two execution-verified training sets. Phase 2 (fine-tuning) has two LoRA runs; the second raises execution accuracy on unseen Spider databases from 33% to 67% and on hand-written questions from 30% to 60%, and gets 6 of 13 hard questions right (the base model gets 2); see [Fine-tuning results](#fine-tuning-results). Phase 3 (reinforcement learning) has one GRPO run on top of run 2: Spider validation goes from 66.0% to 68.4% (48 questions gained, 27 lost), the other sets are flat, and wrong column names are not reduced. The adapter is published in v1.1; the GGUF and the browser demo still use run 2. See [Reinforcement learning](#reinforcement-learning). The plan, next steps and known limitations are in [ROADMAP.md](ROADMAP.md).

| Phase | What | Status |
|---|---|---|
| 0 | Eval harness + 50 hand-written questions, baseline off-the-shelf models | Done |
| 1a | Spider converted to DuckDB, every query verified by execution | Done |
| 1b | DuckDB-specific examples (`LIST`/`STRUCT` columns, `QUALIFY`, dates) | Done |
| 2 | Fine-tune a small model (LoRA / SFT) | Done (run 2) |
| 3 | RL with execution-based rewards | Paused: built and smoke-tested, full run not done |
| 4 | Hugging Face Space demo + CI/CD | Done |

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

## Evaluation data: BIRD-DuckDB

`src/text2sql/bird.py` converts the [BIRD](https://bird-bench.github.io/) dev set the same way, as a harder evaluation set: real databases with many columns, and each question has an annotator's hint (`evidence`) that maps its terms to columns or formulas. Only the dev split is used (BIRD's test set is hidden), and nothing from BIRD is used for training. Card: [`dataset_cards/bird-duckdb.md`](dataset_cards/bird-duckdb.md).

| | dev |
|---|---|
| BIRD examples (simple / moderate / challenging) | 1,534 (925 / 464 / 145) |
| Kept, verified by execution | 1,389 (861 / 406 / 122) |
| Rejected: DuckDB error | 64 |
| Rejected: tie at a LIMIT | 48 |
| Rejected: result mismatch | 31 |
| Rejected: SQLite timeout | 2 |

Most DuckDB errors come from SQLite turning text into numbers implicitly, for example `strftime('%Y', a) - strftime('%Y', b)` for an age; 30 of the 64 are in `thrombosis_prediction`, which has 163 questions. `python -m text2sql.bird --text-numbers` rewrites these conversions the way SQLite does them: text used in arithmetic, `AVG` or `SUM` becomes a number, and a number compared with a text column becomes text. Each rewritten query is still kept only if DuckDB returns SQLite's result. It recovers 40 of the 64 (1,429 questions in all; 27 of the 40 from `thrombosis_prediction`) and leaves the 1,389 questions of v1 unchanged. Two things to know about the 40: 14 compute an age from the current date, so their answer changes over time (the gold query is rerun when scoring, so it stays consistent, but a model that writes in a fixed year will drift), and 7 compare numbers as text, such as `RF < '20'`, which is what SQLite does and what BIRD's gold answer uses, even where the question means numbers. The option is off by default and the published dataset is still v1, which every result in this repository was measured on. Most mismatches are ties or NULL ordering at an `ORDER BY ... LIMIT`, where the gold answer is ambiguous. The databases are large (1.4 GB of SQLite), so types are inferred with SQL and rows copied in batches.

```bash
mkdir -p data/raw/bird && cd data/raw/bird
curl -LO https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip   # 346 MB, CC BY-SA 4.0
unzip -q dev.zip && cd dev_20240627 && unzip -q dev_databases.zip && rm dev_databases.zip && cd ../../../..
uv run python -m text2sql.bird   # about 27 minutes; writes data/processed/bird_duckdb/
uv run python -m text2sql.hub bird
```

`src/text2sql/bird_eval.py` (Kaggle: `notebooks/kaggle_bird_eval.ipynb`) scores the base model and any adapters greedily on every question twice, without and with the hint, with accuracy per difficulty.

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

Two runs so far, each tagged in the adapter repository [bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora) (private for now): `run1` (v1 data, 2 epochs, about 80 minutes on a Kaggle T4) and `run2` (v2 data, 1 epoch, about 40 minutes). All three models below answered the same questions in the same session, and none of the evaluation databases were used for training.

| Evaluation set | Questions | Base | Run 1 | Run 2 |
|---|---|---|---|---|
| Hand-written baseline (4 databases) | 50 | 30.0% | 56.0% | 60.0% |
| Spider-DuckDB validation v2 (20 databases) | 895 | 33.2% | 66.3% | 66.5% |
| DuckDB-specific validation v2 (`repos`) | 220 | 3.6% | 80.5% | 84.1% |

What changed, from `python -m text2sql.analyze_sft` on the predictions files:

- **Base to run 1: most of the gain is SQL that runs.** On Spider validation, queries failing with an error dropped from 358 to 131. On the hand-written set the `web` database, which has `LIST` columns, went from 1 of 12 to 8 of 12.
- **Run 1 copied Spider's style.** It wrote `T1`/`T2` aliases in 336 of 895 Spider answers, almost never used window functions, and got 1 of 13 hard hand-written questions right (the base model: 2). Questions such as "the top 3 per department" got a plain `ORDER BY` instead of a per-group ranking. Its loss also fell sharply at the start of epoch 2, a sign of memorization.
- **Run 2 changed the data to target that**: Spider SQL with table names instead of `T1`/`T2` (re-verified by execution), ties at a `LIMIT` removed, new per-group ranking examples, and one epoch. Hard questions went to 6 of 13; per-group ranking with tie-breaks to 18 of 18 (run 1: 6) and "the most X in each group" to 9 of 9 (run 1: 0); the aliases are gone.
- **Spider validation did not move** (595 correct against 593). The main error is a column that does not exist in the schema (90 of 131 errors, run 1: 99), often a plausible name the question suggests, such as `pet_type` for `PetType`. The aliases were not the main cause, as the run 1 analysis had suggested. An execution reward penalizes exactly this, which is the case for phase 3.
- **Some DuckDB list and struct families lost ground** with half as many passes over them: list membership returning rows 18 of 24 (run 1: 24), struct field filters 1 of 6 (run 1: 4).
- **The DuckDB-specific score is optimistic**: its questions come from the same templates as training, on a new schema.

## How evaluation works

- `src/text2sql/schemas.py` builds four deterministic DuckDB databases (ecommerce, flights, hr, web analytics) covering joins, dates, self-joins, recursive hierarchies, and DuckDB `LIST` columns.
- `evals/baseline_v0.jsonl` holds 50 questions (easy / medium / hard) with reference SQL.
- A model's SQL is **executed** and its result compared to the reference result (**execution accuracy**). Column names and column order are ignored, numbers are compared to 2 decimals, a number or a missing value never equals a text, and row order only matters when the question asks for an ordering.

### Running on CPU (GGUF)

`scripts/export_gguf.sh` merges an adapter into the base model and converts it to GGUF for llama.cpp, so the fine-tuned model can be scored in the same CPU setup as the [baseline](#baseline-results) and served without a GPU. As a control, the base model converted by the same script scores 30.0% at `Q4_K_M`, the same as the downloaded GGUF.

Run 2 on the 50 hand-written questions:

| Format | Size | Overall | Hard (13) |
|---|---|---|---|
| Full precision on GPU (Kaggle notebook) | | 60.0% | 6 |
| `Q8_0` | 812 MB | 60.0% | 6 |
| `Q6_K` | 630 MB | 58.0% | 6 |
| `Q5_K_M` | 581 MB | 56.0% | 6 |
| `Q4_K_M` | 535 MB | 46.0% | 3 |

`Q8_0` reproduces the GPU result, so llama.cpp runs the merged model faithfully. 4-bit costs the fine-tuned model 7 questions, although the base model loses none at the same level. A likely reason is that the fine-tuning changes are small next to the weights they modify, so coarse rounding erases part of them. `Q8_0` is published as [bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf) and used by the demo.

```bash
LLAMA_CPP=~/llama.cpp scripts/export_gguf.sh ~/models/run2 bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora@run2 Q8_0
LLAMA_SERVER=~/llama.cpp/build/bin/llama-server scripts/run_baseline.sh ~/models/run2/model-Q8_0.gguf
```

### Demo

[`space/`](space/) holds a Gradio app: pick one of the four evaluation databases, ask a question, and see the SQL that run 2 (`Q8_0`) writes and the result of running it. The model runs on CPU with llama.cpp's `llama-server`, set up the same way as for the results above, and the SQL runs in the reward's sandbox with a 100-row cap. When the first query fails or returns no rows, it samples up to 5 more and shows the result most of them agree on, with a note to check the SQL, as the browser version does. The logic is in `src/text2sql/demo.py` and `src/text2sql/resample.py`, tested in `tests/test_demo.py` and `tests/test_resample.py`; `space/app.py` is only the interface. Gradio Spaces now need a paid Hugging Face plan, so the hosted demo is the browser version below, live at [bhargavis/duckdb-text2sql](https://huggingface.co/spaces/bhargavis/duckdb-text2sql). To run it locally:

```bash
LLAMA_SERVER=~/llama.cpp/build/bin/llama-server MODEL_PATH=~/models/run2/model-Q8_0.gguf \
    uv run --with gradio==6.33.0 python space/app.py
```

[`web/`](web/) is the same demo running entirely in the browser, hosted as a free static Space: the model runs with [wllama](https://github.com/ngxson/wllama) (llama.cpp compiled to WebAssembly) and the SQL with [DuckDB-Wasm](https://github.com/duckdb/duckdb-wasm). `src/text2sql/web_demo.py` writes `web/data/`: the four databases as Parquet files, which the page loads into DuckDB-Wasm with the same schema the model sees, and the exact training prompt split around the question. Visitors can also load their own CSV, Parquet or JSON files: each file becomes a table in a separate DuckDB instance, and the page builds the schema and the prompt the same way (the manifest carries the prompt split around both schema and question). The generated SQL can be edited and run again. Tests check that the rebuilt tables equal the originals and that the prompt matches training. In Chrome on an M-series Mac the model loads in about 7 seconds once cached and answers in 2 to 4 seconds, with the same SQL as `llama-server`. To run it locally (multi-threading needs the cross-origin isolation headers that the Space sets):

```bash
uv run python -m text2sql.web_demo web/data
uv run python scripts/serve_web.py   # then open http://localhost:8000
```

With more than 5 uploaded tables, the page by default gives the model only the 5 that best match the question, and shows which ones it used. `web/retrieve.js` ranks the tables with BM25 over table and column names and moves up the tables the top ones refer to through key columns: the best method without a model download from [schema-retrieval](../schema-retrieval/), where these 5 tables include every table the reference SQL needs for 93% of Spider validation questions on 40-table schemas. On those 40-table schemas it also raises this model's execution accuracy from 54.0% with every table in the prompt to 61.5% (111 questions gained, 44 lost; the question's own database gives 66.5%), so it is on whenever there are more than 5 tables, not only when the schema would not fit. It is a port of that project's Python code, and a test checks that it ranks 60 of those questions exactly as the Python does (`tests/fixtures/retrieve_bm25.json`, written by `python -m schema_retrieval.js_fixture`). A checkbox turns it off.

The page's pure helpers (SQL extraction, result formatting, table names, the prompt for uploaded files and the table ranking) are in `web/lib.js` and `web/retrieve.js` and tested with Node (22 or newer), also in CI:

```bash
node --test 'web/*.test.js'
```

### Reward for reinforcement learning

`src/text2sql/reward.py` turns the same comparison into a reward for phase 3: 1.0 when the SQL returns the reference rows, 0.1 when it runs but returns something else, 0 otherwise. Nothing else earns partial credit, so the model cannot gain reward by matching the column or row count without getting the answer right. Model-written SQL runs in a sandbox: a read-only database, no file or network access, exactly one `SELECT`, a 5 second timeout, and at most one row more than the reference result is fetched.

As a check, re-scoring every prediction from the first fine-tuning run with the reward gives the same status as its evaluation for all 1,086 predictions:

```bash
uv run --with huggingface_hub python -m text2sql.reward results/sft_<run_id>_predictions.jsonl --data-revision v1
```

### Reinforcement learning

`src/text2sql/grpo.py` continues training the run 2 adapter with GRPO (TRL's `GRPOTrainer`) and this reward. For each question it samples 8 answers and moves the model towards the ones that scored above the group's average, so a question where all 8 answers score the same teaches nothing. Run 2 was trained on these same questions and probably answers most of them right every time, so a first job scans 1,000 training questions and keeps those with mixed results; the second job trains on them and scores run 2 and the new adapter on the same evaluation sets. Both run on a Kaggle T4 from [`notebooks/kaggle_grpo.ipynb`](notebooks/kaggle_grpo.ipynb). The model tests check, on a tiny Qwen3.5, that GRPO updates only the LoRA weights and that the reward receives each question's database and reference SQL:

```bash
uv run --with torch==2.11.0 --with transformers==5.23.0 --with peft==0.21.3 --with trl==1.19.0 --with accelerate \
    pytest tests/test_grpo_model.py
```

The scan ran first: 553 of 1,000 questions have mixed results (run 2 gets at least one of 8 samples right for 946 of them but all 8 for only 393). The training job then ran on those 553 questions on a Kaggle T4 (138 steps, 4 questions and 32 samples per step, learning rate 1e-5, no KL penalty, 74 minutes). 131 steps had finite fp16 gradients, all 300 LoRA tensors changed, and the mean reward per step rose from 0.68 in the first quarter of training to 0.77 in the last.

Run 2 and the GRPO adapter were scored in the same session on the same questions, with `python -m text2sql.report`:

| Evaluation set | Questions | Run 2 | GRPO | Gained | Lost |
|---|---|---|---|---|---|
| Hand-written, 4 DuckDB databases | 50 | 60.0% | 60.0% | 0 | 0 |
| DuckDB-specific validation v2 | 220 | 85.5% | 85.9% | 5 | 4 |
| Spider-DuckDB validation v2, unseen databases | 895 | 66.0% | 68.4% | 48 | 27 |

- On Spider validation the gain is unlikely to be noise: an exact McNemar test on the 75 questions that changed gives p = 0.02. For comparison, run 1 against run 2 was 63 gained and 61 lost. It is still one seed.
- It did not fix what it was aimed at. Wrong column names (DuckDB binder errors) went from 92 to 91. The gain came from fewer other execution errors (47 to 36, mostly references to unknown tables and failed type conversions) and fewer wrong results (165 to 156).
- The hand-written and DuckDB-specific sets did not move.
- Run 2 scores 66.0% here and 66.5% in its own evaluation (4 questions apart), from batched generation in a different session; the comparison above uses the same session for both.

The adapter is published as [bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo), with its results files; the GGUF and the browser demo still use run 2. More in [DESIGN.md](DESIGN.md#result-of-the-first-run).

#### Longer runs with checkpoints

For the pass@k study in [`../rl-study`](../rl-study), a longer run keeps its intermediate adapters:

```bash
python -m text2sql.grpo scan --skip grpo_scan_20261204-031723.jsonl --push     # 1,000 other questions
python -m text2sql.grpo train --scan grpo_scan_20261204-031723.jsonl --scan grpo_scan_<new>.jsonl \
    --max-steps 600 --checkpoint-every 100 --push
```

- Every 100 steps the checkpoint (adapter, optimizer and scheduler state, `trainer_state.json`) is pushed to the private repository `bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo-steps`, and its commit is tagged `step-100`, `step-200`, and so on. `repo@step-200` then loads the adapter as it was at step 200, in `rl-study` or with `--adapter`. The v1.1 adapter on the main branch of the GRPO repository is not touched.
- At each checkpoint, 300 Spider validation questions (a fixed random subset) are scored greedily and added to `heldout.json` in the checkpoint, starting with run 2 at step 0. They are for watching the run, not for picking a checkpoint.
- A Kaggle session ends after 12 hours. `--resume` (with the same other options) downloads the latest pushed checkpoint and continues from its step, with the optimizer state, the learning-rate schedule and the log so far.
- With `--max-steps` beyond one pass, the questions repeat. The learning rate is constant after warmup, so a run can also be split: `--max-steps 400` first, then `--max-steps 600 --resume`.
- A run without `--resume` refuses to start when the checkpoint repository already has checkpoints, so two runs cannot mix under the same tags.
- A failed push is tried again, right away and after the next checkpoint, and does not end the training. A sampled query that hangs is killed and scores 0. A run that makes no progress for 30 minutes (`--stall-minutes`) ends itself to save GPU hours.
- With `--smoke --push`, a few steps push checkpoints to `<checkpoint-repo>-smoke`; adding `--resume` then continues from them. This tests uploads and resuming before a long run.

#### Reward-gaming monitors

The reward pays 0.1 for any SQL that runs, so a model can raise its reward by trading attempts that fail for safe queries that run and answer nothing. Mean reward cannot tell that apart from real progress. The reward function therefore also logs, at every step and from the same scoring pass (`src/text2sql/monitor.py`): the shares of sampled answers that are correct, wrong and failing; the distinct answers per question; and the share of "fallback" answers that run but drop every WHERE, JOIN, GROUP BY and HAVING the gold query has. `python -m text2sql.monitor results/grpo_<run_id>.json` (or `--repo ... --revision step-300` for a checkpoint) averages these over five spans of training and names these patterns:

| Check | Fires when, from the first to the last fifth of training |
|---|---|
| `length_drop` | mean answer length falls below 70% |
| `diversity_collapse` | distinct answers per question fall below half |
| `fallback_rise` | fallback answers rise by more than 5% of samples |
| `errors_to_wrong` | errors fall and wrong answers rise by more than 5% each, while correct answers rise by less than 2% |
| `reward_without_heldout` | train reward rises by more than 0.05 while held-out accuracy moves by less than 0.5 points |

The thresholds only say where to look at the samples. On the v1.1 run, which has no monitor signals or held-out points, the report shows the reward rising from 0.667 to 0.776 and entropy falling from 0.120 to 0.084 with answer length flat (36 to 35 tokens), and names no pattern.

#### The 400-step run

Run on 2026-12-21/22 on a Kaggle T4 in one session: 400 steps over 1,086 training questions with mixed results (553 from the first scan, 533 from a second scan of 1,000 other questions), 4 questions and 32 samples per step, learning rate 1e-5, 3 hours 22 minutes of training. 392 steps had finite fp16 gradients and all 300 LoRA tensors changed. Checkpoints `step-100` to `step-400` are in `bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo-steps`, with `results/grpo_20261222-021054*`.

Run 2 and the step-400 adapter, scored in the same session (`python -m text2sql.report table` and `diff` on the predictions file):

| Evaluation set | Questions | Run 2 | Step 400 | Gained | Lost | McNemar p |
|---|---|---|---|---|---|---|
| Hand-written, 4 DuckDB databases | 50 | 60.0% | 60.0% | 2 | 2 | 1.0 |
| DuckDB-specific validation v2 | 220 | 85.5% | 87.7% | 11 | 6 | 0.33 |
| Spider-DuckDB validation v2, unseen databases | 895 | 66.1% | 67.4% | 41 | 30 | 0.24 |

`python -m text2sql.monitor results/grpo_20261222-021054.json`:

| Steps | Reward | Length | Entropy | Correct | Wrong result | Error | Distinct SQL | Fallback |
|---|---|---|---|---|---|---|---|---|
| 1-80 | 0.718 | 35 | 0.104 | 70.3% | 15.2% | 14.5% | 45.5% | 0.2% |
| 81-160 | 0.775 | 34 | 0.075 | 76.1% | 13.4% | 10.4% | 37.1% | 0.1% |
| 161-240 | 0.802 | 34 | 0.061 | 78.8% | 14.0% | 7.2% | 33.2% | 0.3% |
| 241-320 | 0.862 | 35 | 0.047 | 85.2% | 9.6% | 5.2% | 27.9% | 0.1% |
| 321-400 | 0.872 | 34 | 0.044 | 86.4% | 8.4% | 5.2% | 27.1% | 0.0% |

Held-out Spider validation (300 questions, greedy) at steps 0, 100, 200, 300 and 400: 67.0%, 70.0%, 69.0%, 67.3%, 66.3%. The monitor flags `reward_without_heldout`: train reward rose by 0.154 while held-out accuracy moved -0.7 points.

- The training questions were learned, new ones were not. Reward on the training questions rose from 0.72 to 0.87, and the share of distinct answers per question fell from 45% to 27%, while held-out accuracy peaked at step 100 and was back below run 2 by step 400.
- No sign of reward gaming: answer length stayed at 34 to 35 tokens and fallback answers (that run but drop the gold query's structure) stayed under 0.3%. The model became more certain, not cheaper.
- On the full Spider validation set the step-400 adapter is 1.3 points above run 2, which is within noise (p = 0.24) and below the 138-step v1.1 adapter's 68.4%. More steps did not help.
- This is what [`../rl-study`](../rl-study) found with pass@k for v1.1: GRPO sharpens what the model already writes. Sampling the four checkpoints there will show whether pass@16 also falls as training goes on.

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

### Releasing

Model and dataset cards and the Space files are kept in this repository and uploaded to the Hub. Before tagging a release, check that what is on the Hub is what is here, and update the version in `pyproject.toml`, `src/text2sql/__init__.py` and `CHANGELOG.md` together (a test checks they agree):

```bash
uv run pytest -q
node --test 'web/*.test.js'
uv run python -m text2sql.release   # read-only; lists any Hub file that differs
```

## Baseline results

Off-the-shelf [Qwen3.5](https://huggingface.co/Qwen) instruct models, no fine-tuning. Setup: 4-bit GGUF (`Q4_K_M` from [unsloth](https://huggingface.co/unsloth)), llama.cpp `llama-server` on CPU (Apple M-series, 8 GB RAM), thinking mode off, temperature 0.

| Model | Overall | Easy (12) | Medium (25) | Hard (13) | Median latency |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | 30.0% | 66.7% | 28.0% | 0.0% | 4.2 s |
| Qwen3.5-2B | 50.0% | 75.0% | 48.0% | 30.8% | 6.1 s |
| Qwen3.5-4B | 88.0% | 100.0% | 96.0% | 61.5% | 14.3 s |
| Qwen3.5-0.8B + run 2 LoRA, `Q8_0` | 60.0% | 91.7% | 52.0% | 46.2% | 2.0 s |

The last row is the fine-tuned model in the same setup (see [Running on CPU](#running-on-cpu-gguf)): at 0.8B it scores above the off-the-shelf 2B model, and answers faster because it returns only the SQL.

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

Each run writes its predictions to `results/`. The table above is built from those files, and `diff` compares two runs question by question (base to run 2: 17 questions gained, 2 lost):

```bash
uv run python -m text2sql.report table "Qwen3.5-0.8B=results/Qwen3.5-0.8B-Q4_K_M_<timestamp>.jsonl" ...
uv run python -m text2sql.report diff results/<base>.jsonl results/<run2>.jsonl
```

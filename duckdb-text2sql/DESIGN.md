# Design notes

Why duckdb-text2sql is built the way it is: the decisions, the alternatives that were considered, and what the results taught along the way. The [README](README.md) explains how to run each part and the [ROADMAP](ROADMAP.md) tracks progress; this file is for someone who wants to understand the reasoning, or build something similar.

The goal throughout: a small model that turns an English question plus a database schema into DuckDB SQL, runs on a laptop, and is judged by whether its SQL actually returns the right rows.

## Contents

1. [The core principle: verify by execution](#1-the-core-principle-verify-by-execution)
2. [Choosing the model](#2-choosing-the-model)
3. [Evaluation](#3-evaluation)
4. [Training data](#4-training-data)
5. [Fine-tuning (SFT)](#5-fine-tuning-sft)
6. [Reinforcement learning (GRPO)](#6-reinforcement-learning-grpo)
7. [Running on CPU: GGUF and quantization](#7-running-on-cpu-gguf-and-quantization)
8. [The demo](#8-the-demo)
9. [Testing and engineering practice](#9-testing-and-engineering-practice)
10. [What did not work, or not as expected](#10-what-did-not-work-or-not-as-expected)
11. [Tools at a glance](#11-tools-at-a-glance)

## 1. The core principle: verify by execution

Every part of the project uses one rule: **SQL is correct only if it runs and returns the same rows as a reference query.** The evaluation scores models this way, the training data is filtered this way, and the reinforcement learning reward is computed this way.

The common alternative is to compare the SQL text against a reference (exact match, or token overlap). That rewards the wrong thing. `SELECT count(*) FROM singer` and `SELECT COUNT(singer_id) FROM singer` are both right; a query that looks almost identical to the reference but joins on the wrong column is wrong. Text comparison gets both cases backwards.

Execution has its own pitfalls, so the comparison rules in `src/text2sql/compare.py` are explicit:

- Column names and column order are ignored (a model may alias or reorder columns), but the number of columns must match.
- Numbers compare after rounding to 2 decimals, so `3`, `3.0` and `Decimal('3.00')` are equal.
- Row order matters only when the question asks for an ordering.
- A midnight timestamp equals the same date (what `date_trunc` returns).

The rules are tested, and the gold SQL for every evaluation question is checked to score 100% against itself (`--backend gold`).

## 2. Choosing the model

**Decision: Qwen3.5-0.8B, fine-tuned.**

The baseline (phase 0) scored off-the-shelf Qwen3.5 models on the same 50 questions, 4-bit, on a laptop CPU:

| Model | Accuracy |
|---|---|
| Qwen3.5-0.8B | 30% |
| Qwen3.5-2B | 50% |
| Qwen3.5-4B | 88% |

The 4B model is already good, so fine-tuning it would show little. The 0.8B model is fast, fits easily in a laptop's or browser's memory, and has the most room to improve, which makes it the better test of whether the training method works. It is also small enough to train on a free GPU.

Why Qwen3.5: a recent open-weight family with sizes from 0.8B upward, an Apache 2.0 license, and support in transformers, peft, TRL and llama.cpp. It is a hybrid architecture (mostly linear-attention layers plus some full attention), which mattered in two places: LoRA targets both kinds of layer, and batched generation was checked against one-at-a-time generation because left padding could affect the linear-attention state.

Thinking mode is turned off everywhere. The task is to produce a query, and long reasoning would make a small model slower without a clear gain.

## 3. Evaluation

### Hand-written questions on generated databases

`src/text2sql/schemas.py` builds four databases (ecommerce, flights, hr, web) from a fixed random seed, so they are identical on every machine and nothing large is committed. `evals/baseline_v0.jsonl` holds 50 hand-written questions (easy, medium, hard) with reference SQL. The `web` database has `LIST` columns, to test DuckDB features that standard benchmarks never touch.

These databases are never used for training. The four synthetic training databases and the Spider databases are different schemas, so the evaluation measures generalization rather than memorization.

### Larger held-out sets

50 questions is a small sample: one question is 2 points. Two larger sets give steadier numbers:

- **Spider-DuckDB validation** (895 questions, 20 databases not used in training): the standard benchmark, converted to DuckDB.
- **DuckDB-specific validation** (220 questions on the unseen `repos` database): DuckDB features on a new schema. Its questions come from the same templates as training, so its score is optimistic and is reported with that caveat.

### Comparing runs fairly

Model scores depend on precision, decoding settings and even library versions. The training notebook therefore scores the base model, the earlier adapter (`--compare-adapter`) and the new adapter in the same session with the same settings. Numbers from different sessions are not compared directly.

## 4. Training data

### Spider converted to DuckDB

Spider is the standard text-to-SQL dataset, but its SQL is for SQLite. `src/text2sql/spider.py` converts each database to DuckDB, transpiles each query with [sqlglot](https://github.com/tobymao/sqlglot), and **keeps an example only if DuckDB returns the same result as SQLite on the same data.**

A plain transpile kept 64.5% of training examples. Fixing SQLite habits in the query's syntax tree before transpiling (double-quoted strings, ungrouped columns, case-insensitive `LIKE`, integer division) raised that to 88.5%. Each fix is still checked by execution, so a wrong rewrite cannot slip in; one early bug in the `GROUP BY` fix was caught exactly this way.

Two problems surfaced later and led to version 2 of the dataset:

- **Ties at a `LIMIT`.** With two rows tied for first, `ORDER BY count(*) DESC LIMIT 1` can return either, and the build was not reproducible. Such examples are now rejected, and DuckDB runs single-threaded so two builds are byte-identical.
- **`T1`/`T2` aliases.** Spider's style is to alias every table. The first fine-tuned model copied it and then often attached columns to the wrong alias, so v2 replaces aliases with table names (re-verified by execution).

### DuckDB-specific examples

Spider never uses `LIST`, `STRUCT`, `QUALIFY`, lambdas or DuckDB's date functions, and those are where small models failed most in the baseline (8% and 17% on the `web` database). `src/text2sql/synth.py` generates questions from templates over four new databases.

Template output can be wrong in subtle ways, so **each template has a second, independent query** that answers the same question another way, often in plain SQL. `list_contains(tags, 'live')` is checked against an `EXISTS` over `unnest(tags)`. An example is kept only if both agree and the result is not trivially empty or zero. A ranking check written with `rank()` also catches ties automatically: the target returns one row but the check returns all tied rows.

The synthetic set is small (408 train) next to Spider (6,195), so it is repeated 4 times in the training mix.

### Publishing with versions

Both datasets are on the Hugging Face Hub with dataset cards and version tags (`v1`, `v2`). Training pins a tag, so a run can always be traced to the exact data it saw.

## 5. Fine-tuning (SFT)

### LoRA instead of full fine-tuning

LoRA (rank 16, on the attention, linear-attention and MLP projections) trains about 10 million parameters, 1.3% of the model. It fits on a free 16 GB T4 with room for long schema prompts, trains in under an hour, and the result is a 40 MB adapter instead of a 1.5 GB model. For teaching a small model a narrow output format and dialect, LoRA is usually close to full fine-tuning in quality.

### Loss on the answer only

The prompt (system message, schema, question) is often much longer than the SQL. Training on the whole sequence would spend most of the effort predicting schemas. The loss is computed on the answer tokens only. Qwen3.5's vocabulary has 248k entries, so the output layer is also applied only at answer positions, which saves most of the activation memory. A test checks this loss equals the model's own loss with the prompt masked out.

### Free GPUs: Kaggle

Training runs on a free Kaggle T4 from a notebook that clones this repository and calls the training script. The notebook holds no logic of its own, so the code is tested and reviewed like everything else. Two practices made the free tier workable:

- **A smoke test first**: a few steps on a few questions, to catch errors in minutes instead of after an hour.
- **Save & Run All**: the full run happens as a background job, so closing the browser does not stop it.

The T4 has no bf16 support, so training uses fp16 mixed precision with fp32 master weights.

### What changed between run 1 and run 2

Run 1 (2 epochs) reached 56% on the hand-written set. Its analysis showed three problems: `T1`/`T2` aliases copied from Spider, almost no per-group ranking (1 of 13 hard questions), and a sharp loss drop at the start of epoch 2, a sign of memorization.

Run 2 changed **the data, not the hyperparameters**: aliases removed, ties removed, two new families of ranking examples, and one epoch. Hard questions went from 1 to 6 of 13, per-group ranking with tie-breaks from 6 to 18 of 18, and the aliases disappeared. This is the most useful lesson of the project so far: looking at what the model gets wrong and fixing the data did more than tuning would have.

Spider validation did not move (66.3% to 66.5%). The analysis showed why: the main error is a column name that does not exist in the schema, often a plausible name the question suggests. Supervised training only shows correct answers; it never penalizes a made-up column. That motivated phase 3.

## 6. Reinforcement learning (GRPO)

### Why reinforcement learning

With an execution check, the model can be rewarded for SQL that works rather than only shown SQL that works. GRPO samples several answers per question, runs them all, and pushes the model towards the answers that scored above the group's average. A made-up column fails to run and scores below its siblings, so it is directly discouraged.

### The reward

`src/text2sql/reward.py`: **1.0** if the SQL returns the reference rows, **0.1** if it runs but returns something else, **0** otherwise. This follows the Arctic-Text2SQL-R1 paper, which found a simple execution reward works better than elaborate partial credit. The small 0.1 rewards valid SQL without letting it compete with correct SQL. There is deliberately no credit for matching the row or column count: the model would learn to game that without getting answers right.

Before training, the reward was checked against the evaluation: re-scoring all of run 1's predictions with it gives the same status as the evaluation for every one (1,086 of 1,086), and later all 3,495 predictions from run 2's session.

### A sandbox for model-written SQL

During training the model writes thousands of queries that are executed automatically. They run on a read-only database with external access (files, network, extensions) disabled and the configuration locked, must be exactly one `SELECT` statement, stop after 5 seconds, and fetch at most one row more than the reference result. The demo uses the same sandbox.

### Scan before training

GRPO learns nothing from a question where all sampled answers score the same: there is no "better than average". Run 2 was trained on these questions and might answer most of them right every time. Rather than guess, a first job sampled 8 answers for each of 1,000 training questions:

| | Questions |
|---|---|
| Always right (no signal) | 393 |
| Never right (no signal) | 54 |
| Mixed (useful) | 553 |

Training uses only the 553 mixed questions. The scan also measured sampling speed (2.6 seconds per question), which sized the training run to fit a Kaggle session.

### Configuration choices

- [TRL](https://github.com/huggingface/trl)'s `GRPOTrainer`, continuing from the run 2 adapter rather than starting over.
- 8 samples per question at temperature 1.0, 4 questions per optimizer step, learning rate 1e-5 (much lower than SFT's 2e-4, because the model is already good and RL updates are noisy).
- No KL penalty (`beta = 0`), which also means no reference model in memory. Recent GRPO recipes such as DAPO drop the penalty, and the before-and-after evaluation would show any drift.
- One GPU. Kaggle offers two T4s, but `GRPOTrainer` does not support PyTorch's `DataParallel`, so the script pins one.

### An fp16 detail worth knowing

The first smoke test logged `grad_norm: nan` on every step. With fp16, the gradient scaler starts at a high scale, and steps whose gradients overflow are skipped while it halves the scale. Two steps could not show whether training would ever update the weights, so the script now reports how many steps had finite gradients and how many LoRA tensors changed. The 6-step smoke test then showed the expected pattern: 5 skipped steps while the scale settled, then normal updates, with every LoRA tensor changed.

### Result of the first run

The full run trained on the 553 mixed questions in 74 minutes on a Kaggle T4 (138 steps of 4 questions with 8 samples each, learning rate 1e-5, `beta` 0, so no KL penalty against run 2). Run 2 and the new adapter were scored in the same session:

| Set | Questions | Run 2 | GRPO | Gained / lost |
|---|---|---|---|---|
| Hand-written | 50 | 60.0% | 60.0% | 0 / 0 |
| DuckDB-specific validation | 220 | 85.5% | 85.9% | 5 / 4 |
| Spider validation | 895 | 66.0% | 68.4% | 48 / 27 |

The Spider gain is the first difference between two trained models in this project that is clearly larger than run-to-run noise (exact McNemar test, p = 0.02; run 1 against run 2 was 63 gained and 61 lost). But it is not the gain GRPO was aimed at. Made-up column names were the main error left after run 2, and the reward gives them 0, below a query that runs and returns the wrong rows (0.1). Binder errors for unknown columns went from 92 to 91. What fell were other execution errors (47 to 36), mostly references to tables not in the query or not in the schema (17 to 10) and failed type conversions (10 to 4), and wrong results (165 to 156). GROUP BY errors did not change (10).

A likely reason: the model cannot learn a column name it has never seen. Spider validation uses databases absent from training, and the schema in the prompt is the only source of the right names. GRPO rewards picking from what the model already tends to write, so it helps with habits (casts, joining the tables it refers to) more than with reading an unfamiliar schema. Showing the model a smaller, more relevant schema is the other way to attack column names, which is what the schema-retrieval project measures.

Two cautions: it is one seed, and the gain is on Spider, the same kind of question GRPO trained on. The hand-written and DuckDB-specific sets are the better test of transfer, and those did not move. The adapter is published in v1.1 with these numbers and cautions in its card. The GGUF and the browser demo still use run 2: a better Spider score from one seed is not yet a reason to change what people download.

### What the scan showed

Among the 1,000 training questions, run 2 got at least one of 8 samples right for 946, but all 8 right for only 393. The model can often write the right query and does not reliably pick it, which is the gap GRPO is meant to close. Picking among several samples at inference time, for example by running them and preferring a result most samples agree on, is a cheaper way to use the same gap. These are training questions the model has seen, so the numbers are optimistic about unseen data.

## 7. Running on CPU: GGUF and quantization

To run without a GPU, `scripts/export_gguf.sh` merges the adapter into the base model and converts it to GGUF for [llama.cpp](https://github.com/ggml-org/llama.cpp). As a control, the base model converted by the same script scores the same as the officially published GGUF.

Run 2 at different quantization levels, 50 hand-written questions:

| Format | Size | Accuracy |
|---|---|---|
| Full precision (GPU) | | 60% |
| `Q8_0` | 812 MB | 60% |
| `Q6_K` | 630 MB | 58% |
| `Q5_K_M` | 581 MB | 56% |
| `Q4_K_M` | 535 MB | 46% |

The base model loses nothing at 4-bit, but the fine-tuned model loses 7 questions. A likely explanation: fine-tuning changes the weights only slightly, and coarse rounding erases part of those changes. The lesson is to **measure quantization on the fine-tuned model**, not assume the usual 4-bit default is safe. `Q8_0` matches full precision, so it is the published format.

## 8. The demo

### First version: Gradio on a server

The first demo (`space/`) is a Gradio app that runs llama.cpp's `llama-server` and executes the SQL in the reward's sandbox. Its logic lives in `src/text2sql/demo.py` so it is tested with the rest of the code, and `space/app.py` is only the interface. Testing it in a Linux container caught a missing system library (`libgomp1`) before deployment.

Hugging Face then turned out to require a paid plan for Gradio Spaces, even on free CPU hardware. Static Spaces remain free.

### Final version: everything in the browser

The hosted demo (`web/`) runs entirely in the visitor's browser, so there is no server to pay for:

- **Model**: [wllama](https://github.com/ngxson/wllama), llama.cpp compiled to WebAssembly, runs the same `Q8_0` GGUF. In Chrome it answers in 2 to 4 seconds with the same SQL as `llama-server`. The first visit downloads 812 MB, which the browser caches.
- **SQL**: [DuckDB-Wasm](https://github.com/duckdb/duckdb-wasm). Its release is older than the Python package used everywhere else, so the page does not open `.duckdb` files. `src/text2sql/web_demo.py` exports each table to Parquet, and the page recreates the tables from the same schema the model sees. A test checks that the recreated tables equal the originals.
- **Prompt**: the page has no tokenizer, so it cannot apply the chat template itself. The build writes the exact training prompt split around the question, and a test checks that it reproduces the training prompt character for character.
- **Safety**: the same rules as the server: one `SELECT` only (checked with DuckDB's own parser), external access off, a time limit and a row cap.
- **Your own data**: visitors can load CSV, Parquet or JSON files. Each file becomes a table in a new DuckDB instance that is locked the same way, so generated SQL cannot read the files again or anything else. The schema text is built the way `schemas.schema_ddl` builds it, and the prompt from a template split around both schema and question, which is tested against the training prompt like the fixed one. The model never saw these schemas, so the page says to expect more mistakes, checks that the prompt fits the context, and lets the visitor fix the SQL and run it again. `.duckdb` files are not accepted, for the same version reason as above.
- **Testing the page**: the parts that need no browser (SQL extraction, result formatting, table names, the prompt) live in `web/lib.js` and are tested with Node's built-in test runner, so CI needs no browser and no extra packages. The full page was checked by hand and with a headless Chrome script.
- **Speed**: llama.cpp in the browser needs cross-origin isolation headers for multi-threading, which the Space sets in its card.

The trade-off is a large first download in exchange for zero hosting cost and no server that could be abused.

## 9. Testing and engineering practice

- **Model code tested on CPU.** A tiny, randomly initialized Qwen3.5 (4 layers, hidden size 32, the real tokenizer) lets the tests exercise the training, generation and GRPO code in seconds without downloading weights. They check behavior, not just that code runs: the answer-only loss equals the masked full loss, GRPO changes only LoRA weights, the reward receives each question's own database and reference.
- **CI on every pull request** runs the test suite and the model tests (GitHub Actions).
- **Pinned versions** for training libraries (`requirements-train.txt`), because text generation and training behavior can change between releases.
- **Small, reviewed changes.** Every change goes through a pull request with its tests, and results are recorded with the code that produced them.
- **Versions on the Hub.** Datasets and adapters carry tags (`v1`, `v2`, `run1`, `run2`), and every result names the version it used.
- **Data checks reused as tests.** The same execution check that filters training data verifies the gold SQL of the evaluation set and the reward function.

## 10. What did not work, or not as expected

Worth recording, because the dead ends taught as much as the successes:

- **Aliases were not the main problem.** Run 1's analysis suggested that `T1`/`T2` aliases caused many errors. Removing them fixed the style but barely moved Spider accuracy; made-up column names were the real issue.
- **A second epoch memorized.** Run 1's loss fell sharply at the start of epoch 2 without a matching gain in accuracy.
- **Fewer passes over rare examples cost some skills.** Run 2 saw the DuckDB-specific list and struct examples half as often as run 1, and some of those question types got worse (list membership returning rows: 24 to 18 of 24).
- **4-bit quantization hurt the fine-tuned model** although it did not hurt the base model.
- **The f16 GGUF crashed `llama-server` on CPU**, so f16 is only an intermediate step.
- **Gradio Spaces now cost money**, which led to the browser version.
- **GRPO did not reduce made-up column names**, its main target. It raised Spider validation from 66.0% to 68.4% through other error types.
- **The type-aware Spider transpile rescued nothing for type reasons**: the examples credited to it were ties that happened to match. Making the build reproducible exposed this.

## 11. Tools at a glance

| Need | Tool | Why |
|---|---|---|
| Database engine | DuckDB | The target dialect; fast, embedded, no server, rich types |
| SQL dialect conversion | sqlglot | Parses SQLite and writes DuckDB; its syntax tree allows targeted fixes |
| Base model | Qwen3.5-0.8B | Small, open (Apache 2.0), most room to improve |
| Fine-tuning | transformers, peft (LoRA) | Standard, well supported for Qwen3.5 |
| Reinforcement learning | TRL `GRPOTrainer` | Maintained GRPO implementation that accepts a custom reward |
| Training hardware | Kaggle T4 (free) | Enough for a 0.8B model with LoRA; background runs |
| Datasets and models | Hugging Face Hub | Versioned with tags, with dataset and model cards |
| CPU inference | llama.cpp, GGUF `Q8_0` | Runs on a laptop; same results as full precision |
| Browser inference | wllama, DuckDB-Wasm | Free static hosting, nothing runs on a server |
| Python environment | uv | Fast, locked dependencies |
| Tests and CI | pytest, GitHub Actions | Every pull request is tested, including model code |

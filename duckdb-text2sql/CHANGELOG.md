# Changelog

## Unreleased

### Demo
- When the first query fails or returns no rows, the browser demo samples up to 5 more and shows the result most of them agree on, and says to check the SQL. Measured in [sql-repair](../sql-repair/) with 5 samples: Spider-DuckDB validation 66.6% to 70.6%, BIRD-DuckDB dev with hints 17.9% to 22.6%. Agreement between samples is not proof: on BIRD, 5 of 12 answers with 3 or more in agreement were right. None of the 10 hand-written questions whose first query fails is fixed by it.
- The Gradio demo in `space/` does the same.

### Data
- `python -m text2sql.bird --text-numbers` rewrites SQLite's implicit conversions between text and numbers and recovers 40 of the 64 BIRD dev questions rejected with a DuckDB error. Off by default: the published BIRD-DuckDB dataset is still v1 (1,389 questions).

### Scoring
- A missing value no longer equals the text `NULL`, and a number no longer equals the same number as text. No published result changes: none of the 87,233 stored answers that ran is scored differently, apart from 11 that DuckDB now rejects or stops before the comparison.

### Training
- Long GRPO runs survive a failed checkpoint push and a hanging query, end themselves after 30 minutes without progress, and refuse to mix with an earlier run's checkpoints. The smoke test covers pushing and resuming.
- The 400-step run with checkpoints: train reward 0.72 to 0.87, held-out Spider accuracy 67.0% at the start, 70.0% at step 100, 66.3% at step 400; full Spider validation 66.1% to 67.4% (p = 0.24). Results in the README.
- `python -m text2sql.fastkernels` installs causal-conv1d from a wheel saved by an earlier Kaggle session with the same torch, and compiles and saves one otherwise. Compiling took 25 minutes of GPU time per session. The GRPO and rl-study notebooks use it.

## 1.1.0 (2026-12-10)

The GRPO adapter is published: [bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo). It continues training run 2 with reinforcement learning (GRPO) and an execution reward. The GGUF and the browser demo still use run 2.

| Evaluation set | Run 2 | v1.1 GRPO adapter |
|---|---|---|
| Hand-written questions, 4 DuckDB databases (50) | 60.0% | 60.0% |
| Spider-DuckDB validation v2, 20 unseen databases (895) | 66.0% | 68.4% |
| DuckDB-specific validation v2, held-out database (220) | 85.5% | 85.9% |

Both scored in the same session on the same questions. On Spider validation 48 questions were gained and 27 lost (exact McNemar test, p = 0.02). Made-up column names, the main target, are not reduced (92 to 91 errors).

### Training
- Full GRPO run on the 553 training questions where run 2's 8 samples disagree; 138 steps on a Kaggle T4, 74 minutes.

### Documentation
- GRPO results and what they mean in the README and DESIGN.md; model card for the adapter, checked by `text2sql.release`.

## 1.0.0 (2026-12-07)

First release. The model is run 2: Qwen3.5-0.8B with a LoRA adapter, published merged as a `Q8_0` GGUF and running in a browser demo. Numbers are execution accuracy: a query counts only if it runs and returns the reference rows.

| Evaluation set | Base | v1.0 (run 2) |
|---|---|---|
| Hand-written questions, 4 DuckDB databases (50) | 30.0% | 60.0% |
| Spider-DuckDB validation v2, 20 unseen databases (895) | 33.2% | 66.5% |
| DuckDB-specific validation v2, held-out database (220) | 3.6% | 84.1% |

### Evaluation
- 50 hand-written questions over 4 deterministic DuckDB databases, scored by execution (#1, #2).
- Baseline for Qwen3.5 0.8B, 2B and 4B as GGUF on CPU (#2).
- `text2sql.report`: results tables and run-by-run comparisons from saved predictions.

### Data
- Spider converted to DuckDB, each query kept only if both engines return the same result; v2 rejects ties at a `LIMIT` and replaces `T1`/`T2` aliases (#3, #11). Published as `bhargavis/spider-duckdb`.
- DuckDB-specific examples with `LIST`, `STRUCT` and `QUALIFY`, each checked against a second query; v2 adds per-group ranking (#4, #12). Published as `bhargavis/duckdb-text2sql-synth`.

### Training
- LoRA fine-tuning script and Kaggle notebook (#5, #8, #13); run 1 and run 2 with error analysis (#10, #15).
- Execution reward and SQL sandbox (#14); GRPO scan and training jobs (#16, #18). The full GRPO run is not part of this release.

### Running the model
- GGUF export and CPU results: `Q8_0` matches the GPU result, 4-bit loses 7 of 50 (#17).
- Gradio demo for a server with llama.cpp (#20, #21).
- Browser demo as a free static Space, with own CSV, Parquet or JSON files, editable SQL and a button to remove the cached model (#22, #24).

### Engineering
- Tests in GitHub Actions: Python, model tests on a tiny model, and Node tests for the browser demo (#6, #24).
- A test that keeps email addresses, home-directory paths and tokens out of tracked files.
- `text2sql.release`: checks that the cards and Space files on the Hub match the repository.
- Design notes (#23) and roadmap (#9).

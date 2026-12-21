# Roadmap and progress

Where duckdb-text2sql stands, what comes next, and what the current results do and do not show. The [README](README.md) explains how each part works; this file tracks the plan.

Goal: a small text-to-SQL model for DuckDB that runs locally and is measured by execution: its SQL has to run and return the right rows, not just look similar to a reference query.

## Phases

| Phase | What | Status |
|---|---|---|
| 0 | Evaluation harness and baseline | Done |
| 1a | Spider converted to DuckDB, verified by execution | Done |
| 1b | DuckDB-specific synthetic examples | Done |
| 2 | LoRA fine-tuning (SFT) | Done (run 2 is the v1.0 model) |
| 3 | Reinforcement learning with execution rewards | Paused: built and smoke-tested, full run not done |
| 4 | Hugging Face Space demo and release | Done (v1.0) |

### Phase 0: evaluation harness and baseline (done)

- 50 hand-written questions over 4 deterministic DuckDB databases (ecommerce, flights, hr, web), in `evals/baseline_v0.jsonl`.
- Scoring by execution: column order is ignored, numbers are compared to 2 decimals, row order counts only when the question asks for it.
- Baseline, Qwen3.5 GGUF Q4_K_M on CPU with thinking off: 0.8B 30%, 2B 50%, 4B 88%. The small models fail most on DuckDB features such as `LIST` columns.

### Phase 1a: Spider-DuckDB (done)

- Spider's SQLite queries transpiled to DuckDB and kept only when both engines return the same result on the same data.
- Published as [bhargavis/spider-duckdb](https://huggingface.co/datasets/bhargavis/spider-duckdb). v1: 6,339 train and 919 validation examples. v2 (after the first fine-tuning run): ties at a `LIMIT` rejected, `T1`/`T2` aliases replaced with table names, reproducible build; 6,195 train and 895 validation.

### Phase 1b: DuckDB-specific examples (done)

- Template-generated questions over 4 new databases with `LIST`, `STRUCT` and list-of-struct columns. Each target query is checked against a second query written another way; ties and trivial results are rejected.
- v1: 342 train and 193 validation examples. v2 (after the first fine-tuning run) adds per-group ranking with explicit tie-breaks and "most X per group" questions: 408 train and 220 validation. The validation database (`repos`) is never used for training.
- Published as [bhargavis/duckdb-text2sql-synth](https://huggingface.co/datasets/bhargavis/duckdb-text2sql-synth).

### Phase 2: LoRA fine-tuning (done)

Done:
- Training script `src/text2sql/sft.py`: LoRA (r=16) on Qwen3.5-0.8B, loss on answer tokens only, the synthetic set repeated 4 times in a mix of about 7,700 examples.
- Kaggle notebook for a free T4 GPU, with a 10-step smoke test before the full run.
- Model tests on a tiny random model, run in CI.
- Smoke test passed on Kaggle (about 4.8 s per optimizer step).
- First full run (2 epochs, about 80 minutes on a T4). Execution accuracy, base to fine-tuned: hand-written 30.0% to 56.0%, Spider validation 31.0% to 62.7%, DuckDB-specific validation 3.1% to 89.1%. Adapter in [bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora) (private for now).
- Error analysis (`src/text2sql/analyze_sft.py`): most of the gain is SQL that runs. Hard questions did not improve, because the model copied Spider's style (`T1`/`T2` aliases, no CTEs, fewer window functions) and drops per-group ranking. Answers with `T1`/`T2` aliases are right 35% of the time.
- Model card for the adapter (`model_cards/`).

Next:
- [x] Run 2 data, aimed at the error analysis: Spider-DuckDB v2 (readable aliases, ties at a `LIMIT` rejected, reproducible build) and synthetic v2 (per-group ranking with tie-breaks, "most X per group")
- [x] Run 2 training setup: 1 epoch instead of 2; full Spider validation (895); run 1 scored in the same session on the same questions (`--compare-adapter`)
- [x] Run 2 on Kaggle (1 epoch, about 40 minutes), compared with run 1 in the same session: hand-written 56.0% to 60.0%, Spider validation 66.3% to 66.5%, DuckDB-specific 80.5% to 84.1%; hard questions 1 to 6 of 13; per-group ranking fixed; no `T1`/`T2` aliases. Wrong column names remain the main Spider error. Tags `run1` and `run2` in the adapter repository.
- [x] Merge the adapter and convert to GGUF (`scripts/export_gguf.sh`), then score it on the same CPU setup as the phase 0 baseline: `Q8_0` 60.0% (same as on GPU, above the off-the-shelf 2B at 50.0%); `Q4_K_M` 46.0%, so 4-bit costs the fine-tuned model 7 of 50 questions while the base model loses none
- [ ] Decide whether to make the adapter public

### Phase 3: reinforcement learning with execution rewards (first run done)

Everything is built and tested, but the full training run did not complete (the Kaggle session stayed queued for a GPU), so v1.0 ships run 2 and this phase continues after the release.


- [x] Reward function built on the existing comparison code: 1.0 correct result, 0.1 runs but wrong, 0 otherwise (`reward.py`)
- [x] Sandbox for model-written SQL: one SELECT only, no file or network access, timeout, row cap
- [x] Offline check: re-scoring run 1's 1,086 predictions gives the same status as its evaluation for every one
- [x] GRPO script (`grpo.py`, TRL's GRPOTrainer) that continues training the run 2 adapter, with model tests on a tiny Qwen3.5 and a Kaggle notebook (`notebooks/kaggle_grpo.ipynb`)
- [x] Scan on Kaggle: sample 8 answers from run 2 for 1,000 training questions; GRPO only learns from questions with mixed results. 553 mixed, 393 always right, 54 never right; 2.6 s per question
- [x] Smoke test of the training job: steps with overflowing fp16 gradients are skipped while the scaler settles, then every LoRA tensor changes
- [x] GRPO run on the 553 mixed questions (Kaggle T4, 74 minutes): Spider validation 66.0% to 68.4% (48 gained, 27 lost, p = 0.02); hand-written and DuckDB-specific sets flat. Wrong column names, the main target, not reduced (92 to 91)
- [x] Pick among several samples at inference time by running them: 8 samples after a failed first query take Spider validation from 66.6% to 71.3% ([sql-repair](../sql-repair/)); in the browser demo with 5 samples (the scan shows at least one of 8 is right for 946 of 1,000 questions, all 8 for only 393)
- [x] Compare against run 2 on the same evaluation sets, in the same session
- [ ] Second seed of the GRPO run, to confirm the Spider gain
- [x] Publish the GRPO adapter in v1.1 ([bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo))
- [ ] GGUF of the GRPO adapter for the browser demo, if a second seed confirms the gain

### Phase 4: demo and release (done)

- [x] GitHub Actions: test suite and model tests on every pull request
- [x] Space app (`space/`, `demo.py`): pick one of the four evaluation databases, ask a question, see the SQL and its result; run 2 as `Q8_0` GGUF on CPU with llama.cpp, SQL in the reward's sandbox
- [x] Publish the `Q8_0` GGUF ([bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf))
- [x] Browser demo (`web/`, `web_demo.py`): the model (wllama, llama.cpp compiled to WebAssembly) and DuckDB-Wasm run in the visitor's browser, so it can be a free static Space; Gradio Spaces now need a paid plan
- [x] Browser demo published as a free static Space: [bhargavis/duckdb-text2sql](https://huggingface.co/spaces/bhargavis/duckdb-text2sql)
- [x] Let people use their own data in the browser demo: CSV, Parquet or JSON files, one table per file, read in the page and never uploaded
- [x] Edit the generated SQL and run it again; a button to remove the cached model
- [x] Node tests for the page's helpers (`web/lib.test.js`), run in CI
- [ ] Accept `.duckdb` database files too (needs a DuckDB-Wasm release that reads files from the current Python DuckDB)
- [x] Release checks: `text2sql.release` compares the model, dataset and Space files on the Hub with the repository; a test keeps personal data and tokens out of tracked files
- [x] v1.0 release with run 2 ([CHANGELOG.md](CHANGELOG.md))
- [x] Design notes: decisions, alternatives and what did not work ([DESIGN.md](DESIGN.md))
- [x] Write-up of the GRPO results (README, DESIGN.md)

### Harder evaluation: BIRD-DuckDB (in progress)

Spider questions are short and its databases small; BIRD has real databases, wide tables and questions that need a hint. It is the second benchmark of the planned pass@k study (does GRPO teach new queries or only sharpen ones the model could already write).

- [x] BIRD dev converted to DuckDB and verified by execution: 1,389 of 1,534 kept (`bird.py`)
- [x] Evaluation with and without BIRD's hint, per difficulty (`bird_eval.py`, Kaggle notebook)
- [x] Published as [bhargavis/bird-duckdb](https://huggingface.co/datasets/bhargavis/bird-duckdb), tag `v1`
- [x] Greedy scores for the base model, run 2 and the GRPO adapter: 8.1%, 17.9% and 19.7% with hints; 3.6%, 11.7% and 12.8% without
- [x] Recover the text-to-number arithmetic cases with a type-aware rewrite: `--text-numbers` recovers 40 of the 64 DuckDB errors, v1 questions unchanged
- [ ] Decide whether to publish the 1,429-question build as v2 (all results so far are on v1)

## Known limitations

These affect how the results should be read.

- The hand-written evaluation set has 50 questions, so one question is 2 points. Spider validation (895 questions) and synthetic validation (220) are the steadier numbers.
- Each run used one seed; run-to-run variation is not measured yet. Run 2 against run 1 on Spider validation (595 against 593 correct, 63 gained and 61 lost) is within that noise.
- Synthetic questions come from templates. Synthetic validation uses the same templates on a new schema, so it partly measures familiarity with the phrasing. The hand-written set is the better test of transfer.
- The phase 0 baseline used 4-bit GGUF models on CPU, while the fine-tuning notebook evaluates in full precision on GPU. The GGUF export closes this gap for the hand-written set: run 2 at `Q8_0` on CPU scores the same as on GPU. Spider and synthetic validation have only been scored on GPU.
- Hyperparameters are reasonable defaults, not tuned.

## Log

| Date | Milestone |
|---|---|
| 2026-11-27 | Evaluation harness and baseline for Qwen3.5 0.8B, 2B and 4B |
| 2026-11-28 | Spider-DuckDB pipeline; dataset published |
| 2026-11-28 | DuckDB-specific synthetic examples |
| 2026-11-28 | LoRA training script and Kaggle notebook |
| 2026-11-29 | CI on GitHub Actions; synthetic dataset published; first LoRA run: Spider validation 31% to 63%, hand-written 30% to 56% |
| 2026-12-02 | Execution reward and SQL sandbox for phase 3, checked against run 1's predictions |
| 2026-12-03 | Second LoRA run on v2 data: hard questions 1 to 6 of 13, per-group ranking fixed, Spider validation flat at 66.5% |
| 2026-12-04 | GRPO scan: 553 of 1,000 training questions have mixed results; run 2 exported to GGUF, `Q8_0` matches the GPU score on CPU |
| 2026-12-07 | v1.0 released with run 2; full GRPO run: Spider validation 66.0% to 68.4%, other sets flat |
| 2026-12-10 | v1.1: GRPO adapter published |
| 2026-12-12 | BIRD dev converted to DuckDB: 1,389 of 1,534 questions verified |
| 2026-12-13 | BIRD-DuckDB published on the Hub (`v1`) |
| 2026-12-15 | GRPO's greedy gains rechecked on altered databases in [rl-study](../rl-study/): they hold on Spider and BIRD |

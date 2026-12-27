# rl-study

Does reinforcement learning teach a small text-to-SQL model to write queries it could not write before, or does it only make it more reliable at queries it could already write?

The [duckdb-text2sql](../duckdb-text2sql/) GRPO adapter raised greedy accuracy on Spider-DuckDB validation from 66.0% to 68.4%. Greedy accuracy cannot tell the two explanations apart. pass@k can: if GRPO only sharpens, the GRPO model wins at pass@1 and the model it started from catches up or wins at large k, because sampling enough answers from the starting model already finds what GRPO made likely. This is the test Yue et al. (2025, "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?") ran on math and code; here it runs on text-to-SQL with execution-verified answers.

Status: the code for Days 1 to 6 is written. The pass@k runs for base, run2 and grpo are complete. At 0.8B, GRPO only sharpens: it gains at pass@1 and the gain is gone by pass@16 (see [The answer at 0.8B](#the-answer-at-08b)). The 400-step GRPO run with checkpoints is done (held-out accuracy peaked at step 100; see ../duckdb-text2sql); its checkpoints at steps 100 and 200 are sampled ([results so far](#along-the-400-step-run-steps-300-and-400-still-to-come)); steps 300 and 400 are still to do. The 2B runs are planned for later. The greedy results below are final.

## Models and sets

| Model | What it is |
|---|---|
| base | Qwen3.5-0.8B, no fine-tuning |
| run2 | LoRA SFT on Spider-DuckDB and DuckDB-specific examples ([adapter](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora), tag `run2`) |
| grpo | run2 continued with GRPO and an execution reward ([adapter](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo), v1.1) |
| base-2b, run2-2b, grpo-2b | The same three stages on Qwen3.5-2B: the run 2 SFT recipe, then GRPO from that adapter (planned; private until the runs finish) |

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
- **Right by accident.** An answer can return the gold rows on the question's database by luck: a filter on the wrong column that selects the same rows, a value read off this data, a join that happens to drop nothing. Following the idea of test-suite accuracy (Zhong, Yu and Klein, 2020), every distinct correct answer is run again, with the gold query, on altered copies of its database: rows stored in another order, and each column's values permuted within its table (same values and keys, different rows together). Id-like columns whose values correspond one to one, such as a player's id and FIFA id, are permuted together, so a join on either still finds the same rows; without that, BIRD answers joining on the other id were flagged. An answer that no longer matches is fragile. A third copy with a fifth of the rows removed is optional, since it breaks foreign keys and so also fails harmless extra joins. On the first 859 Spider questions sampled from the base model, 42 of 2,092 correct samples (2.0%) were fragile, and 12 questions were solved only by fragile answers. Of six fragile answers read, five were right by accident (one used the country code of Pakistan for Kabul, whose region happens to match) and one was not: permuting can repeat a pair of values in a two-column key, so `COUNT(DISTINCT x)` and `COUNT(*)` can differ on the copy.
- **Across sizes.** The effect of GRPO is grpo minus run2 in pass@k, per question, at each k. It is measured at 0.8B and at 2B on the same questions, each with a paired bootstrap interval, and the two are compared with a bootstrap of the per-question difference between them. The summary per size is the first k at which the gain is gone. If RL only sharpens, that k is small at both sizes; if the larger model gains at every k, RL may be finding answers it could not sample before.
- **Along the GRPO run.** The longer GRPO run in duckdb-text2sql pushes a checkpoint every 100 steps. Each is sampled on a fixed subset of 300 questions per set, with run2 as step 0, to see when questions are first solved and whether pass@16 falls while pass@1 rises.

## pass@k

16 samples per question, with 95% bootstrap intervals.

![pass@k for base, run2 and grpo on Spider validation and BIRD dev with hints](figures/passk.png)

| Set | Model | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 |
|---|---|---|---|---|---|---|
| Spider validation (895) | base | 15.5% (14.0-17.1) | 23.6% (21.6-25.6) | 33.2% (30.8-35.7) | 43.4% (40.7-46.3) | 53.1% (49.8-56.3) |
| | run2 | 55.5% (52.9-58.1) | 65.3% (62.6-68.0) | 71.7% (69.0-74.4) | 76.5% (73.9-79.1) | 80.3% (77.6-82.9) |
| | grpo | 62.1% (59.4-64.7) | 69.6% (66.9-72.3) | 74.5% (71.8-77.1) | 78.0% (75.3-80.6) | 80.3% (77.6-83.0) |
| BIRD dev, with hints (1,389) | base | 2.6% (2.2-3.1) | 4.5% (3.8-5.3) | 7.1% (6.1-8.2) | 10.5% (9.2-12.0) | 14.6% (12.8-16.5) |
| | run2 | 11.6% (10.3-12.8) | 16.5% (14.9-18.0) | 22.0% (20.2-23.8) | 27.9% (25.8-30.0) | 33.9% (31.5-36.4) |
| | grpo | 15.2% (13.7-16.8) | 20.2% (18.4-22.0) | 25.1% (23.1-27.1) | 29.8% (27.6-32.1) | 34.3% (31.9-36.8) |

Fine-tuning (base to run2) is not only sharpening: run2 is ahead at every k, and the gap at pass@16 is still 27.3 points on Spider (24.0 to 30.4) and 19.3 on BIRD (16.9 to 21.7). Per question, run2 newly solves 264 Spider questions that base never solved in 16 samples (169 of them significant by Fisher's exact test) and loses 20 (none significant); on BIRD, 304 against 36 (91 and 1 significant). Its answers are also less varied: 7.1 distinct queries per question on Spider against 15.2. This is the baseline for reading grpo.

## The answer at 0.8B

GRPO minus run2, per question, with a paired bootstrap (95%):

| Set | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 |
|---|---|---|---|---|---|
| Spider validation | +6.5 (+5.4 to +7.6) | +4.3 (+3.1 to +5.4) | +2.7 (+1.5 to +4.0) | +1.5 (+0.1 to +2.9) | +0.0 (-1.8 to +1.8) |
| BIRD dev, with hints | +3.7 (+3.1 to +4.3) | +3.7 (+2.9 to +4.5) | +3.1 (+2.1 to +4.1) | +1.9 (+0.7 to +3.2) | +0.4 (-1.3 to +2.2) |

- GRPO sharpens and does not widen. Its gain falls as k grows and is gone at pass@16 on both sets. Fine-tuning, from base to run2, kept a gap of 19 to 27 points there.
- Each model solves the same 719 Spider questions at least once in 16 samples. GRPO newly solves 33 and loses 33 (6 and 3 significant by Fisher's exact test). On BIRD it is 78 against 72 (6 and 1), and 477 questions solved against 471.
- The gain is in reliability: 373 Spider questions and 258 BIRD questions are answered right more often (57 and 39 significant).
- Answers are less varied: 5.4 distinct queries per question on Spider against 7.1 for run2, and 11.1 against 13.1 on BIRD. That is what sharpening looks like.
- GRPO has fewer errors of every main kind on BIRD: unknown columns 26.5% to 23.6% of answers, syntax 15.7% to 13.4%, unknown tables 11.0% to 7.8%. Answers that run but return the wrong rows rise from 25.8% to 30.2%.

### Does it hold for answers right by accident?

Every correct answer of the three runs was rerun on altered copies of its database (see Method), and only answers that stayed correct count below. About 5 minutes on a laptop.

| Model | Spider: correct samples | fragile | BIRD: correct samples | fragile |
|---|---|---|---|---|
| base | 2,221 | 42 (1.9%) | 589 | 18 (3.1%) |
| run2 | 7,953 | 92 (1.2%) | 2,571 | 95 (3.7%) |
| grpo | 8,889 | 119 (1.3%) | 3,388 | 160 (4.7%) |

GRPO minus run2, counting only robust answers:

| Set | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 |
|---|---|---|---|---|---|
| Spider validation | +6.3 (+5.3 to +7.5) | +4.1 (+2.9 to +5.2) | +2.6 (+1.4 to +3.8) | +1.4 (-0.1 to +2.7) | +0.0 (-1.8 to +1.8) |
| BIRD dev, with hints | +3.4 (+2.8 to +4.0) | +3.4 (+2.6 to +4.1) | +2.8 (+1.8 to +3.7) | +1.7 (+0.5 to +2.9) | +0.6 (-1.2 to +2.4) |

- The answer does not change: the gain shrinks with k and is gone at pass@16. Both models still solve the same number of Spider questions at least once (712 each).
- GRPO's BIRD answers are a little more often right by accident (4.7% of correct samples against 3.7%), which takes 0.3 points off its pass@1 gain there.
- Fine-tuning keeps its gap at pass@16 with robust answers too: +27.8 points on Spider (24.6 to 30.9) and +17.9 on BIRD (15.6 to 20.3).

This is one GRPO run at one size. The longer run with checkpoints and the 2B replication test whether the result holds.

## Along the 400-step run

A fixed subset of 300 questions per set, 16 samples each, at four checkpoints of the longer GRPO run, with run2 as step 0 (`python -m rl_study.report` and `rl_study.trajectory`):

![pass@1, pass@4 and pass@16 at steps 0 to 400 of the GRPO run](figures/trajectory.png)

| Set | Step | pass@1 | pass@4 | pass@16 | Distinct SQL |
|---|---|---|---|---|---|
| Spider validation | 0 (run2) | 56.7% (52.3% to 61.1%) | 73.6% (69.1% to 77.9%) | 82.3% (78.0% to 86.3%) | 7.2 |
| | 100 | 63.5% (58.9% to 68.0%) | 75.1% (70.6% to 79.6%) | 81.3% (77.0% to 85.7%) | 5.5 |
| | 200 | 64.8% (60.2% to 69.4%) | 75.0% (70.3% to 79.5%) | 80.3% (75.7% to 84.7%) | 4.7 |
| | 300 | 64.8% (60.0% to 69.5%) | 74.0% (69.3% to 78.5%) | 79.7% (75.0% to 84.0%) | 4.3 |
| | 400 | 65.1% (60.3% to 69.8%) | 74.4% (69.8% to 78.8%) | 82.0% (77.7% to 86.0%) | 4.2 |
| BIRD dev, with hints | 0 (run2) | 13.9% (11.1% to 16.9%) | 25.6% (21.3% to 30.0%) | 37.0% (31.7% to 42.7%) | 12.7 |
| | 100 | 17.2% (13.9% to 20.8%) | 27.5% (22.9% to 32.3%) | 36.3% (31.0% to 42.0%) | 11.3 |
| | 200 | 18.6% (15.0% to 22.4%) | 27.8% (23.1% to 32.6%) | 34.3% (29.0% to 39.7%) | 10.2 |
| | 300 | 19.5% (15.7% to 23.4%) | 28.1% (23.2% to 33.0%) | 34.0% (28.7% to 39.3%) | 9.2 |
| | 400 | 19.8% (15.8% to 23.8%) | 27.4% (22.7% to 32.2%) | 34.3% (29.0% to 39.7%) | 9.0 |

Difference from step 0 on the same questions, with a paired bootstrap (95%):

| Set | Step | pass@1 | pass@4 | pass@16 |
|---|---|---|---|---|
| Spider validation | 100 | +6.8 (+5.0 to +8.6) | +1.5 (-0.5 to +3.6) | -1.0 (-4.0 to +2.0) |
| | 200 | +8.1 (+5.9 to +10.4) | +1.4 (-0.8 to +3.7) | -2.0 (-5.3 to +1.3) |
| | 300 | +8.0 (+5.6 to +10.4) | +0.4 (-2.0 to +2.8) | -2.7 (-5.7 to +0.3) |
| | 400 | +8.4 (+6.0 to +10.9) | +0.8 (-1.5 to +3.1) | -0.3 (-3.3 to +2.7) |
| BIRD dev, with hints | 100 | +3.3 (+2.1 to +4.7) | +1.9 (-0.0 to +4.0) | -0.7 (-4.0 to +2.7) |
| | 200 | +4.7 (+3.2 to +6.3) | +2.2 (-0.0 to +4.4) | -2.7 (-6.3 to +1.0) |
| | 300 | +5.6 (+3.9 to +7.3) | +2.5 (+0.2 to +4.8) | -3.0 (-6.7 to +0.7) |
| | 400 | +5.9 (+4.1 to +7.8) | +1.8 (-0.4 to +4.1) | -2.7 (-6.3 to +1.0) |

- **Longer training sharpens too, and does not widen.** After 400 steps pass@1 is 8.4 points higher on Spider and 5.9 on BIRD. pass@16 is not higher at any checkpoint on either set.
- Most of the gain comes in the first 100 steps: 6.8 of the 8.4 points on Spider and 3.3 of the 5.9 on BIRD.
- Answers keep getting less varied: from 7.2 to 4.2 distinct queries per question on Spider, and from 12.7 to 9.0 on BIRD.
- On Spider 11 questions are solved at step 400 that were not at step 0, and 12 are lost. On BIRD it is 12 against 20.

## Why run2 fails on BIRD

All 16 sampled answers per question, sorted by what happened when they ran. These are samples at temperature 1.0, not greedy answers.

| Questions | Count | Correct | Ran, wrong rows | Unknown column | Syntax error | Unknown table | Other errors |
|---|---|---|---|---|---|---|---|
| Spider validation | 895 | 55.5% | 17.1% | 14.3% | 3.7% | 5.4% | 3.9% |
| BIRD dev, with hints | 1,389 | 11.6% | 25.8% | 26.5% | 15.7% | 11.0% | 9.4% |
| BIRD, simple | 861 | 17.3% | 29.8% | 23.8% | 11.0% | 9.9% | 8.2% |
| BIRD, moderate | 406 | 2.5% | 19.6% | 31.2% | 22.0% | 12.9% | 11.7% |
| BIRD, challenging | 122 | 1.4% | 18.1% | 30.2% | 27.6% | 12.9% | 9.9% |

- On BIRD most answers (62.7%) do not run at all, against 27.3% on Spider. As questions get harder, syntax errors grow the most, from 11.0% to 27.6%.
- Of the 5,897 BIRD answers with an unknown column, 53.9% name a column that exists in another table (a missing join or the wrong table), 41.6% a column that exists nowhere, and 4.4% a real column with different spaces or punctuation, such as `examination_date` for `"Examination Date"`.
- The databases differ a lot: 23.2% of answers are correct on `student_club` and 1.5% on `california_schools`. In `superhero` and `thrombosis_prediction`, more than 40% of all answers name an unknown column.
- 918 of the 1,389 questions were never solved in 16 samples. For 164 of them no sample ran.
- Against base, fine-tuning cut syntax errors the most: from 38.6% to 15.7% of BIRD answers, and from 24.8% to 3.7% on Spider. Unknown columns fell much less on BIRD (29.6% to 26.5%), and their causes barely changed: 53.9% exist in another table for both models.

Errors are the visible part: a query that ran after its column name was corrected could still return the wrong rows.

## Do GRPO's greedy gains survive the check?

duckdb-text2sql reported GRPO (v1.1) gains over run2 with greedy decoding, each with an exact McNemar test. `python -m rl_study.greedy --hub` reruns every correct greedy answer on the altered databases and repeats the test counting only robust answers:

| Set | Questions | run2 | GRPO | Gained / lost | p | Robust run2 | Robust GRPO | Robust gained / lost | Robust p |
|---|---|---|---|---|---|---|---|---|---|
| Spider validation | 895 | 66.0% | 68.4% | 48 / 27 | 0.020 | 65.3% | 67.7% | 48 / 26 | 0.014 |
| BIRD dev, with hints | 1,389 | 17.9% | 19.7% | 53 / 29 | 0.011 | 17.1% | 18.6% | 48 / 28 | 0.029 |
| BIRD dev, no hints | 1,389 | 11.7% | 12.8% | 35 / 19 | 0.040 | 11.0% | 12.1% | 33 / 18 | 0.049 |

- The gain holds on all three sets. On Spider it does not change; on BIRD it is weaker: with hints, 5 of GRPO's 53 gained questions were answered right only by accident, and without hints the p-value is at the 0.05 line.
- GRPO has slightly more fragile answers than run2 on BIRD with hints (15 against 11).
- The five fragile gains with hints, read one by one: a birthday range compared as text (`BETWEEN '1936' AND '1956'` drops everyone born in 1956), an INTERSECT of names across different rows, a count of distinct users where the gold query counts badges, another join path between clients and districts, and strict bounds where the gold query includes the ends. The last three arguably read the question as well as the gold query does; the check measures agreement with the gold query.
- About two minutes on a laptop, including building the altered copies of the BIRD databases.

## Running

Sampling needs a GPU; the notebook [`notebooks/kaggle_passk.ipynb`](notebooks/kaggle_passk.ipynb) runs one model per session on a Kaggle T4 and uploads the samples to a private dataset repository. Progress is uploaded every 10 minutes while a run goes, and `--resume-hub` continues an unfinished run, so a session that ends early costs at most 10 minutes of sampling. Then, locally:

Kaggle shows no log while a session runs. `uv run python -m rl_study.progress base` reads the uploads instead: questions done per set, seconds per question, time left, and a warning (exit code 1) when nothing was uploaded for 30 minutes.

```bash
uv run python -m rl_study.report results/samples_*.jsonl --baseline base \
    --by difficulty --by db --transitions base:run2 --transitions run2:grpo
```

- `--by` splits pass@1 and pass@16 by BIRD difficulty or by database.
- `--failures set`, `--failures difficulty` or `--failures db` shows why answers fail, as shares of all answers. `uv run python -m rl_study.columns results/samples_*.jsonl` looks up the column names that do not exist: in another table, spelled differently, or invented. Both take a few seconds. With only one model's file, pass `--baseline run2` (its label) to the report.
- `--transitions BEFORE:AFTER` sorts every question into newly solved, lost, sharpened, dulled, unchanged or never solved, and counts how many of those changes pass a Fisher exact test (with 16 samples, 0 to 3 correct is still noise; 0 to 5 is not). It also reports how many questions each model solves at least once: if GRPO only sharpens, what it solves is a subset of what run2 already solved.
- `uv run --group plot python -m rl_study.plot results/samples_*.jsonl --out results/passk.png` draws the pass@k curves, one panel per set, with 95% bands. With 2B runs in the files, each size gets its own row of panels on a shared y axis; a stage keeps its color at both sizes and the 2B lines are dashed.
- `uv run python -m rl_study.sizes results/samples_*.jsonl --effect 0.8B=run2:grpo --effect 2B=run2-2b:grpo-2b --json results/sizes.json` gives the effect of GRPO at each size and k, and 2B minus 0.8B, on the questions all four models answered. Add `--effect SFT-0.8B=base:run2` and so on to compare SFT the same way.
- `uv run python -m rl_study.robust results/samples_<label>_<run_id>.jsonl` checks every correct answer on altered copies of its database (built once under `data/variants/`: about 80 MB for Spider, and about 1.7 GB for BIRD, whose databases are larger) and writes `..._robust.jsonl`; `report --robust` on those files first shows how many correct answers were fragile, then counts only robust ones. About a minute for 859 Spider questions.
- `uv run python -m rl_study.greedy --hub` runs the check on duckdb-text2sql's greedy predictions (above); it also takes local `*_predictions.jsonl` files.
- `uv run python -m rl_study.trajectory results/samples_run2_*.jsonl results/samples_step-*.jsonl --out results/trajectory.png` gives pass@1, pass@4 and pass@16 at each checkpoint, when each question was first solved, the questions solved at step 0 but not at the end, and the transitions between consecutive checkpoints.
- Every sampled answer has a kind: correct, wrong columns, wrong row count, wrong values, or the error class (unknown column, unknown table, unknown function, GROUP BY, type mismatch, syntax, timeout, not a SELECT).

The statistics, scoring and report code is tested without a GPU: `uv run pytest -q`.

## Plan

| Day | Work | Status |
|---|---|---|
| 1 | BIRD dev converted to DuckDB as a second, harder set | Done |
| 2 | Sampling harness, pass@k, bootstrap intervals, diversity; Kaggle run k = 16 for base, run2, grpo | Done for base, run2 and grpo; the effect of GRPO is sharpening only |
| 3 | Longer GRPO run with checkpoints on the Hub; reward and reward-gaming monitors | Done: 400 steps, checkpoints step-100 to step-400 (results in ../duckdb-text2sql) |
| 4 | pass@k across checkpoints; per question: newly solved, sharpened, lost; perturbed-database check for answers right by accident | In progress: steps 100 and 200 done, 300 and 400 left |
| 5-6 | The same on Qwen3.5-2B; effect of GRPO compared across sizes | Code done; runs planned |
| 7 | Write-up and release | Planned |

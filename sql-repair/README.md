# sql-repair

Can a 0.8B text-to-SQL model fix its own query when it sees what the database said about it?

The [duckdb-text2sql](../duckdb-text2sql/) model writes queries that fail with errors DuckDB explains well: an unknown column comes with the list of columns that do exist. This project runs the model's first query, gives it the error (or says the result was empty), lets it try again up to three times, and measures how many questions that fixes, how many it breaks, and what it costs against sampling several queries at once. The plan, the rules for what feedback the model may see, and when to stop are in [DESIGN.md](DESIGN.md).

## Summary

Spider-DuckDB validation, 895 questions, the same 0.8B model throughout:

- **Repair does not work.** Showing the model its error fixes 2 to 4 questions, all by accident.
- **Asking again does.** When the first query fails, ignoring the error and sampling one new query fixes 12 questions for the same number of generated tokens.
- **Sampling only after a failure is the best use of tokens.** Up to 8 samples with a majority vote, only for the 169 questions whose first query failed, gives 638 correct (71.3%) against 596 (66.6%). Voting on every question gives 637 for 2.6 times the generated tokens.
- **It holds on BIRD**, a harder set it was not tried on before: 5 samples after a failure raise 17.9% to 22.6%, in a test fixed before the samples existed.

## Repair from the error message

On Spider-DuckDB validation (895 questions), three rounds of repair change the score by 2 to 4 questions, and none of those is a real fix.

Continuing the conversation (`--style chat`):

| After round | Correct | Accuracy |
|---|---|---|
| 0 (first try) | 596 of 895 | 66.6% |
| 1 | 598 of 895 | 66.8% |
| 2 | 598 of 895 | 66.8% |
| 3 | 598 of 895 | 66.8% |

Fixed 2, broken 0; 169 questions got at least one repair round. Empty-result repairs: 41, of which 0 had an empty gold result.

| First try failed with | Questions | Fixed |
|---|---|---|
| `wrong_row_count` | 100 | 0 |
| `unknown_column` | 89 | 0 |
| `wrong_values` | 64 | 0 |
| `unknown_table` | 16 | 2 |
| `type_mismatch` | 10 | 0 |
| `group_by` | 7 | 0 |
| `wrong_columns` | 7 | 0 |
| `syntax` | 6 | 0 |

Per question: 292.1 prompt and 38.9 generated tokens (29.5 for the first try alone), 2.02 s on CPU.

Starting over with the last query and its error in one prompt (`--style single`):

| After round | Correct | Accuracy |
|---|---|---|
| 0 (first try) | 596 of 895 | 66.6% |
| 1 | 599 of 895 | 66.9% |
| 2 | 600 of 895 | 67.0% |
| 3 | 600 of 895 | 67.0% |

Fixed 4, broken 0; 169 questions got at least one repair round. Empty-result repairs: 41, of which 0 had an empty gold result.

| First try failed with | Questions | Fixed |
|---|---|---|
| `wrong_row_count` | 100 | 0 |
| `unknown_column` | 89 | 0 |
| `wrong_values` | 64 | 0 |
| `unknown_table` | 16 | 4 |
| `type_mismatch` | 10 | 0 |
| `group_by` | 7 | 0 |
| `wrong_columns` | 7 | 0 |
| `syntax` | 6 | 0 |

Per question: 284.7 prompt and 38.7 generated tokens (29.5 for the first try alone), 2.24 s on CPU.

- **The gains are accidents.** All the questions counted as fixed (2 in one style, 4 in the other) ask for a count whose right answer is 0. The last query is still wrong, with a join that matches nothing or a missing airline filter, and returns 0 too.
- **The model repeats itself.** 169 first tries failed with an error or returned no rows. In 159 of them (chat) and 162 (single) the loop stopped because the model wrote a query it had already tried, often word for word.
- **Naming the right column does not help.** None of the 89 unknown-column errors was fixed, though for 51 of them DuckDB's message listed candidate columns. Told that `country_name` does not exist and offered `Country`, the model writes `country_name` again.
- **Most other failures are silent.** The other 130 wrong first tries ran and returned rows, so there was no error to show.

A likely reason is that the model was fine-tuned only to turn a question into SQL and never saw a failed query with its error. That is not tested here. Both prompt styles are reported; neither was tuned on these questions.

## Sampling and voting

Sample up to 8 queries per question at temperature 1, drop those that fail or return nothing, and answer with the most common result. "Any correct" is what a perfect picker would get; gained, lost and p (exact McNemar) are against the single greedy answer.

| Samples | Vote correct | Any correct | Generated tokens | Gained / lost | p |
|---|---|---|---|---|---|
| 1 | 547 (61.1%) | 547 (61.1%) | 31.4 | 20 / 69 | 1.8e-07 |
| 2 | 592 (66.1%) | 621 (69.4%) | 61.2 | 34 / 38 | 0.72 |
| 3 | 613 (68.5%) | 643 (71.8%) | 91.1 | 42 / 25 | 0.05 |
| 4 | 619 (69.2%) | 655 (73.2%) | 122.4 | 47 / 24 | 0.0086 |
| 5 | 632 (70.6%) | 666 (74.4%) | 153.8 | 52 / 16 | 1.4e-05 |
| 6 | 630 (70.4%) | 679 (75.9%) | 185.1 | 52 / 18 | 5.8e-05 |
| 7 | 636 (71.1%) | 689 (77.0%) | 215.6 | 57 / 17 | 3.4e-06 |
| 8 | 637 (71.2%) | 692 (77.3%) | 246.1 | 58 / 17 | 2.2e-06 |

Keep the greedy answer when it returns rows, and sample only when it fails or comes back empty, the same trigger the repair loop uses:

| Samples after a failure | Correct | Generated tokens | Gained / lost |
|---|---|---|---|
| 1 | 608 (67.9%) | 38.5 | 12 / 0 |
| 2 | 618 (69.1%) | 46.6 | 22 / 0 |
| 3 | 624 (69.7%) | 54.4 | 28 / 0 |
| 4 | 629 (70.3%) | 62.7 | 33 / 0 |
| 5 | 632 (70.6%) | 70.8 | 36 / 0 |
| 6 | 635 (70.9%) | 79.3 | 39 / 0 |
| 7 | 638 (71.3%) | 87.2 | 42 / 0 |
| 8 | 638 (71.3%) | 95.3 | 42 / 0 |

- **Sampling cannot lose questions here.** All 169 first queries that failed or came back empty were wrong, so replacing them only helps.
- **One sample alone is worse than greedy** (61.1%); voting on every question needs about 3 samples to get ahead.
- **The gains are mostly real.** Of the 42 questions gained with 8 samples, 6 have a right answer of 0 or nothing and may be luck, like the repair fixes; with 1 sample, none of the 12 do. Counting only answers that also match on rl-study's altered databases, the gain is 40 questions with none lost. That check does not catch wrong queries that always return 0.
- **Agreement tells right from wrong.** With 5 samples after a failure, 70 of the 169 questions get an answer and 36 are right, so a retried answer is less reliable than a first query that returns rows (596 of 726). With 3 or more samples in agreement 11 of 11 are right; with fewer, 25 of 59.
- **Nothing gained on the hand-written set.** None of its 10 failed first queries is fixed with 5 samples, and 3 get a wrong answer.
- **The fallback was not planned.** The design compared repair with voting on every question; sampling only after a failure was tried after seeing those results, on the same questions. It has no tuned setting, so it was tested again on BIRD, below.

## Confirming the fallback on BIRD

BIRD-DuckDB dev with hints, 1,389 questions, run 2. The setting (5 samples) and the bar (at least 2 points) were written in [DESIGN.md](DESIGN.md) before the samples were drawn. The answers come from the original model on a GPU instead of the `Q8_0` GGUF, and generated tokens were not recorded.

| Samples after a failure | Correct | Gained / lost |
|---|---|---|
| 0 (first query only) | 249 (17.9%) | |
| 1 | 272 (19.6%) | 23 / 0 |
| 2 | 286 (20.6%) | 37 / 0 |
| 3 | 291 (21.0%) | 42 / 0 |
| 4 | 309 (22.2%) | 60 / 0 |
| **5 (planned)** | **314 (22.6%)** | **65 / 0** |
| 6 | 319 (23.0%) | 70 / 0 |
| 7 | 324 (23.3%) | 75 / 0 |
| 8 | 330 (23.8%) | 81 / 0 |

- **Confirmed:** 4.7 points with 5 samples, against 4.0 on Spider. Of the 65 questions gained, 60 also match on rl-study's altered databases, and none has 0 or nothing as its right answer.
- **The first query fails far more often:** on 809 questions (58.2%; 579 errors, 230 empty results) against 18.9% on Spider. None of the 809 was right, so again nothing could be lost.
- **Most retried answers are wrong.** 275 of the 809 get an answer and 65 of those are right (24%). A first query that returns rows is right on 249 of 580 (43%).
- **Agreement is not a safe signal here.** With 3 or more of 5 samples in agreement 5 of 12 are right, against 11 of 11 on Spider; with fewer, 60 of 263. Both counts of 3 or more are small, but agreement should not be read as "probably right" on hard questions.

## Running

The model is the duckdb-text2sql run 2 `Q8_0` GGUF ([bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf)), served on CPU by llama.cpp with the settings of the duckdb-text2sql baseline:

```bash
llama-server -m duckdb-text2sql-qwen3.5-0.8b-run2-Q8_0.gguf --port 8080 -c 8192 --jinja \
    --reasoning off -ngl 0 --device none
uv run python -m sql_repair.run --set handwritten            # 50 questions
uv run python -m sql_repair.run --set spider_val             # 895 questions, about 30 minutes on an Apple Silicon laptop
uv run python -m sql_repair.report results/repair_spider_val_<id>.jsonl
uv run python -m sql_repair.sampling --set spider_val --n 8  # about 1 hour 45 minutes
uv run python -m sql_repair.sampling --report results/vote_spider_val_<id>.jsonl \
    --greedy results/repair_spider_val_<id>.jsonl
```

The fallback can also be scored on answers that are already saved, without a model: greedy predictions from duckdb-text2sql and samples from `rl_study.sample`. Leave out `--samples` to see only how often it would trigger.

```bash
uv run python -m sql_repair.offline --set bird_hint --greedy bird_eval_<id>_predictions.jsonl \
    --samples samples_run2_<id>.jsonl --robust --out results/fallback_bird_hint_run2.json
```

Each question is one JSON line with every round's query, the feedback shown, and its score; `--resume FILE` continues an interrupted run.

## Tests

```bash
uv run pytest -q
```

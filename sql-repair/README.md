# sql-repair

Can a 0.8B text-to-SQL model fix its own query when it sees what the database said about it?

The [duckdb-text2sql](../duckdb-text2sql/) model writes queries that fail with errors DuckDB explains well: an unknown column comes with the list of columns that do exist. This project runs the model's first query, gives it the error (or says the result was empty), lets it try again up to three times, and measures how many questions that fixes, how many it breaks, and what it costs against sampling several queries at once. The plan, the rules for what feedback the model may see, and when to stop are in [DESIGN.md](DESIGN.md).

## Result: no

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

## Running

The model is the duckdb-text2sql run 2 `Q8_0` GGUF ([bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf)), served on CPU by llama.cpp with the settings of the duckdb-text2sql baseline:

```bash
llama-server -m duckdb-text2sql-qwen3.5-0.8b-run2-Q8_0.gguf --port 8080 -c 8192 --jinja \
    --reasoning off -ngl 0 --device none
uv run python -m sql_repair.run --set handwritten            # 50 questions
uv run python -m sql_repair.run --set spider_val             # 895 questions, about 30 minutes on an Apple Silicon laptop
uv run python -m sql_repair.report results/repair_spider_val_<id>.jsonl
```

Each question is one JSON line with every round's query, the feedback shown, and its score; `--resume FILE` continues an interrupted run.

## Tests

```bash
uv run pytest -q
```

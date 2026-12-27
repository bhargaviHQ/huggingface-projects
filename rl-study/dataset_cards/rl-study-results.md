---
license: cc-by-sa-4.0
language:
- en
task_categories:
- text-generation
tags:
- text-to-sql
- sql
- duckdb
- grpo
- reinforcement-learning
pretty_name: "rl-study: sampled SQL before and after GRPO"
configs:
- config_name: full
  data_files:
  - split: base
    path: samples/samples_base_*.jsonl
  - split: run2
    path: samples/samples_run2_*.jsonl
  - split: grpo
    path: samples/samples_grpo_*.jsonl
- config_name: checkpoints
  data_files:
  - split: step_100
    path: samples/samples_step-100_*.jsonl
  - split: step_200
    path: samples/samples_step-200_*.jsonl
  - split: step_300
    path: samples/samples_step-300_*.jsonl
  - split: step_400
    path: samples/samples_step-400_*.jsonl
---

# rl-study: sampled SQL before and after GRPO

16 SQL answers per question from small text-to-SQL models, each run on its database and scored. They were made to answer one question: does GRPO teach a small model queries it could not write before, or does it only make it more reliable at queries it could already write?

At 0.8B it only makes it more reliable. pass@1 rises, and pass@16 does not. The analysis, tables and code are in [rl-study](https://github.com/bhargaviHQ/huggingface-projects/tree/main/rl-study).

## Models

| Split | Model | Questions |
|---|---|---|
| `base` | Qwen3.5-0.8B, no fine-tuning | 2,284 |
| `run2` | [LoRA fine-tuning](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora) on Spider-DuckDB, tag `run2` | 2,284 |
| `grpo` | run2 continued with [GRPO](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo), v1.1 | 2,284 |
| `step_100` to `step_400` | checkpoints of a separate 400-step GRPO run from run2 | 600 each |

The questions are the 895 of [Spider-DuckDB](https://huggingface.co/datasets/bhargavis/spider-duckdb) validation and the 1,389 of [BIRD-DuckDB](https://huggingface.co/datasets/bhargavis/bird-duckdb) dev with hints. The checkpoints use a fixed subset of 300 from each.

Sampling: temperature 1.0, top-p 1.0, no top-k, at most 256 new tokens.

## Fields

| Field | Description |
|---|---|
| `model`, `label` | The model, and its short name |
| `set` | `spider_val` or `bird_hint` |
| `id`, `db`, `difficulty` | The question's id in its dataset, its database, and BIRD's difficulty label (`spider` for Spider) |
| `temperature` | Sampling temperature |
| `sqls` | The answers |
| `statuses` | For each answer: `correct`, `wrong_result`, `exec_error` or `no_sql` |
| `kinds` | For each answer, in more detail: for example `wrong_row_count`, `unknown_column` or `syntax` |
| `n`, `n_correct` | Number of answers, and how many are correct |
| `distinct_sql`, `distinct_results` | Number of different queries, and of different results |

Questions and reference queries are not repeated here; join on `id` with the two datasets above. The `.json` file next to each `.jsonl` has the settings of the run and its summary.

## Limits

- Correct means that the answer returns the rows of the reference query on the question's database. An answer can do that by accident; in `base`, `run2` and `grpo` this is 1% to 5% of correct answers.
- One GRPO run of each length, at one model size.
- Many answers are wrong, and some do not run. This is a record of what models wrote, not a training set of good SQL.
- A few answers contain text that looks like an email address. The models wrote it as a value in a query.

## License

CC BY-SA 4.0, like Spider and BIRD, on which the questions are based.

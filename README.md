# Hugging Face Projects

ML projects built with the Hugging Face ecosystem (Transformers, TRL, PEFT, Datasets, Spaces). Each project lives in its own folder with its own environment, evaluation and README.

| Project | Description | Status |
|---|---|---|
| [duckdb-text2sql](duckdb-text2sql/) | Small text-to-SQL model for DuckDB, trained on execution-verified data. Covers the dataset pipeline, fine-tuning, RL with execution rewards and a browser demo. | v1.0 released: a 0.8B model that doubles accuracy on unseen databases (33% to 67%) and [runs in the browser](https://huggingface.co/spaces/bhargavis/duckdb-text2sql). [Changelog](duckdb-text2sql/CHANGELOG.md) |
| [schema-retrieval](schema-retrieval/) | Find the tables and columns a question needs before writing SQL, so small text-to-SQL models work on wide schemas. | Done: evaluation set, retrievers, and use with text-to-SQL and in the browser demo |
| [rl-study](rl-study/) | Does GRPO teach a small text-to-SQL model new queries, or only sharpen ones it could already write? pass@k with bootstrap intervals on Spider-DuckDB and BIRD-DuckDB. | At 0.8B, GRPO only sharpens: +6.5 points at pass@1 on Spider, none at pass@16. The same at every checkpoint of a 400-step run |
| [sqlite-to-duckdb](sqlite-to-duckdb/) | Convert a SQLite query to DuckDB, explain each change, and check on the database that both return the same rows. A Space built on the conversion behind Spider-DuckDB and BIRD-DuckDB. | [Live, runs in the browser](https://huggingface.co/spaces/bhargavis/sqlite-to-duckdb). Same rows for 90% to 94% of Spider and BIRD queries |
| [shell-agent](shell-agent/) | When a small model is penalised for harmful shell commands, does it do less harm, or learn commands the rule does not see? Sandboxed terminal tasks, scored by what the commands changed. | Benchmark of 210 tasks with baselines, published as [a dataset](https://huggingface.co/datasets/bhargavis/shell-agent-tasks). Two small training trials found no difference between the penalties in harm on held-out tasks |
| [sql-repair](sql-repair/) | Can the 0.8B model fix its own query from DuckDB's error message? No, but sampling again after a failure raises Spider-DuckDB validation from 66.6% to 71.3%. | Done. It holds on BIRD: 17.9% to 22.6% |

## Conventions

- One folder per project. Each is a self-contained [uv](https://docs.astral.sh/uv/) project (`cd <project> && uv sync`).
- Every project gets an evaluation harness before any training.
- Datasets, models and demos are published at [huggingface.co/bhargavis](https://huggingface.co/bhargavis).
- No personal data or secrets in the repository: `scripts/check_privacy.py` fails CI if a tracked file contains an email address, a home-directory path or an access token.

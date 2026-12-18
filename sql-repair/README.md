# sql-repair

Can a 0.8B text-to-SQL model fix its own query when it sees what the database said about it?

The [duckdb-text2sql](../duckdb-text2sql/) model writes queries that fail with errors DuckDB explains well: an unknown column comes with the list of columns that do exist. This project runs the model's first query, gives it the error (or says the result was empty), lets it try again up to three times, and measures how many questions that fixes, how many it breaks, and what it costs against sampling several queries at once. The plan, the rules for what feedback the model may see, and when to stop are in [DESIGN.md](DESIGN.md).

Status: design and scaffold; no results yet.

## Running

The model is the duckdb-text2sql run 2 `Q8_0` GGUF ([bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf)), served on CPU by llama.cpp with the settings of the duckdb-text2sql baseline:

```bash
llama-server -m duckdb-text2sql-qwen3.5-0.8b-run2-Q8_0.gguf --port 8080 -c 8192 --jinja \
    --reasoning off -ngl 0 --device none
uv run python -m sql_repair.run --set handwritten            # 50 questions
uv run python -m sql_repair.run --set spider_val             # 895 questions
uv run python -m sql_repair.report results/repair_spider_val_<id>.jsonl
```

Each question is one JSON line with every round's query, the feedback shown, and its score; `--resume FILE` continues an interrupted run.

## Tests

```bash
uv run pytest -q
```

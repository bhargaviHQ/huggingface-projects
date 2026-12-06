---
title: DuckDB text-to-SQL
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Qwen3.5-0.8B fine-tuned to write DuckDB SQL, on CPU
models:
- bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf
datasets:
- bhargavis/spider-duckdb
- bhargavis/duckdb-text2sql-synth
---

# DuckDB text-to-SQL

Ask a question about one of four example databases (ecommerce, flights, hr, web). A 0.8B model writes a DuckDB query, and the query runs on the database so you see both the SQL and its result.

- Model: Qwen3.5-0.8B with a LoRA adapter trained on execution-verified examples, merged and quantized to Q8_0 GGUF, served by llama.cpp on the Space's CPU.
- On the 50 hand-written evaluation questions behind these databases it gets 60% right (the base model gets 30%). The examples in the app are questions it answers correctly; plenty of others it does not.
- The SQL runs read-only: a single SELECT statement, no file or network access, 5 second limit, at most 100 rows shown.

The databases are generated from a fixed seed at startup, so they match the ones used for the results. Code, data and results: [duckdb-text2sql](https://github.com/bhargaviHQ/huggingface-projects/tree/main/duckdb-text2sql). The app's logic is in `src/text2sql/demo.py` there, with tests.

---
title: DuckDB text-to-SQL
colorFrom: yellow
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: A 0.8B model writes DuckDB SQL, all in your browser
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
models:
- bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf
datasets:
- bhargavis/spider-duckdb
- bhargavis/duckdb-text2sql-synth
---

# DuckDB text-to-SQL

Ask a question about one of four example databases (ecommerce, flights, hr, web). A 0.8B model writes a DuckDB query and the query runs on the database, so you see both the SQL and its result. Nothing runs on a server: the model runs in your browser with [wllama](https://github.com/ngxson/wllama) (llama.cpp compiled to WebAssembly) and the query with [DuckDB-Wasm](https://github.com/duckdb/duckdb-wasm).

- Model: Qwen3.5-0.8B with a LoRA adapter trained on execution-verified examples, merged and quantized to Q8_0 ([bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf)). The first visit downloads it (812 MB); the browser caches it after that.
- On the 50 hand-written evaluation questions behind these databases it gets 60% right (the base model gets 30%). The examples in the app are questions it answers correctly; plenty of others it does not.
- You can also load your own CSV, Parquet or JSON files (one table per file) and ask about them. DuckDB reads them inside the page; they are never uploaded. The model was not trained on your data, so expect more mistakes than on the examples.
- With more than 5 of your tables, only the 5 that best match the question go into the prompt (word match on table and column names, plus the tables they link to through key columns); the page shows which. On merged 40-table test schemas this got 61.5% of questions right, against 54.0% with all tables in the prompt. A checkbox turns it off.
- If the first query fails or returns no rows, the model writes up to 5 more and the page shows the result most of them agree on, and how many agreed. On 895 Spider validation questions this raised the share answered correctly from 66.6% to 70.6%. On BIRD, which is harder, it went from 17.9% to 22.6%. The page always says to check the SQL of such an answer. With 3 or more queries in agreement 11 of 11 were right on Spider but 5 of 12 on BIRD; with fewer, 25 of 59 and 60 of 263 ([sql-repair](../../sql-repair/)).
- The generated SQL can be edited and run again.
- Only a single SELECT statement is run, with a 10 second limit and at most 100 rows shown. Queries cannot read files.
- The model stays in your browser's storage after the first visit; the button at the bottom of the page removes it.

Code, data and results: [duckdb-text2sql](https://github.com/bhargaviHQ/huggingface-projects/tree/main/duckdb-text2sql). This Space is the `web/` folder there; `data/` is built by `python -m text2sql.web_demo web/data`.

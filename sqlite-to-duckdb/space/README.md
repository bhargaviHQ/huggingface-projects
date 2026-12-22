---
title: SQLite to DuckDB
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Convert SQLite queries to DuckDB and check the rows match
datasets:
- bhargavis/spider-duckdb
---

# SQLite to DuckDB

Paste a SQLite query and get the DuckDB version, with the reason for every change beyond syntax: LIKE that ignores case, double-quoted strings, columns selected without being grouped, and SQLite's conversions between text and numbers. With the schema (`CREATE TABLE` statements) it can make the changes that need column types; with the SQLite database it runs both queries and says whether they return the same rows.

- The conversion is the one that built the [Spider-DuckDB](https://huggingface.co/datasets/bhargavis/spider-duckdb) and BIRD-DuckDB datasets: sqlglot's transpiler plus rewrites for SQLite behaviour DuckDB does not share.
- Measured on all 9,568 Spider and BIRD queries, it returns the same rows for 88% to 93% of them, cannot tell for most of the rest (no rows, or a LIMIT through tied rows), and is clearly wrong for about 2%. The causes are listed in the project README.
- Uploads: at most 50 MB, opened read-only; queries run with a 10 second limit and no file or network access. The DuckDB copy is deleted after each request and the upload within 10 minutes.

Code and results: [sqlite-to-duckdb](https://github.com/bhargaviHQ/huggingface-projects/tree/main/sqlite-to-duckdb).

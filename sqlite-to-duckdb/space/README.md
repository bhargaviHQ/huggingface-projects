---
title: SQLite to DuckDB
colorFrom: yellow
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Convert SQLite queries to DuckDB and check the rows match
datasets:
- bhargavis/spider-duckdb
---

# SQLite to DuckDB

Paste a SQLite query and get the DuckDB version, with the reason for every change beyond syntax: LIKE that ignores case, double-quoted strings, columns selected without being grouped, comparisons of text with numbers, and SQLite's conversions between text and numbers. With the schema (`CREATE TABLE` statements) it can make the changes that need column types; with the SQLite database it runs both queries and says whether they return the same rows.

- The conversion is the one that built the [Spider-DuckDB](https://huggingface.co/datasets/bhargavis/spider-duckdb) and BIRD-DuckDB datasets: sqlglot's transpiler plus rewrites for SQLite behaviour DuckDB does not share.
- Measured on all 9,568 Spider and BIRD queries, it returns the same rows for 90% to 94% of them, cannot tell for most of the rest (no rows, or a LIMIT through tied rows), and is clearly wrong for about 0.4%. The causes are listed in the project README.
- Everything runs in your browser: Python and DuckDB compiled to WebAssembly ([Pyodide](https://pyodide.org)). The query and the database are not uploaded. The first visit downloads about 21 MB, and the first database another 17 MB; the browser caches both.
- Databases: at most 50 MB. A query that takes longer than 60 seconds is stopped.
- The counts above were measured with DuckDB 2.0 on a laptop; the page runs DuckDB 1.5, the version Pyodide has. On the 972 Spider dev queries whose database is under 50 MB, 970 got the same verdict in Pyodide; the other two differ only in the order of tied rows.

Code and results: [sqlite-to-duckdb](https://github.com/bhargaviHQ/huggingface-projects/tree/main/sqlite-to-duckdb).

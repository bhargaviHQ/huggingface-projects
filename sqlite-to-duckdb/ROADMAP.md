# Roadmap

Goal: a Hugging Face Space that converts a SQLite query to DuckDB, explains every change it made, and, given the database, runs both queries and says whether they return the same rows.

It reuses the conversion that built Spider-DuckDB and BIRD-DuckDB (`../duckdb-text2sql`, `text2sql.spider`). There, the plain sqlglot transpile plus four rewrites gave the same result as SQLite for 7,090 of 8,034 Spider queries and 1,389 of 1,534 BIRD queries; of the rest, some could not be judged (441 Spider, 50 BIRD: empty results, ties cut by LIMIT, gold queries that fail in SQLite, duplicates) and the others returned different rows or failed in DuckDB: 503 Spider and 95 BIRD queries, the cases this tool has to explain or flag. Those numbers come from the dataset builds' `report.json` and are the starting claim, to be measured again on the converter itself (step 3).

No model and no server: the Space is a static page that runs the Python code in the visitor's browser with Pyodide. (It was first written with Gradio, but Gradio Spaces now need a paid Hugging Face plan.)

## What a user gets

- Input: a SQLite `SELECT` query. Optional: the schema as `CREATE TABLE` statements (enables the rewrites that need column names and types), or a SQLite database file up to 50 MB (enables verification).
- Output: the DuckDB query; a list of the rewrites applied, each with a one-line reason and the part of the query it changed; with a database, the first rows from SQLite and from DuckDB and a verdict: same rows, different rows (with the first difference), or an error on either side.
- What it refuses or flags: anything other than one `SELECT`; a `LIMIT` that cuts through tied rows (the answer then depends on tie-breaking, which differs between the engines); features it knows it does not convert (step 3 lists them).

## Step 1: conversion API (done)

- [x] `convert(sql, schema=None)` returning the DuckDB query, the rewrites applied and why, built on `text2sql.spider.transpile_with_fixes` (plain without a schema; typed with `text_numbers` with one; qualified on request, which types columns written without their table)
- [x] Schema from `CREATE TABLE` text: parsed with SQLite itself into an empty in-memory database, so the types are SQLite's own
- [x] Explanations for each rewrite: double_quoted_string, like_to_ilike, grouped_column, text_to_number, number_to_text
- [x] Tests from real Spider and BIRD queries that needed each rewrite

## Step 2: verification against a database (done)

- [x] Uploaded SQLite file: opened read-only, copied to DuckDB (`copy_sqlite_to_duckdb`) in a folder the caller gives; the app (step 4) keeps it in the page's memory only
- [x] Both queries run with a timeout, a row cap and DuckDB's sandbox (`text2sql.compare.run_query`); results compared with the same rules as the datasets (`results_match`), including the tie check
- [x] Try plain, typed and qualified in turn until one returns SQLite's rows, as the dataset build does; report which one matched
- [x] SQLite side read-only in defensive mode with untrusted schema off; files checked for SQLite's header and the 50 MB cap; views are not copied, so queries on them fail in DuckDB

## Step 3: known limits, measured (done)

- [x] Run the converter on every Spider and BIRD query and count outcomes by reason; README table generated from that run, never typed by hand
- [x] List the SQLite features it does not convert, each with an example (README, What it gets wrong)
- [x] Fix the most common causes in text2sql's conversion: bare columns without GROUP BY, text compared with a number, SQLite's reading of text as a number, and NOT LIKE losing its NOT (183 wrong queries down to 99)
- [x] Bare columns with a GROUP BY: one row per group (99 wrong queries down to 67)
- [x] Blank text that the database copy turns into NULL: recognised and explained (67 down to 35)
- [x] `julianday` and `datetime` without modifiers (35 down to 30)
- [x] Integer division and casts without an error but with another number, date modifiers, `total`, `FILTER` (30 down to 28)

## Step 4: the Space (done)

- [x] Static page in `space/`: query box, optional schema or file, examples from step 1, result panels; `web_build` packs the Python code for it
- [x] Space card (title, short description, license, links to the two datasets)
- [x] CI runs the page's examples in Pyodide under Node (`space/check.mjs`)
- [x] CI workflow for this project's tests
- [x] README: what it does, how to run it locally, the limits table
- [x] On the Hub: [bhargavis/sqlite-to-duckdb](https://huggingface.co/spaces/bhargavis/sqlite-to-duckdb)
- [x] Column names in the result tables, each engine's own

## Not planned

- Converting DDL (`CREATE TABLE`, indexes, triggers) or `INSERT`/`UPDATE`: queries only.
- Other source dialects.
- Storing databases or queries: they never leave the visitor's browser.

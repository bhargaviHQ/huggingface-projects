# sqlite-to-duckdb

**Try it:** [the app runs in your browser](https://huggingface.co/spaces/bhargavis/sqlite-to-duckdb).

Converts a SQLite query to DuckDB, explains each change it makes, and, given the database, checks that both return the same rows. It reuses the conversion that built the [Spider-DuckDB](https://huggingface.co/datasets/bhargavis/spider-duckdb) and BIRD-DuckDB datasets in [`../duckdb-text2sql`](../duckdb-text2sql). The app in [`space/`](space/) is a static page that runs this Python code in the visitor's browser with [Pyodide](https://pyodide.org), so queries and databases are never uploaded; its logic is `src/sqlite_to_duckdb/demo.py`, with tests. See [ROADMAP.md](ROADMAP.md) for what is left.

```bash
uv run pytest -q                                              # tests
uv run python -m sqlite_to_duckdb.web_build                   # the page's Python code, into space/data/
python3 -m http.server -d space 8000                          # the app on http://localhost:8000
```

`space/check.mjs` runs the page's examples in Pyodide under Node, as CI does. Python has no threads in a browser, so DuckDB's query timeout does not work there; the page stops the worker after 60 seconds instead.

To update the hosted app, build the page's Python code, then upload the folder:

```bash
uv run python -m sqlite_to_duckdb.web_build
hf upload bhargavis/sqlite-to-duckdb space . --type space --exclude "__pycache__/*"
```

## How often it works

`python -m sqlite_to_duckdb.measure` runs the converter, as the Space will, on every Spider (train and dev) and BIRD (dev) query against the real databases, and `python -m sqlite_to_duckdb.report` makes these tables from the result (about 4 minutes on a laptop). The DuckDB copies of the databases are the ones the dataset builds in `../duckdb-text2sql` made.

| Outcome | spider_train | spider_dev | bird_dev |
|---|---:|---:|---:|
| Same rows | 6,375 (91.1%) | 929 (89.8%) | 1,446 (94.3%) |
| Both empty (cannot tell) | 254 (3.6%) | 49 (4.7%) | 0 (0.0%) |
| LIMIT through ties (cannot tell) | 258 (3.7%) | 50 (4.8%) | 67 (4.4%) |
| Same rows, ties in another order | 62 (0.9%) | 4 (0.4%) | 7 (0.5%) |
| Same rows once blank text is read as missing | 32 (0.5%) | 0 (0.0%) | 0 (0.0%) |
| Different rows | 13 (0.2%) | 2 (0.2%) | 6 (0.4%) |
| Fails in DuckDB | 3 (0.0%) | 0 (0.0%) | 4 (0.3%) |
| Fails in SQLite | 3 (0.0%) | 0 (0.0%) | 2 (0.1%) |
| Over 100,000 rows | 0 (0.0%) | 0 (0.0%) | 2 (0.1%) |
| Queries | 7,000 | 1,034 | 1,534 |

"Cannot tell" means the data cannot show whether the conversion is right: both sides return no rows, or a `LIMIT` cuts through rows that tie on the `ORDER BY`, so each engine may keep different ones. "Ties in another order" are the same rows where rows that tie on the `ORDER BY` come back in another order; neither engine promises an order for them.

## What it gets wrong

The queries with different rows or a DuckDB error, by cause (from the error message, or from how the rows differ):

| Cause | spider_train | spider_dev | bird_dev | All |
|---|---:|---:|---:|---:|
| Different rows | 4 | 2 | 5 | 11 |
| Different rows: another row of the group picked (SQL does not say which) | 8 | 0 | 1 | 9 |
| Other DuckDB errors | 2 | 0 | 0 | 2 |
| Subquery returns several rows where SQLite takes the first | 0 | 0 | 1 | 1 |
| Text compared with a number (IN, JOIN or comparison) | 0 | 0 | 1 | 1 |
| Text that is not a number used as one | 0 | 0 | 1 | 1 |
| Function DuckDB does not have | 0 | 0 | 1 | 1 |
| Column neither grouped nor aggregated | 1 | 0 | 0 | 1 |
| Different rows: floating-point sums differ in the last digits | 1 | 0 | 0 | 1 |

- **Another row of the group** (`SELECT id, name, count(*) FROM team GROUP BY id`, with several names per id): SQLite returns one row per group and does not say which name it takes. The converter uses `FIRST`, or `ARG_MAX_NULL` / `ARG_MIN_NULL` next to a single `max` / `min`, where SQLite does say.
- **`SELECT *` with a `GROUP BY`**: not converted.
- **Some date modifiers**: `'localtime'`, `'weekday 0'` and fractions such as `'+1.5 days'` are not converted. Whole steps such as `'+1 day'` and `'start of month'` are.
- **Without a schema**, types are not known: `n / 2` on integers gives a decimal in DuckDB, and `CAST(x AS INTEGER)` rounds.
- **Values from JSON** come back as text: `json_extract('{"a": 1}', '$.a')` is `'1'` and not 1.
- **`typeof`, `quote`, `rowid` and `%` on decimals** give another result or fail: DuckDB names its types differently, has no `quote`, counts rows from 0, and keeps the decimals.
- **Subqueries that return several rows** where SQLite quietly takes the first.
- **Blank text** has its own row in the first table. SQLite counts `''` in a number column as 0 in averages and as larger than any number; the database copy stores it as NULL. The query is converted correctly, so these are not counted as wrong.

A few BIRD queries take about 10 seconds in SQLite, the limit, so one or two can move between "Fails in SQLite" and another row from run to run.

## What the fixes changed

Each fix measured on the same 9,568 queries, counting different rows and DuckDB errors:

| After | Wrong |
|---|---:|
| The dataset conversion | 183 |
| `NOT LIKE` keeps its `NOT` (it was dropped, so the query returned the opposite rows) | 176 |
| Columns next to an aggregate without `GROUP BY`: `ARG_MAX_NULL`, `ARG_MIN_NULL` or `ANY_VALUE` | 151 |
| Casts where text is compared with a number (`=`, `JOIN`, `IN`) | 115 |
| Text read as the number it starts with, or 0 | 99 |
| Columns not in `GROUP BY`: one row per group, with `FIRST`, `ARG_MAX_NULL` or `ARG_MIN_NULL` | 67 |
| Blank text in number columns recognised as the cause (the queries did not change) | 35 |
| `julianday` and `datetime` | 30 |
| Casts, dates with modifiers, `total`, comparisons used as numbers, `FILTER`, and types for columns without a table | 28 |

In the last row two more queries return the same rows, and a third no longer fails, but its LIMIT cuts through ties, so it cannot be checked. The count fell by two and not three, because one query that SQLite did not finish in time before did so in this run and is counted now. These five problems came from comparing both engines on 130 short queries, and most of them do not occur in Spider or BIRD.

A second comparison, on 195 short queries on 2026-12-29, led to these fixes: `LIKE` and `GLOB` on a number column, dates stored as seconds since 1970 (`'unixepoch'`), `unixepoch()` and `strftime('%s')`, casts of constants such as `CAST(3.9 AS INTEGER)`, and comparisons in the result, such as `SELECT age > 30`, which are 0 or 1 in SQLite. Of the 195 queries, 180 now return the same rows, up from 163. None of the fixes changes a Spider or BIRD query, so the tables above stay the same.

The rewrites after `NOT LIKE` are off in the dataset builds (`later_fixes` in `text2sql.spider.transpile_with_fixes`), so rebuilding Spider-DuckDB and BIRD-DuckDB does not change their queries.

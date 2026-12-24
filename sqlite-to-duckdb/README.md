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
| Same rows | 6,344 (90.6%) | 923 (89.3%) | 1,438 (93.7%) |
| Both empty (cannot tell) | 254 (3.6%) | 49 (4.7%) | 0 (0.0%) |
| LIMIT through ties (cannot tell) | 266 (3.8%) | 50 (4.8%) | 67 (4.4%) |
| Same rows, ties in another order | 60 (0.9%) | 4 (0.4%) | 6 (0.4%) |
| Different rows | 67 (1.0%) | 8 (0.8%) | 6 (0.4%) |
| Fails in DuckDB | 6 (0.1%) | 0 (0.0%) | 12 (0.8%) |
| Fails in SQLite | 3 (0.0%) | 0 (0.0%) | 3 (0.2%) |
| Over 100,000 rows | 0 (0.0%) | 0 (0.0%) | 2 (0.1%) |
| Queries | 7,000 | 1,034 | 1,534 |

"Cannot tell" means the data cannot show whether the conversion is right: both sides return no rows, or a `LIMIT` cuts through rows that tie on the `ORDER BY`, so each engine may keep different ones. "Ties in another order" are the same rows where rows that tie on the `ORDER BY` come back in another order; neither engine promises an order for them.

## What it gets wrong

The queries with different rows or a DuckDB error, by cause (from the error message, or from how the rows differ):

| Cause | spider_train | spider_dev | bird_dev | All |
|---|---:|---:|---:|---:|
| Different rows | 32 | 2 | 5 | 39 |
| Different rows: column added to GROUP BY (SQLite returns one row per group) | 30 | 6 | 1 | 37 |
| Function DuckDB does not have | 0 | 0 | 6 | 6 |
| Different rows: blank text became NULL in the database copy (not the query) | 4 | 0 | 0 | 4 |
| Column neither grouped nor aggregated | 4 | 0 | 0 | 4 |
| Text that is not a number used as one | 0 | 0 | 3 | 3 |
| Other DuckDB errors | 2 | 0 | 1 | 3 |
| Subquery returns several rows where SQLite takes the first | 0 | 0 | 1 | 1 |
| Text compared with a number (IN, JOIN or comparison) | 0 | 0 | 1 | 1 |
| Different rows: floating-point sums differ in the last digits | 1 | 0 | 0 | 1 |

- **Another row of the group** (`SELECT id, name, count(*) FROM team GROUP BY id`, with several names per id): SQLite returns one row per group and does not say which name it takes. The converter uses `FIRST`, or `ARG_MAX_NULL` / `ARG_MIN_NULL` next to a single `max` / `min`, where SQLite does say. The numbers in the table are from before this rewrite, when the column was added to `GROUP BY`.
- **`SELECT *` with a `GROUP BY`**: not converted.
- **Functions DuckDB does not have**: `julianday` and `datetime`, used in BIRD date arithmetic.
- **`CAST` of text that is not a number**: SQLite's `CAST('1:' AS INTEGER)` is 1; DuckDB fails.
- **Subqueries that return several rows** where SQLite quietly takes the first.
- **Blank text**: the database copy turns blank text into NULL in a column whose other values are numbers, so `weight < 220` loses the players whose weight is `''`. This is the copy, not the query. The table finds it only when the first differing row shows it; by hand, another 28 of the 39 queries under "Different rows" are the same problem (`bike_1`, `baseball_1` and the hotels in `cre_Theme_park`).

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

The last three are off in the dataset builds (`later_fixes` in `text2sql.spider.transpile_with_fixes`), so rebuilding Spider-DuckDB and BIRD-DuckDB does not change their queries.

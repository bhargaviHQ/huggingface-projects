# sqlite-to-duckdb

Converts a SQLite query to DuckDB, explains each change it makes, and, given the database, checks that both return the same rows. It reuses the conversion that built the [Spider-DuckDB](https://huggingface.co/datasets/bhargavis/spider-duckdb) and BIRD-DuckDB datasets in [`../duckdb-text2sql`](../duckdb-text2sql). The app in [`space/`](space/) is a static page that runs this Python code in the visitor's browser with [Pyodide](https://pyodide.org), so queries and databases are never uploaded; its logic is `src/sqlite_to_duckdb/demo.py`, with tests. See [ROADMAP.md](ROADMAP.md) for what is left.

```bash
uv run pytest -q                                              # tests
uv run python -m sqlite_to_duckdb.web_build                   # the page's Python code, into space/data/
python3 -m http.server -d space 8000                          # the app on http://localhost:8000
```

`space/check.mjs` runs the page's examples in Pyodide under Node, as CI does. Python has no threads in a browser, so DuckDB's query timeout does not work there; the page stops the worker after 60 seconds instead.

## How often it works

`python -m sqlite_to_duckdb.measure` runs the converter, as the Space will, on every Spider (train and dev) and BIRD (dev) query against the real databases, and `python -m sqlite_to_duckdb.report` makes these tables from the result (about 4 minutes on a laptop). The DuckDB copies of the databases are the ones the dataset builds in `../duckdb-text2sql` made.

| Outcome | spider_train | spider_dev | bird_dev |
|---|---:|---:|---:|
| Same rows | 6,297 (90.0%) | 907 (87.7%) | 1,427 (93.0%) |
| Both empty (cannot tell) | 245 (3.5%) | 49 (4.7%) | 0 (0.0%) |
| LIMIT through ties (cannot tell) | 268 (3.8%) | 50 (4.8%) | 67 (4.4%) |
| Same rows, ties in another order | 58 (0.8%) | 4 (0.4%) | 6 (0.4%) |
| Different rows | 75 (1.1%) | 14 (1.4%) | 10 (0.7%) |
| Fails in DuckDB | 54 (0.8%) | 10 (1.0%) | 20 (1.3%) |
| Fails in SQLite | 3 (0.0%) | 0 (0.0%) | 2 (0.1%) |
| Over 100,000 rows | 0 (0.0%) | 0 (0.0%) | 2 (0.1%) |
| Queries | 7,000 | 1,034 | 1,534 |

"Cannot tell" means the data cannot show whether the conversion is right: both sides return no rows, or a `LIMIT` cuts through rows that tie on the `ORDER BY`, so each engine may keep different ones. "Ties in another order" are the same rows where rows that tie on the `ORDER BY` come back in another order; neither engine promises an order for them.

## What it gets wrong

The queries with different rows or a DuckDB error, by cause (from the error message, or from how the rows differ):

| Cause | spider_train | spider_dev | bird_dev | All |
|---|---:|---:|---:|---:|
| Different rows | 60 | 8 | 7 | 75 |
| Selected column neither grouped nor aggregated (no GROUP BY) | 18 | 3 | 7 | 28 |
| Text compared with a number (IN, JOIN or comparison) | 16 | 5 | 2 | 23 |
| Different rows: text read as a number (SQLite takes leading digits, other text is 0) | 10 | 6 | 3 | 19 |
| Text that is not a number used as one | 16 | 0 | 3 | 19 |
| Function DuckDB does not have | 0 | 0 | 6 | 6 |
| Different rows: blank text became NULL in the database copy (not the query) | 4 | 0 | 0 | 4 |
| Text column in AVG, SUM or arithmetic | 2 | 2 | 0 | 4 |
| Other DuckDB errors | 2 | 0 | 1 | 3 |
| Subquery returns several rows where SQLite takes the first | 0 | 0 | 1 | 1 |
| Different rows: floating-point sums differ in the last digits | 1 | 0 | 0 | 1 |

- **Column neither grouped nor aggregated without GROUP BY** (`SELECT max(capacity), average FROM stadium`): SQLite picks a value from some row; DuckDB refuses. The converter only fixes this when there is a GROUP BY.
- **Text compared with a number** (`track_id NOT IN (SELECT track_id FROM race)`, where one side is stored as text): SQLite converts; DuckDB asks for a cast.
- **Text read as a number**: SQLite reads `'1988-05-01'` as 1988 and `'NA'` as 0 in arithmetic and AVG. The converter's `TRY_CAST(... AS DOUBLE)` gives NULL for both, so `avg(mpg)` over a column with `'NA'` values comes out 29.29 in DuckDB and 28.86 in SQLite.
- **Text that is not a number used as one** (`department_id = "null"` on a number column): SQLite compares them as they are; DuckDB tries to convert `'null'` to a number and fails.
- **Functions DuckDB does not have**: `julianday` and `datetime`, used in BIRD date arithmetic.
- **Subqueries that return several rows** where SQLite quietly takes the first.
- Not the query: 4 Spider queries differ because the database copy turned blank text into NULL in a column whose other values are numbers.

The 75 other queries with different rows have no common cause found so far.


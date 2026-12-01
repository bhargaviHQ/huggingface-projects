---
license: mit
language:
- en
task_categories:
- text-generation
- table-question-answering
tags:
- text-to-sql
- sql
- duckdb
- synthetic
pretty_name: DuckDB Text-to-SQL (synthetic)
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: validation
    path: data/validation.parquet
---

# DuckDB Text-to-SQL (synthetic)

Question and SQL pairs that use features **specific to DuckDB**: `LIST` and `STRUCT` columns, lambdas, `unnest`, `QUALIFY`, `arg_max`, `FILTER`, `GROUP BY ALL`, `EXCLUDE` and date functions. Every example is **verified by execution** against a second, independently written query.

- {train_verified} train examples (from {train_total} candidates) over 3 databases: `music`, `recipes`, `iot`
- {validation_verified} validation examples (from {validation_total} candidates) over a held-out database: `repos`
- All 4 databases included as DuckDB files (`databases.zip`)

Built by the pipeline in [bhargaviHQ/huggingface-projects](https://github.com/bhargaviHQ/huggingface-projects/tree/main/duckdb-text2sql) to complement [bhargavis/spider-duckdb](https://huggingface.co/datasets/bhargavis/spider-duckdb), whose questions come from SQLite-era Spider and never touch these features.

## Why

Small text-to-SQL models mostly learn from Spider-style data: flat tables and portable SQL. DuckDB users often query nested data (a `tags` list, an `address` struct, a list of structs) and use shorthand such as `QUALIFY` or `GROUP BY ALL`. A model that has never seen these writes long workarounds or SQL that does not run. This dataset is small on purpose: it is mixed into fine-tuning with upsampling, next to the much larger Spider-DuckDB.

## How it was built

1. **Databases.** Four databases are generated with a fixed random seed, so they can be rebuilt exactly:
   - `music`: artists (`genres VARCHAR[]`), tracks (`tags VARCHAR[]`), listeners, plays (6,000 rows with timestamps)
   - `recipes`: recipes (`tags VARCHAR[]`, `ingredients STRUCT(name, grams)[]`, `nutrition STRUCT(calories, protein_g, fat_g)`), reviews
   - `iot`: devices (`location STRUCT(site, floor)`, `sensors VARCHAR[]`), readings (10,080 rows), alerts (`codes VARCHAR[]`, nullable `resolved_at`)
   - `repos`: repos (`owner STRUCT(login, kind)`, `topics VARCHAR[]`), commits (`files_changed VARCHAR[]`), issues (`labels VARCHAR[]`, nullable `closed_at`)
2. **Templates.** Each template family (for example "rows whose list contains a value" or "latest row per group") is applied to every table and column that fits it. Slot values, such as the tag in "tagged 'jazz'", are sampled from values actually present in the data. Each family has a few question phrasings.
3. **Two queries per example.** Each template writes the target query, which uses the DuckDB feature, and a check query that answers the same question another way, usually in plain SQL. For example, `QUALIFY row_number() ... = 1` is checked against a join on `max()`.
4. **Verify by execution.** An example is kept only if both queries run, the result is not empty, the result is not trivial (a single row of 0 or NULL), and the two results match. Results are compared without regard to column order, with numbers rounded to 2 decimal places, and row order is compared only when the question asks for an order.
5. **Ties are rejected.** For "the top one" questions the check query uses `rank()` and returns every tied row. When several rows tie, the results differ and the example is dropped, because the question has no single right answer.
6. **Deduplicate** by SQL and by question within each split.

The `repos` database is used only for validation, so the validation split measures whether the features transfer to a schema the model has not seen. The databases are separate from the hand-written evaluation set in the repository.

## Statistics

{stats_table}

Examples per DuckDB feature (an example can use several):

{feature_table}

## Fields

| Field | Description |
|---|---|
| `id` | `duckdb_{split}_{index}` |
| `db_id` | Database name; the DuckDB file is `databases/{db_id}.duckdb` |
| `question` | Natural-language question |
| `sql` | Verified DuckDB query that uses the feature |
| `schema` | `CREATE TABLE` statements for the database, as DuckDB reports them |
| `ordered` | Whether row order is part of the answer |
| `source` | Always `duckdb_synth` |
| `family` | Template family that produced the example |
| `features` | DuckDB features the query uses |
| `check_sql` | The independent query that `sql` was verified against |
| `num_rows` | Number of rows the query returns |

`report.json` has the counts per status, family and feature for both splits.

## Examples

> Show the genres of every artist with 'jazz' removed. Return the name and the remaining genres as a list.

```sql
SELECT name, list_filter(genres, lambda x: x != 'jazz') FROM artists
```

> For each listener, what was the track id of the most recent play? Return the listener id and the track id.

```sql
SELECT listener_id, track_id FROM plays
QUALIFY row_number() OVER (PARTITION BY listener_id ORDER BY played_at DESC) = 1
```

> How many grams of 'mushroom' are used across all recipes in total?

```sql
SELECT sum(u.i.grams) FROM recipes, unnest(ingredients) AS u(i) WHERE u.i.name = 'mushroom'
```

## Usage

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import duckdb, zipfile

ds = load_dataset("bhargavis/duckdb-text2sql-synth")
zipfile.ZipFile(hf_hub_download("bhargavis/duckdb-text2sql-synth", "databases.zip", repo_type="dataset")).extractall(".")

ex = ds["validation"][0]
con = duckdb.connect(f"databases/{ex['db_id']}.duckdb", read_only=True)
print(ex["question"])
print(con.execute(ex["sql"]).fetchall())
```

Queries use the `lambda x: ...` syntax, which DuckDB 1.3 introduced and DuckDB 2.0 requires by default. Use DuckDB 1.3 or newer.

## Limitations

- The questions come from templates. They are less varied than human-written questions, and a model trained only on them would learn the phrasings. Use them alongside a human-written dataset.
- The data is synthetic. Values are realistic in shape but not real.
- Agreement between two queries shows they answer the question the same way on this data. It does not prove both are right for every possible database.
- Coverage is uneven: list membership and date filters have many examples, while some features (`EXCLUDE`, `list_aggregate`) have one or two. The validation database has no list-of-struct column, so that feature is only in train.

## Versions

- **v2** (2026-11-30): two ranking families, added after the first fine-tuned model failed on per-group questions. `top_n_tiebreak`: top or bottom 1 to 3 per group with an explicit tie-breaker, often joining a parent table to name the group. `count_rank`: "for each X, which Y has the most rows", ties broken by Y. Their check queries count better-ranked rows with a correlated subquery instead of a window function. 408 train and 220 validation examples.
- **v1** (2026-11-29): first release, 342 train and 193 validation examples.

## License

MIT, the same as the code that generates it.

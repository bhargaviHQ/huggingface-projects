---
license: cc-by-sa-4.0
language:
- en
task_categories:
- text-generation
- table-question-answering
tags:
- text-to-sql
- sql
- duckdb
- bird
pretty_name: BIRD-DuckDB (dev)
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: validation
    path: data/validation.parquet
---

# BIRD-DuckDB (dev)

The dev set of the [BIRD](https://bird-bench.github.io/) text-to-SQL benchmark converted to **DuckDB**, keeping only examples whose DuckDB query was **verified by execution**: it returns the same result as the original SQLite query on the same data.

- {validation_verified} examples (from {validation_total}) over 11 databases
- BIRD's `evidence` hint and `difficulty` label are kept with every example
- All 11 databases included as DuckDB files (`databases.zip`)

Built by the pipeline in [bhargaviHQ/huggingface-projects](https://github.com/bhargaviHQ/huggingface-projects/tree/main/duckdb-text2sql), as a harder evaluation set for small DuckDB text-to-SQL models. It is the companion of [bhargavis/spider-duckdb](https://huggingface.co/datasets/bhargavis/spider-duckdb) and uses the same verification.

This is an evaluation set. BIRD's train split is not included, and the BIRD test set is hidden.

## How it was built

The steps are those of [spider-duckdb](https://huggingface.co/datasets/bhargavis/spider-duckdb#how-it-was-built): copy each SQLite database into DuckDB, fix SQLite-only behaviour in the query AST, transpile with [sqlglot](https://github.com/tobymao/sqlglot), keep an example only if DuckDB returns the SQLite result, reject answers that depend on how ties at a `LIMIT` are broken, and replace `T1`/`T2` aliases with table names when the result stays the same. Queries with an empty result and duplicate questions are dropped.

Two things differ for BIRD:

- **Large databases.** BIRD databases are real data and much larger than Spider's (the largest SQLite file is about 600 MB). Column types are inferred with SQL over the whole column (the same rules as for Spider: a column holding only integers is `BIGINT`, integers and reals `DOUBLE`, anything else `VARCHAR`; blank strings in numeric columns are NULL), and rows are copied in batches. Dates stay `VARCHAR`, as they are stored as text in SQLite.
- **Hints.** BIRD questions come with `evidence`, a short hint written by the annotators that maps terms in the question to columns, values or formulas (for example `eligible free rate = Free Meal Count / Enrollment`). Results on BIRD are usually reported with the hint in the prompt. Both settings can be evaluated from this dataset.

DuckDB runs single-threaded during the build, so rebuilding gives the same output.

## Statistics

{stats_table}

## Fields

| Field | Description |
|---|---|
| `id` | `bird_dev_{question_id}`, BIRD's `question_id` |
| `db_id` | Database name; the DuckDB file is `databases/{db_id}.duckdb` |
| `question` | Natural-language question (from BIRD) |
| `evidence` | BIRD's hint for the question; empty for about 1 in 10 questions |
| `difficulty` | BIRD's label: `simple`, `moderate` or `challenging` |
| `sql` | Verified DuckDB query |
| `schema` | `CREATE TABLE` statements for the database, as DuckDB reports them |
| `ordered` | Whether row order is part of the answer |
| `source` | Always `bird` |
| `transpile_method` | `plain`, `typed` or `qualified` |
| `rewrites` | SQLite-specific fixes applied, and `readable_aliases` |
| `original_sqlite_sql` | The original BIRD query |
| `num_rows` | Number of rows the query returns |

## Usage

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import duckdb, zipfile

ds = load_dataset("bhargavis/bird-duckdb", split="validation")
zipfile.ZipFile(hf_hub_download("bhargavis/bird-duckdb", "databases.zip", repo_type="dataset")).extractall(".")

ex = ds[0]
con = duckdb.connect(f"databases/{ex['db_id']}.duckdb", read_only=True)
print(ex["question"], "| hint:", ex["evidence"])
print(con.execute(ex["sql"]).fetchall())
```

## Limitations

- Verification proves the DuckDB query returns the same rows as the BIRD gold query on this data. BIRD's dev gold SQL is known to contain errors, and those are kept: an example is dropped only when it cannot be carried over to DuckDB, not when its gold answer looks wrong.
- Scores are not comparable with the BIRD leaderboard: some examples are dropped (see Statistics), the SQL dialect differs, and the leaderboard's execution comparison is set-based while this dataset compares row order when the query has an `ORDER BY`.
- BIRD also ships column descriptions (`database_description/*.csv`); they are not included here.

## License and citation

Released under **CC BY-SA 4.0**, the license of BIRD. If you use this dataset, please cite BIRD:

```bibtex
@inproceedings{li2023can,
  title     = {Can {LLM} Already Serve as A Database Interface? A {BI}g Bench for Large-Scale Database Grounded Text-to-{SQL}s},
  author    = {Li, Jinyang and Hui, Binyuan and Qu, Ge and Yang, Jiaxi and Li, Binhua and Li, Bowen and Wang, Bailin and Qin, Bowen and Geng, Ruiying and Huo, Nan and Zhou, Xuanhe and Ma, Chenhao and Li, Guoliang and Chang, Kevin C.C. and Huang, Fei and Cheng, Reynold and Li, Yongbin},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {36},
  year      = {2023}
}
```

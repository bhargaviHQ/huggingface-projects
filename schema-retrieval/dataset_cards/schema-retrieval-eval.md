---
license: cc-by-sa-4.0
language:
- en
task_categories:
- text-retrieval
tags:
- text-to-sql
- schema-linking
- duckdb
- spider
pretty_name: Schema retrieval evaluation set
size_categories:
- 1K<n<10K
configs:
- config_name: spider
  data_files:
  - split: train
    path: spider/train.parquet
  - split: validation
    path: spider/validation.parquet
- config_name: wide5
  data_files:
  - split: validation
    path: wide5/validation.parquet
- config_name: wide10
  data_files:
  - split: validation
    path: wide10/validation.parquet
---

# Schema retrieval evaluation set

Text-to-SQL questions labelled with the tables and columns their reference SQL reads, for evaluating **schema retrieval**: picking the part of a database schema a question needs before a model writes the query. Built from [bhargavis/spider-duckdb](https://huggingface.co/datasets/bhargavis/spider-duckdb) (Spider converted to DuckDB and verified by execution) by [schema-retrieval](https://github.com/bhargaviHQ/huggingface-projects/tree/main/schema-retrieval).

## Configurations

| Config | Split | Questions | Databases | Tables per database (mean / max) |
|---|---|---|---|---|
{shape_table}

- **spider**: each question with its own database's schema. Spider's databases are small (4 tables on average in validation), so returning every table is nearly always enough; this config mainly provides training data.
- **wide5** and **wide10**: the same validation questions, each with a schema made by merging 5 or 10 validation databases (about 20 and 40 tables). Databases are merged only when their table names are disjoint, so the reference SQL runs unchanged and the labels stay the same. These are the evaluation sets.

The validation databases do not appear in the training split.

## Fields

| Field | Description |
|---|---|
| `id` | question id from Spider-DuckDB |
| `db_id` | database, or `wideN_XX` for a merged schema |
| `question` | the English question |
| `sql` | reference DuckDB query |
| `schema` | `CREATE TABLE` statements of the whole (possibly merged) schema |
| `tables` | gold: tables the query reads, lower case |
| `columns` | gold: columns the query reads, as `table.column`, lower case |

## How the labels are made

Columns are resolved with sqlglot's optimizer (`qualify` with the schema, then aliases, CTEs and subqueries followed back to real tables). Tables are also read with DuckDB's own parser, and a question is kept only if both agree; they agree on all of them. Questions such as `SELECT count(*) FROM t` have a table but no columns.

Gold tables per question (validation): {gold_sizes}.

## Metrics used with it

complete@k (all gold tables in the top k of a ranking) is the main metric, since SQL cannot be written from part of the tables it needs; recall@k and the number of tables needed are also reported. Reference results are in the project README.

## Source and license

Spider (Yu et al., 2018), CC BY-SA 4.0, via Spider-DuckDB at commit `{revision}`. This dataset is released under the same license.

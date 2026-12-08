# schema-retrieval

[![tests](https://github.com/bhargaviHQ/huggingface-projects/actions/workflows/schema-retrieval.yml/badge.svg)](https://github.com/bhargaviHQ/huggingface-projects/actions/workflows/schema-retrieval.yml)

Before a model writes SQL for a question, find the tables and columns the question needs.

Text-to-SQL prompts usually contain the whole database schema. That works for the small databases in benchmarks such as Spider, but real warehouses have hundreds of tables, and a small model given all of them either runs out of context or picks the wrong columns. The [duckdb-text2sql](../duckdb-text2sql/) browser demo hits this as soon as someone loads a wide file of their own. Schema retrieval narrows the schema first, so the SQL model only sees what matters.

This project measures that step on its own, before plugging it into text-to-SQL:

- **Evaluation set**: questions from [Spider-DuckDB](https://huggingface.co/datasets/bhargavis/spider-duckdb), each labelled with the tables and columns its reference SQL uses, plus harder "wide" databases built by merging several Spider schemas into one.
- **Metrics**: recall at k (how many of the needed tables are in the top k) and whether all of them are.
- **Retrievers**: from keyword matching to fine-tuned embedding models, compared on the same set.

The plan and progress are in [ROADMAP.md](ROADMAP.md).

## Status

| Step | What | Status |
|---|---|---|
| 1 | Evaluation set and metrics | Done |
| 2 | Baselines: keyword matching, BM25, small embedding models | Planned |
| 3 | Fine-tuned retriever | Planned |
| 4 | Retrieval plus text-to-SQL on wide schemas, and in the browser demo | Planned |

## Evaluation set

`python -m schema_retrieval.data` downloads [Spider-DuckDB](https://huggingface.co/datasets/bhargavis/spider-duckdb) at the commit tagged `v2` (pinned by commit and file hash, so the set cannot change silently) and labels every question with the tables and columns its reference SQL reads:

- **Columns** are resolved with sqlglot's optimizer: `qualify` attaches each column to its table using the schema, and aliases, CTEs and subqueries are followed back to real tables, so `WITH x AS (SELECT a FROM t) SELECT a FROM x` uses `t.a`.
- **Tables** are also read independently from DuckDB's own parser (`json_serialize_sql`). A question is kept only if both agree. On all 7,090 questions they do, and none had to be dropped.
- **Schemas** are parsed by running the `CREATE TABLE` statements in an empty DuckDB, so names, quoting and types are what DuckDB sees, and a subset of tables is written back in the same format the text-to-SQL prompt uses.

Spider's databases are small, so the set also has **wide** versions of the validation questions: groups of 5 or 10 databases merged into one schema. Databases are only merged when their table names are disjoint, so every reference query still runs unchanged and keeps its labels (checked for all 895 questions). The grouping is a seeded shuffle.

| Set | Questions | Databases | Tables per database (mean / max) | Gold tables per question |
|---|---|---|---|---|
| `spider_train` | 6,195 | 140 | 5.2 / 26 | 1: 3,594, 2: 1,983, 3: 559, 4+: 59 |
| `spider_validation` | 895 | 20 | 4.0 / 11 | 1: 508, 2: 326, 3: 55, 4: 6 |
| `wide5_validation` | 895 | 4 | 20 / 27 | same questions |
| `wide10_validation` | 895 | 2 | 40 / 45 | same questions |

The set is also packaged for the Hugging Face Hub as configs `spider`, `wide5` and `wide10` (`python -m schema_retrieval.hub`, card in `dataset_cards/`). The validation databases never appear in the training split. 281 questions (such as `SELECT count(*) FROM singer`) use a table but no columns; they count for table metrics only.

## Metrics

A retriever ranks the tables, and the columns, of a schema for a question. For each question:

- **recall@k**: the share of the gold tables in the top k.
- **complete@k**: whether all gold tables are in the top k. This is what text-to-SQL needs, since a query over three tables cannot be written from two of them, so it is the headline number.
- **tables needed**: the smallest k that is complete; the median is reported.

Tables are scored at k = 1, 3, 5 and 10, columns at 5, 10 and 20.

## Reference results

Three reference retrievers check the harness and bound the results: `gold` (labelled tables first), `random` (seeded shuffle) and `schema-order` (alphabetical, which is what cutting a prompt after k tables does). Table metrics, from `python -m schema_retrieval.report results/*.json`:

| Set | Retriever | complete@3 | complete@5 | complete@10 | Tables needed (median) |
|---|---|---|---|---|---|
| `spider_validation` | gold | 99.3% | 100.0% | 100.0% | 1 |
| `spider_validation` | random | 74.2% | 87.2% | 99.0% | 3 |
| `spider_validation` | schema-order | 74.5% | 88.5% | 99.1% | 3 |
| `wide5_validation` | gold | 99.3% | 100.0% | 100.0% | 1 |
| `wide5_validation` | random | 10.3% | 17.7% | 41.5% | 12 |
| `wide5_validation` | schema-order | 5.9% | 18.7% | 47.8% | 11 |
| `wide10_validation` | gold | 99.3% | 100.0% | 100.0% | 1 |
| `wide10_validation` | random | 5.4% | 8.8% | 17.4% | 25 |
| `wide10_validation` | schema-order | 2.9% | 5.1% | 25.4% | 21 |

On Spider's own databases a random order already reaches 87% at k = 5, so the original set cannot tell retrievers apart; the wide sets can. Gold is below 100% at k = 3 only because 6 questions need 4 tables.

The same numbers split by how many tables a question needs show where the difficulty is: questions that join tables.

| Set | Retriever | 1 table | 2 tables | 3+ tables |
|---|---|---|---|---|
| `spider_validation` | gold | 100.0% | 100.0% | 100.0% |
| `spider_validation` | random | 94.1% | 80.7% | 63.9% |
| `spider_validation` | schema-order | 94.7% | 84.0% | 60.7% |
| `wide5_validation` | gold | 100.0% | 100.0% | 100.0% |
| `wide5_validation` | random | 27.2% | 5.8% | 1.6% |
| `wide5_validation` | schema-order | 29.7% | 4.9% | 0.0% |
| `wide10_validation` | gold | 100.0% | 100.0% | 100.0% |
| `wide10_validation` | random | 14.8% | 1.2% | 0.0% |
| `wide10_validation` | schema-order | 9.1% | 0.0% | 0.0% |

complete@5; questions per column: 1: 508, 2: 326, 3+: 61.

## Quickstart

```bash
uv sync
uv run pytest -q
uv run python -m schema_retrieval.data          # downloads about 600 KB, writes data/eval/
uv run python -m schema_retrieval.evaluate --retriever gold --set wide10_validation   # must be complete at k >= gold size
uv run python -m schema_retrieval.evaluate --retriever random --set wide10_validation
uv run python -m schema_retrieval.report results/*.json   # the tables above
```

Results are written to `results/` (git-ignored).

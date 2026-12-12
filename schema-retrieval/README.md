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
| 2 | Baselines: keyword matching, BM25, small embedding models | Done |
| 3 | Join expansion; fine-tuned retriever | Done |
| 4 | Retrieval plus text-to-SQL on wide schemas, and in the browser demo | Done |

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

## Baselines

Four retrievers that only see the question and the schema (table and column names, no data), none of them trained on Spider:

- **keyword**: counts question words in a table's name (weight 2) and its column names. Identifiers are split on case and underscores, plurals cut back, and adjacent question words also tried joined (`high schoolers` matches `Highschooler`).
- **bm25**: Okapi BM25 with the table name and the column names as two fields, document frequencies taken from the schema being searched.
- **minilm**: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (22M parameters), cosine similarity between the question and a one-line text per table, such as `singer: singer id, name, country, age`.
- **bge-small**: [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (33M parameters), the same way, with its query instruction.

Both models run on CPU and are pinned by commit. A whole set (895 questions) takes under a minute on a laptop. Table metrics:

| Set | Retriever | complete@3 | complete@5 | complete@10 | Tables needed (median) |
|---|---|---|---|---|---|
| `spider_validation` | keyword | 96.3% | 99.0% | 100.0% | 1 |
| `spider_validation` | bm25 | 97.0% | 99.1% | 100.0% | 1 |
| `spider_validation` | minilm | 95.3% | 99.2% | 99.9% | 1 |
| `spider_validation` | bge-small | 96.4% | 99.4% | 100.0% | 1 |
| `wide5_validation` | keyword | 87.9% | 92.2% | 98.4% | 1 |
| `wide5_validation` | bm25 | 89.7% | 92.7% | 98.5% | 1 |
| `wide5_validation` | minilm | 92.8% | 98.4% | 99.7% | 1 |
| `wide5_validation` | bge-small | 92.4% | 97.0% | 99.9% | 1 |
| `wide10_validation` | keyword | 85.3% | 90.5% | 93.6% | 1 |
| `wide10_validation` | bm25 | 88.7% | 92.0% | 94.3% | 1 |
| `wide10_validation` | minilm | 88.7% | 96.6% | 99.4% | 1 |
| `wide10_validation` | bge-small | 89.6% | 96.0% | 99.7% | 1 |

By number of tables needed:

| Set | Retriever | 1 table | 2 tables | 3+ tables |
|---|---|---|---|---|
| `spider_validation` | keyword | 100.0% | 98.5% | 93.4% |
| `spider_validation` | bm25 | 100.0% | 98.5% | 95.1% |
| `spider_validation` | minilm | 100.0% | 98.5% | 96.7% |
| `spider_validation` | bge-small | 100.0% | 99.7% | 93.4% |
| `wide5_validation` | keyword | 99.4% | 85.3% | 68.9% |
| `wide5_validation` | bm25 | 99.0% | 85.9% | 77.0% |
| `wide5_validation` | minilm | 99.8% | 98.2% | 88.5% |
| `wide5_validation` | bge-small | 99.8% | 96.0% | 78.7% |
| `wide10_validation` | keyword | 99.2% | 82.5% | 60.7% |
| `wide10_validation` | bm25 | 99.0% | 84.7% | 72.1% |
| `wide10_validation` | minilm | 99.8% | 94.8% | 80.3% |
| `wide10_validation` | bge-small | 99.8% | 93.9% | 75.4% |

complete@5; questions per column: 1: 508, 2: 326, 3+: 61.

- On Spider's own databases every baseline is complete at k = 5 for 99% of questions, so the original set cannot separate them. On the wide sets it can.
- Questions about one table are nearly solved by every method (99% or more at k = 5). The difference is in joins: on `wide10`, questions that need 3 or more tables are complete at k = 5 for 61% (keyword), 72% (BM25), 75% (bge-small) and 80% (MiniLM).
- The small embedding models beat BM25 by 4 to 6 points at k = 5 on the wide sets, and by more on columns: on `wide10`, complete@20 for columns is 64% for BM25 and 92% to 95% for the embedding models.
- These numbers flatter word matching. Spider's questions were written by people looking at the schema, so they reuse table and column names far more than real users would.

Why each method misses, from `python -m schema_retrieval.errors` (see [DESIGN.md](DESIGN.md)): most BM25 misses are link tables the question never names (`has_pet`, `singer_in_concert`); most embedding misses are tables of another database with a similar name taking the slot (`country` and `countries` in a schema that holds both `world_1` and `car_1`).

## Join expansion

Most tables that every baseline misses are parents reached through a key: "names of poker players" needs `people`, because `poker_player` holds only `People_ID`. The schemas declare no foreign keys, but keys are named consistently, so `--joins` follows each of the top 3 tables with the tables it refers to by key name (`expand.py`). The setting was chosen on a wide version of the training split. complete@5 for tables:

| Retriever | `spider_validation` | +joins | `wide10_validation` | +joins |
|---|---|---|---|---|
| keyword | 99.0% | 98.5% | 90.5% | 90.7% |
| bm25 | 99.1% | 98.8% | 92.0% | 93.0% |
| minilm | 99.2% | 98.9% | 96.6% | 97.7% |
| bge-small | 99.4% | 99.4% | 96.0% | 96.4% |

It helps on wide schemas, most at k = 3 (MiniLM on `wide10`: 88.7% to 93.6%), and costs a little on Spider's own small databases, where the added tables take slots from other gold tables. Details in [DESIGN.md](DESIGN.md#join-expansion).

## Fine-tuned retriever

[bhargavis/schema-retrieval-bge-small](https://huggingface.co/bhargavis/schema-retrieval-bge-small) is bge-small trained for one epoch on 28,393 triplets from Spider's training split, with hard negatives from merged training databases (444 steps, 94 seconds on a Kaggle T4; [`notebooks/kaggle_finetune.ipynb`](notebooks/kaggle_finetune.ipynb)). The untuned model, scored in the same Kaggle session, gives exactly the laptop's numbers above. Table metrics on the same questions, with an exact McNemar test:

| Set | Metric | bge-small | fine-tuned | Gained / lost | p |
|---|---|---|---|---|---|
| `spider_validation` | complete@3 | 96.4% | 97.1% | 6 / 0 | 0.03 |
| `spider_validation` | complete@5 | 99.4% | 99.7% | 2 / 0 | 0.5 |
| `wide5_validation` | complete@3 | 92.4% | 94.2% | 21 / 5 | 0.003 |
| `wide5_validation` | complete@5 | 97.0% | 99.0% | 20 / 2 | < 0.001 |
| `wide10_validation` | complete@3 | 89.6% | 92.6% | 33 / 6 | < 0.001 |
| `wide10_validation` | complete@5 | 96.0% | 98.1% | 25 / 6 | < 0.001 |
| `wide10_validation`, both +joins | complete@3 | 91.5% | 94.5% | 39 / 12 | < 0.001 |
| `wide10_validation`, both +joins | complete@5 | 96.4% | 98.3% | 21 / 4 | < 0.001 |

- The gain is in joins: on `wide10`, complete@5 for questions that need 2 tables goes from 93.9% to 98.2%, and for 3 or more from 75.4% to 83.6%. Single-table questions were already at 99.8%.
- Unlike join expansion, it costs nothing on Spider's own databases.
- With join expansion it is the best retriever here: 98.3% complete@5 on `wide10`, against 97.7% for MiniLM + joins and 93.0% for BM25 + joins. The lead over MiniLM + joins is not significant (13 gained, 7 lost, p = 0.26); the lead over BM25 + joins is (50 gained, 2 lost).
- Columns are unchanged (complete@20 on `wide10`: 94.9% to 95.0%); training is on tables only.

## Text-to-SQL on wide schemas

Recall says whether the right tables are in the top k; what matters in the end is whether the SQL is right. `sql_eval.py` asks the [duckdb-text2sql](../duckdb-text2sql/) model (run 2, the one in the browser demo) every `wide10_validation` question 6 times, each time with a different schema in the prompt, and runs the SQL on the question's own database. A query counts only if it returns the reference rows. One Kaggle T4 run, 74 minutes ([`notebooks/kaggle_text2sql.ipynb`](notebooks/kaggle_text2sql.ipynb)):

- **own**: the question's own Spider database (4 tables on average), as in duckdb-text2sql's own results
- **full**: the whole merged schema, about 40 tables
- **retriever@5**: the 5 tables a retriever (with join expansion) ranks first, out of the merged schema
- **gold**: only the tables the reference SQL uses

| Schema in the prompt | Accuracy | Gained / lost vs full | p | Prompt tokens (mean) |
|---|---|---|---|---|
| own | 66.5% | 144 / 32 | < 0.001 | 214 |
| full | 54.0% |  |  | 1,340 |
| bm25+joins@5 | 61.5% | 111 / 44 | < 0.001 | 230 |
| minilm+joins@5 | 62.1% | 116 / 43 | < 0.001 | 238 |
| bge-small-tables+joins@5 | 62.7% | 118 / 40 | < 0.001 | 240 |
| gold | 70.6% | 168 / 19 | < 0.001 | 129 |

`bge-small-tables` is the fine-tuned retriever. p is an exact McNemar test on the same 895 questions. The own-schema result matches duckdb-text2sql's published 66.5% for run 2, so the harness reproduces that evaluation.

| Retriever | All needed tables in top 5 | Accuracy | Some missing | Accuracy |
|---|---|---|---|---|
| bm25+joins@5 | 832 | 65.7% | 63 | 4.8% |
| minilm+joins@5 | 874 | 63.6% | 21 | 0.0% |
| bge-small-tables+joins@5 | 880 | 63.8% | 15 | 0.0% |

- The whole 40-table schema costs 12.5 points against the question's own database, although 1,340 tokens fit the model's context easily. Most of the loss is queries that do not run (252 against 131), and the largest part of that is tables the question's database does not have: 97 such errors against 5, often a look-alike from another database (`singers` instead of `singer`).
- Pruning to 5 retrieved tables wins back 7.5 to 8.7 of those points, with a prompt 5.6 times shorter and generation about 28% faster (708 to 729 seconds against 1,007 for the 895 questions).
- The three retrievers cannot be told apart on SQL accuracy: fine-tuned against BM25 is 44 gained, 33 lost (p = 0.25), MiniLM against BM25 40 / 34 (p = 0.56). Their recall gap is real (880 against 832 questions complete), but the questions BM25 misses are hard anyway: the model gets only 19% of them right even with its own schema.
- When retrieval misses a needed table the answer is almost always wrong (0 to 5%). When it does not, there is still a gap to the own schema (65.7% against 70.1% on BM25's 832 complete questions), from the other 3 or 4 tables, which come from other databases and look similar: BM25's prompts still produce 65 queries on a table the database does not have.
- Fewer tables is better even than the own schema: with only the gold tables the model gets 70.6%. The ceiling for retrieval is above where the model starts.

Details in [DESIGN.md](DESIGN.md#text-to-sql-on-wide-schemas). The browser demo prunes to 5 tables with BM25 + joins; see [duckdb-text2sql](../duckdb-text2sql/README.md).

## Quickstart

```bash
uv sync
uv run pytest -q
uv run python -m schema_retrieval.data          # downloads about 600 KB, writes data/eval/
uv run python -m schema_retrieval.evaluate --retriever gold --set wide10_validation   # must be complete at k >= gold size
uv run python -m schema_retrieval.evaluate --retriever random --set wide10_validation
uv run python -m schema_retrieval.evaluate --retriever bm25 --set wide10_validation
uv run python -m schema_retrieval.report results/*.json   # the tables above
uv run python -m schema_retrieval.errors --set wide10_validation --k 5 keyword bm25   # why questions are missed
```

The embedding baselines need the optional `embed` group (sentence-transformers and torch, and a download of about 220 MB of model weights on first use):

```bash
uv sync --group embed
uv run --group embed python -m schema_retrieval.evaluate --retriever bge-small --set wide10_validation
uv run --group embed python -m schema_retrieval.evaluate --retriever bge-small --joins --set wide10_validation
```

Fine-tuning builds training triplets from Spider's training split and trains bge-small on them. The full run is for a GPU ([`notebooks/kaggle_finetune.ipynb`](notebooks/kaggle_finetune.ipynb) on a free Kaggle T4, 94 seconds); on a laptop CPU it takes about 17 s per step of 64 triplets, so `--max-rows` trains on a slice. The published model scores with `--model-path bhargavis/schema-retrieval-bge-small`; see [Fine-tuned retriever](#fine-tuned-retriever) and [DESIGN.md](DESIGN.md#fine-tuning).

```bash
uv run python -m schema_retrieval.pairs                     # data/train/triplets_wide10.jsonl
uv run --group embed python -m schema_retrieval.train --out models/bge-small-tables --max-rows 2048
uv run --group embed python -m schema_retrieval.evaluate --model-path models/bge-small-tables --set wide10_validation
```

The text-to-SQL run needs the duckdb-text2sql package and a GPU; the notebook installs both. Building the prompts and scoring are tested on CPU, and `--limit` runs a smoke test:

```bash
uv run python -m schema_retrieval.sql_eval --set wide10_validation --k 5 --retrievers bm25+joins minilm+joins \
    --model-path bhargavis/schema-retrieval-bge-small
uv run python -m schema_retrieval.report results/sql_wide10_validation.json
```

Results are written to `results/` and models to `models/` (both git-ignored).

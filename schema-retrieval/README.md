# schema-retrieval

[![tests](https://github.com/bhargaviHQ/huggingface-projects/actions/workflows/schema-retrieval.yml/badge.svg)](https://github.com/bhargaviHQ/huggingface-projects/actions/workflows/schema-retrieval.yml)

Before a model writes SQL for a question, find the tables and columns the question needs.

Text-to-SQL prompts usually contain the whole database schema. That works for the small databases in benchmarks such as Spider, but real warehouses have hundreds of tables, and a small model given all of them either runs out of context or picks the wrong columns. The [duckdb-text2sql](../duckdb-text2sql/) browser demo hits this as soon as someone loads a wide file of their own. Schema retrieval narrows the schema first, so the SQL model only sees what matters.

This project measures that step on its own, before plugging it into text-to-SQL:

- **Evaluation set**: questions from [Spider-DuckDB](https://huggingface.co/datasets/bhargavis/spider-duckdb), each labelled with the tables and columns its reference SQL uses, plus harder "wide" databases built by merging several Spider schemas into one.
- **Metrics**: recall at k (how many of the needed tables are in the top k) and whether all of them are.
- **Retrievers**: from keyword matching to fine-tuned embedding models, compared on the same set.

## Status

| Step | What | Status |
|---|---|---|
| 1 | Evaluation set and metrics | In progress |
| 2 | Baselines: keyword matching, BM25, small embedding models | Planned |
| 3 | Fine-tuned retriever | Planned |
| 4 | Retrieval plus text-to-SQL on wide schemas, and in the browser demo | Planned |

## Quickstart

```bash
uv sync
uv run pytest -q
```

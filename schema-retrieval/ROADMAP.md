# Roadmap

Goal: a retriever that picks the tables and columns a question needs from a wide schema, small enough to run next to a 0.8B text-to-SQL model on a laptop or in a browser, and a measurement of how much it helps text-to-SQL.

## Step 1: evaluation set and metrics (done)

- [x] Schemas parsed by DuckDB; subsets written back in the text-to-SQL prompt format (`schema.py`)
- [x] Gold tables and columns from the reference SQL with sqlglot, tables cross-checked with DuckDB's parser; all 7,090 Spider-DuckDB questions agree (`gold.py`)
- [x] Evaluation set from the pinned `v2` tag of Spider-DuckDB, with a report of its shape (`data.py`)
- [x] Wide schemas: 5 or 10 validation databases merged, labels unchanged (`wide.py`)
- [x] recall@k, complete@k and tables needed (`metrics.py`); evaluation CLI with gold, random and schema-order retrievers (`evaluate.py`)
- [x] Source pinned by commit and file hash; rebuilding gives byte-identical files
- [x] Results by number of gold tables; README tables generated from results files (`report.py`)
- [x] Dataset card and Hub packaging (`hub.py`); upload as `bhargavis/schema-retrieval-eval`

## Step 2: baselines (done)

- [x] Keyword overlap between the question and table and column names (`lexical.py`)
- [x] BM25 over table names and column names, as two fields (`lexical.py`)
- [x] Small embedding models on CPU: all-MiniLM-L6-v2 and bge-small-en-v1.5, pinned by commit (`embed.py`)
- [x] Error analysis: which questions each method misses, and why (`errors.py`)
- [x] Design notes (DESIGN.md)

## Step 3: fine-tuned retriever (next)

- [ ] Training pairs from `spider_train` (question, gold table) with hard negatives from the same and merged schemas
- [ ] Fine-tune a small embedding model or reranker (Kaggle GPU, with a CPU fallback)
- [ ] Compare with the baselines on the wide sets; publish the model

## Step 4: retrieval plus text-to-SQL

- [ ] Execution accuracy of the duckdb-text2sql model on wide schemas: full schema against retrieved tables
- [ ] Optional schema pruning for large uploads in the browser demo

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

## Step 3: join expansion and a fine-tuned retriever (done)

- [x] Join expansion along key names, chosen on a wide training set: helps every retriever on the wide sets, costs a little on Spider's small databases (`expand.py`, `--joins`)
- [x] Training triplets from `spider_train` on wide schemas: (question, gold table, hard negative), negatives from BM25's top non-gold tables, other gold tables never negatives (`pairs.py`)
- [x] Fine-tuning script for bge-small with in-batch and hard negatives, query instruction saved with the model (`train.py`); evaluation of a fine-tuned model with `--model-path`
- [x] Kaggle notebook (`notebooks/kaggle_finetune.ipynb`) and a CPU check on a slice of the triplets
- [x] Full run on a Kaggle T4 (94 seconds): complete@5 on `wide10` from 96.0% to 98.1%, no loss on Spider's own databases
- [x] Publish the model with a card as `bhargavis/schema-retrieval-bge-small`

## Step 4: retrieval plus text-to-SQL (done)

- [x] Execution accuracy of the duckdb-text2sql model on wide schemas: own, full, three retrievers' top 5 and gold tables in one run (`sql_eval.py`, `notebooks/kaggle_text2sql.ipynb`): full 54.0%, BM25 + joins 61.5%, fine-tuned + joins 62.7%, own schema 66.5%
- [x] BM25 with join expansion ported to JavaScript, checked against the Python ranking on 60 questions (`js_fixture.py`, duckdb-text2sql `web/retrieve.js`)
- [x] Schema pruning for uploads of more than 5 tables in the browser demo, on by default, with a checkbox to turn it off
- [x] Results tables generated from the summary (`report.py`)

## Later

- [ ] Smaller or adaptive k (score threshold) to cut distractor tables in the prompt
- [ ] Train the SQL model with distractor tables in its prompts
- [ ] Column retrieval good enough to prune columns as well as tables
- [ ] Paraphrased questions or renamed schemas, to test the lexical methods on less friendly input

---
license: mit
base_model: BAAI/bge-small-en-v1.5
library_name: sentence-transformers
pipeline_tag: sentence-similarity
language:
- en
tags:
- schema-retrieval
- text-to-sql
- table-retrieval
- sentence-transformers
datasets:
- bhargavis/spider-duckdb
- bhargavis/schema-retrieval-eval
---

# Schema retrieval: bge-small fine-tuned to find the tables a question needs

[bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (33M parameters) fine-tuned to rank the tables of a database schema by how likely a question needs them, so a text-to-SQL model can be given a few relevant tables instead of a whole wide schema. It runs on CPU. It is part of [schema-retrieval](https://github.com/bhargaviHQ/huggingface-projects/tree/main/schema-retrieval), which measures this step on its own before plugging it into [duckdb-text2sql](https://github.com/bhargaviHQ/huggingface-projects/tree/main/duckdb-text2sql).

## Results

complete@k for tables, against the untuned model on the same questions:

| Set | Tables per schema | Metric | bge-small | this model |
|---|---|---|---|---|
| `spider` | 4 on average | complete@3 | 96.4% | 97.1% |
| `spider` | 4 on average | complete@5 | 99.4% | 99.7% |
| `wide5` | about 20 | complete@3 | 92.4% | 94.2% |
| `wide5` | about 20 | complete@5 | 97.0% | 99.0% |
| `wide10` | about 40 | complete@3 | 89.6% | 92.6% |
| `wide10` | about 40 | complete@5 | 96.0% | 98.1% |

On `wide10`, 25 questions became complete at k = 5 and 6 stopped being (exact McNemar test, p < 0.001). The gain is on questions that need several tables: complete@5 for 3 or more tables goes from 75.4% to 83.6%. With the project's join expansion (each of the top 3 tables followed by the tables it refers to by key name) it reaches 98.3% on `wide10`, against 97.7% for all-MiniLM-L6-v2 and 93.0% for BM25 with the same expansion; the lead over MiniLM is within noise (13 gained, 7 lost, p = 0.26).

In text-to-SQL the better retrieval barely shows. With the [duckdb-text2sql](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora) 0.8B model on `wide10`, execution accuracy is 54.0% with the whole schema in the prompt, 62.7% with this model's top 5 tables (with join expansion), 61.5% with BM25's and 62.1% with MiniLM's; the three are not significantly different (against BM25: 44 gained, 33 lost, p = 0.25). The questions BM25 misses are mostly ones the SQL model gets wrong anyway. Details in the project's [README](https://github.com/bhargaviHQ/huggingface-projects/tree/main/schema-retrieval#text-to-sql-on-wide-schemas).

complete@k is the share of questions whose gold tables are all in the top k, on [bhargavis/schema-retrieval-eval](https://huggingface.co/datasets/bhargavis/schema-retrieval-eval): Spider's 895 validation questions with their own database (`spider`, 4 tables on average) and with 5 or 10 databases merged into one schema (`wide5`, `wide10`, about 20 and 40 tables). The validation databases never appear in training.

## Usage

Each table is written as one line, its name followed by its column names, with identifiers split into words; the question gets the query prompt saved with the model.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("bhargavis/schema-retrieval-bge-small")
tables = {
    "singer": "singer: singer id, name, country, song name, song release year, age, is male",
    "stadium": "stadium: stadium id, location, name, capacity, highest, lowest, average",
    "concert": "concert: concert id, concert name, theme, stadium id, year",
}
q = model.encode("What is the average age of singers from France?", prompt_name="query", normalize_embeddings=True)
t = model.encode(list(tables.values()), normalize_embeddings=True)
print(sorted(zip(t @ q, tables), reverse=True))
```

`schema_retrieval.embed.table_text` writes these lines from `CREATE TABLE` statements, and `python -m schema_retrieval.evaluate --model-path bhargavis/schema-retrieval-bge-small` scores the model.

## Training

One epoch over 28,393 triplets with MultipleNegativesRankingLoss (the triplet's hard negative plus the other rows' positives in the batch): batch 64, learning rate 2e-5, 10% warmup, seed 0, 444 steps, 94 seconds on one Kaggle T4. The settings were fixed in advance, not tuned on the evaluation set. Base model pinned at commit `5c38ec7`. Training loss went from 2.21 at step 10 to 0.25 at the end. The script is `schema_retrieval.train` and the notebook `notebooks/kaggle_finetune.ipynb`; `training_info.json` in this repository has the run's details.

Triplets come from Spider-DuckDB's training split (`schema_retrieval.pairs`): for each question and each table its reference SQL uses, the anchor is the question, the positive is that table, and the negatives are the 3 tables BM25 ranks highest among those the question does not use. Training databases are merged 10 at a time, as in the wide evaluation sets, so the negatives include similar tables from other databases, which is where the untuned model went wrong most often. Another table of the same question is never a negative, and rows with the same question are kept out of one batch.

## Limitations

- Trained and evaluated on Spider, whose questions were written by people looking at the schema and often reuse its words. Questions from real users, and real warehouses with hundreds of tables and similar names, will be harder.
- Better table recall than BM25 did not give significantly better SQL with a 0.8B text-to-SQL model (see Results). Prefer BM25 where a model download is a cost, as in the duckdb-text2sql browser demo.
- Tables only. It ranks columns too, through the same embeddings, but was not trained for that.
- English only, like Spider.

## License

MIT, the license of the base model. The training data (Spider-DuckDB) is CC BY-SA 4.0.

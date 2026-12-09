# Design notes

Decisions behind the evaluation and the baselines, and what the baselines' errors say about the next steps. Numbers are from `results/` and the README tables.

## What is being measured

A retriever gets a question and a schema (CREATE TABLE statements) and returns every table, and every column, in order. It does not see the data, the reference SQL or which database a table came from: the same information the text-to-SQL prompt has.

The headline metric is complete@k for tables: the share of questions whose gold tables are all in the top k. Recall@k gives partial credit, but a query over three tables cannot be written from two of them, so partial credit is misleading for this use. k = 5 is the main cutoff because five Spider tables fit comfortably in the 0.8B text-to-SQL model's prompt.

Spider's own databases are too small to tell retrievers apart (4 tables on average; random order is already complete at k = 5 for 87% of questions), which is why the wide sets exist. Merging 10 databases gives about 40 tables, and with them realistic distractors: `student` next to `students` and `highschooler`, `country` next to `countries`.

## Baselines

All four rank tables first; columns are ranked separately, with half the table's score added so a column of a likely table wins ties.

**Tokenizer.** Identifiers are split on underscores and case changes (`Song_release_year`, `songReleaseYear`), lower-cased, stopwords removed and plurals cut back with a few suffix rules. A real stemmer (Porter, Snowball) was not used: it would add a dependency and turn `species` into `speci` for no gain on Spider's vocabulary. The first error analysis found `highschooler` to be the most missed table, because "high schoolers" never matches the single word `Highschooler`, so questions now also try each pair of adjacent words joined. That raised BM25 on `wide10` from 91.3% to 92.0% complete@5.

**keyword.** The number of question words in the table name (weight 2) plus those only in its column names. It exists as the simplest thing that could work, and as a check that BM25's weighting earns its place.

**bm25.** Each table has two fields, scored separately and added: its name (weight 2) and its column names. A single field was tried first and failed a unit test on the concert schema: `singer_in_concert` (4 words) outranked `singer` (12 words) for "How many singers?" because BM25's length normalisation rewards short documents. Document frequencies come from the schema being searched, so `id` and `name`, present in most tables, count for little. Columns drop words that repeat their table's name; otherwise `singer.singer_id` matches "singers" better than `singer.age` matches "age".

**minilm, bge-small.** Off-the-shelf sentence embedding models, 22M and 33M parameters, run on CPU. Each table becomes one line, `singer: singer id, name, country, song name, ...`, each column `singer age`. Both are pinned by commit, like the dataset. sentence-transformers and torch are an optional dependency group, so CI and the default install stay small; tests use a bag-of-words fake encoder that checks the plumbing (caching, prefixes, column scoring) without a model. torch is capped below 2.12 on macOS only, because later releases ship macOS wheels for macOS 14 and up; Linux is not capped. The project is pinned to Python 3.12, which CI already uses, because torch has no wheels for 3.15.

## Results in short

On `wide10_validation`, complete@5 for tables: keyword 90.5%, BM25 92.0%, bge-small 96.0%, MiniLM 96.6%. Single-table questions are solved by everything (99% or more). The spread is in joins: questions needing 3 or more tables are complete at k = 5 for 61%, 72%, 75% and 80% respectively. For columns the gap is wider: complete@20 is 64% for BM25 against 92% (MiniLM) and 95% (bge-small).

These numbers are an upper bound on what lexical matching does in practice. Spider's questions were written by annotators looking at the schema, and reuse its words ("How many singers?" over a `singer` table). Questions from real users would not.

## Error analysis

`python -m schema_retrieval.errors` gives each gold table missing from a retriever's top k one reason:

- unmentioned: no word of the question appears in the table's name or columns;
- other database: a table from another of the merged databases took its place;
- same database: it lost to its own database's tables.

On `wide10_validation` at k = 5:

| Retriever | Questions missed | unmentioned | other database | same database |
|---|---|---|---|---|
| keyword | 85 | 59% | 40% | 1% |
| bm25 | 72 | 68% | 31% | 1% |
| minilm | 30 | 30% | 60% | 10% |
| bge-small | 36 | 35% | 62% | 2% |

What the missed questions look like:

1. **Parent tables reached through a key.** "What are the names of poker players?" needs `people`, because `poker_player` holds only `People_ID` and the name is in `people`. Every retriever ranks `poker_player` first and misses `people`. This is the single largest group (`people` is missed 28 times across retrievers). The question never mentions people, so no amount of better matching finds it. The table has to be found by following the key.
2. **Link tables.** `has_pet` and `singer_in_concert` join two tables the question does name. The lexical methods miss them because the question says "student who has a cat", not "has pet". The embedding models get many of these, since "has a cat" is close to `has pet: stuid, petid`.
3. **Look-alike tables from another database.** For the embedding models, most misses are a near-synonym from a database merged in: `friend`, `likes` and `highschooler` (network_1) crowding out `student` (pets_1); `country` (world_1) against `countries` (car_1). Spider's databases are about different topics, so this kind of confusion is milder than in a real warehouse, where `customers`, `customer` and `dim_customer` can all exist at once.
4. **Typos in the questions.** "the carr produced", "models for the cards" are in Spider as written. The embedding models tolerate them better than exact word matching.

The methods fail on different questions: 10 questions are missed by all four, while MiniLM and bge-small each miss about 15 the others get. That makes a hybrid (BM25 plus embeddings) worth a run, but it does not address groups 1 and 2.

## What this means for the next steps

- **Join expansion.** Spider-DuckDB's schemas have no foreign-key constraints, but keys are named consistently (`People_ID`, `Singer_ID`, `StuID`). After ranking, adding the tables that top-ranked tables point to (by column name, `people_id` to `people`) or that point to two top-ranked tables (link tables) targets groups 1 and 2 directly. It costs a slot in the top k, so it should be measured as complete@k with the expansion counted.
- **Fine-tuning (Step 3).** Training on `spider_train` with hard negatives taken from other databases in the same merged schema targets group 3. bge-small is the base to fine-tune: close to MiniLM on tables, better on columns, and it takes a query instruction, which leaves room to teach it the task.
- **Columns.** Column retrieval is much weaker than table retrieval for every method (BM25 needs a median of 9 columns to cover a question, the embedding models 4). If the SQL model gets whole tables, this matters less. If it gets only columns, column retrieval needs its own work.
- **A less friendly test.** The Spider questions overstate lexical methods. Paraphrased questions that avoid schema words, or a schema with renamed tables, would show how much of the embedding models' lead is real.

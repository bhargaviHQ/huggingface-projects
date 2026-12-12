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

## Join expansion

`--joins` (`expand.py`) follows up on the largest group of misses, parent tables reached through a key. There are no foreign-key constraints in the schemas, so links come from the naming convention: a table's first column is its key, and a table with a column of that name refers to it (`poker_player.People_ID` to `people`). Names count as keys if they end in `_id` or `_code`, or in `ID`, `Id` or `Code` after a lower-case letter; a bare `id` is too common to mean anything, and `valid` is not a key. After the base ranking, each of the top 3 tables is followed by the tables it refers to, and the rest keep their order.

The setting was chosen on a wide version of the training split (Spider's training databases merged 10 at a time), not on validation. On it, parent tables raised complete@5 from 90.3% to 91.5% (BM25) and from 90.8% to 92.7% (MiniLM). Expanding only the top 1 or 2 tables tied with 3 for BM25 and was lower for MiniLM. Also moving up link tables (a table that refers to two tables already placed, such as `has_pet`) lowered complete@5 slightly for both (measured before the key rule was tightened), so it was dropped. Link tables mostly arrive anyway, because one whose first column is a key (`has_pet(StuID, PetID)`) counts as owning that name, so `student` refers to it.

On validation, complete@5 for tables:

| Retriever | `spider` | `spider` +joins | `wide10` | `wide10` +joins |
|---|---|---|---|---|
| keyword | 99.0% | 98.5% | 90.5% | 90.7% |
| bm25 | 99.1% | 98.8% | 92.0% | 93.0% |
| minilm | 99.2% | 98.9% | 96.6% | 97.7% |
| bge-small | 99.4% | 99.4% | 96.0% | 96.4% |

- On the wide sets it helps every retriever, most at k = 3 (MiniLM 88.7% to 93.6% on `wide10`). The gain is in questions that join two tables (MiniLM 94.8% to 97.9%).
- On Spider's own small databases it costs a little, and for questions needing 3 or more tables it costs more (MiniLM 96.7% to 90.2% at k = 5): parent tables take slots from other gold tables. In a database of 4 tables there is little left to find.
- It is a naming heuristic, so it only works where keys are named consistently. A real warehouse with declared foreign keys should use those instead.

## Fine-tuning

The embedding models' misses are mostly look-alike tables from another database, so the training data puts those in front of the model. `pairs.py` merges Spider's training databases 10 at a time, as for the wide evaluation sets, and writes one triplet per (question, gold table, hard negative): the negatives are BM25's 3 highest-ranked tables that the question does not use, from its own database or another. That gives 28,393 triplets from 6,195 questions. A question's other gold tables are never negatives. They could still meet in one batch through in-batch negatives, so training uses sentence-transformers' no-duplicates sampler, which keeps rows with the same question apart.

`train.py` fine-tunes bge-small with MultipleNegativesRankingLoss (the row's hard negative plus every other row's positive in the batch). Settings are fixed rather than tuned, since tuning them on validation would make it a test set no longer: one epoch, batch 64, learning rate 2e-5, 10% warmup, seed 0. The query instruction is saved with the model, so evaluation uses the one it was trained with.

bge-small rather than MiniLM: the two are close untuned (MiniLM a little ahead on tables, bge-small on columns), and bge-small's query instruction separates questions from table descriptions, which fits an asymmetric task.

The full set is 444 steps. On this laptop's CPU a step takes about 17 seconds, so the full run goes to a Kaggle T4 (`notebooks/kaggle_finetune.ipynb`). As a check, the first 2,048 shuffled triplets (32 steps, 7 minutes on CPU) already move bge-small on the wide sets:

| Set | Metric | bge-small | after 32 steps | Gained / lost |
|---|---|---|---|---|
| `wide10_validation` | complete@3 | 89.6% | 91.1% | 22 / 9 |
| `wide10_validation` | complete@5 | 96.0% | 97.0% | 15 / 6 |
| `wide5_validation` | complete@5 | 97.0% | 98.2% | 13 / 2 |
| `spider_validation` | complete@5 | 99.4% | 99.2% | |

On Spider's own databases it is flat, as expected when there are few distractors. Column metrics did not change (complete@20 on `wide10`: 94.9% to 95.1%); training is on tables only.

The full run (444 steps, 94 seconds on a Kaggle T4) goes further: complete@5 on `wide10` from 96.0% to 98.1% (25 gained, 6 lost) and on `wide5` from 97.0% to 99.0%, with no loss on Spider's own databases. The table is in the [README](README.md#fine-tuned-retriever). Most of the gain is on questions that need several tables (3 or more on `wide10`: 75.4% to 83.6%), which is where look-alike tables from other databases took the slots. Training loss fell from 2.21 at step 10 to 0.25 at the last logged step.

The untuned model, scored on the T4 in the same session, gives the same results as on the laptop's CPU to the last digit, so the comparison is not mixing hardware effects with training effects.

With join expansion the fine-tuned model is ahead of MiniLM with join expansion (98.3% against 97.7% complete@5 on `wide10`), but by too little to tell apart on 895 questions (13 gained, 7 lost, p = 0.26). The case for it is that it gets there without join expansion's cost on small schemas, and that the gap at k = 3 is larger without expansion (92.6% against 88.7%).

## Text-to-SQL on wide schemas

The retrieval metrics assume that a complete top 5 is good enough and an incomplete one is not. `sql_eval.py` checks that with the duckdb-text2sql model itself: run 2 of the LoRA adapter, the model the browser demo runs, at the revision pinned in the code. Each `wide10_validation` question is asked with six different schemas in the prompt (own database, the full merged schema, three retrievers' top 5 with join expansion, and the gold tables), and the SQL always runs on the question's own database.

Choices that keep the comparison fair:

- **One model, one session.** All six conditions are generated in one Kaggle run with greedy decoding, so differences are from the prompt alone. McNemar tests compare conditions question by question.
- **Tables in schema order.** The retrieved tables are written in the same alphabetical order as the full schema, so the model cannot learn anything from the retriever's ranking, and the only difference between `full` and a retriever is which tables are left out.
- **Whole tables, not columns.** Column retrieval is weaker (see [Baselines](#baselines)), and a table without the column the query needs fails the same way a missing table does. Pruning works on tables only.
- **SQL runs on the own database.** A query that uses a table from another database in the group fails with a catalog error. That is the failure being measured: in a real warehouse those tables would exist and the query would silently read the wrong one.
- **k = 5**, as in the retrieval results and the demo. No other k was run, to keep the run to one GPU session; k is the obvious next thing to vary.

The results are in the [README](README.md#text-to-sql-on-wide-schemas). What they show:

**Width alone hurts, well before the context runs out.** The full schema is 1,340 prompt tokens, far below the model's limit, and accuracy still drops from 66.5% to 54.0%. The extra errors are mostly tables that do not exist in the question's database (97 against 5): with `singer` and `singers` both in the prompt, the 0.8B model takes the wrong one. Pruning is therefore worth doing whenever there are distractors, not only when the schema is too long to fit.

**Retrieval recovers most of the loss, and the retriever matters little.** BM25, MiniLM and the fine-tuned model, all with join expansion, give 61.5%, 62.1% and 62.7%, and no pair is significantly different (p from 0.25 to 0.62). The fine-tuned model's retrieval lead over BM25 is significant (880 against 832 questions complete), but it does not carry through: on the 63 questions BM25 leaves incomplete, the SQL model gets only 19% right even with its own schema, so recovering those tables rarely turns into a right answer. The bottleneck has moved from retrieval to the SQL model.

**The remaining gap is distractors inside the top 5.** On BM25's complete questions, accuracy is 65.7% with the top 5 and 70.1% with the own schema. A question needs 1.5 tables on average, so 3 or 4 of the 5 are from other databases, chosen because they look like the right ones. They still cause 65 catalog errors. Two ways to close this gap: a smaller or adaptive k (keep tables above a score threshold), or a SQL model trained with distractor tables in its prompts.

**Fewer tables helps even on small schemas.** The gold tables alone give 70.6%, above the own schema's 66.5% (55 gained, 18 lost, p < 0.001). Spider databases have 4 tables on average, so even they contain distractors for a 0.8B model.

### The browser demo

The demo uses BM25 with join expansion (`web/retrieve.js`, a port of the Python code checked against it on 60 questions), since it needs no model download and is as good as the embedding models for SQL accuracy here. The open question was the default: prune always, or only when the schema is too long for the context. The results settle it for pruning by default: the full 40-table schema fits the context and still loses to BM25's top 5 by 7.5 points (111 gained, 44 lost). The demo keeps its rule: with more than 5 uploaded tables it sends the 5 best-matching ones, the checkbox is on by default, and the page shows which tables it used so a user can switch pruning off when a needed table was dropped. With 5 tables or fewer nothing changes. Between 6 and about 40 tables nothing was measured; the gold-table result suggests pruning still helps there.

## What this means for the next steps

- **Join expansion.** Done; see [Join expansion](#join-expansion).
- **Fine-tuning (Step 3).** Done; see [Fine-tuning](#fine-tuning). The model is published as `bhargavis/schema-retrieval-bge-small`.
- **Text-to-SQL (Step 4).** Done; see [Text-to-SQL on wide schemas](#text-to-sql-on-wide-schemas). Pruning is on by default in the demo.
- **The SQL model, not the retriever.** With retrieval complete for 93 to 98% of questions, the gap to the gold tables (62% against 71%) is mostly distractors in the top 5 and questions the model fails anyway. Training the SQL model with distractor tables in its prompts, or with RL on such prompts, is a more direct fix than a better retriever.
- **k.** Only k = 5 was run. A smaller k, or a score threshold, would cut distractors at the cost of some recall.
- **Columns.** Column retrieval is much weaker than table retrieval for every method (BM25 needs a median of 9 columns to cover a question, the embedding models 4). If the SQL model gets whole tables, this matters less. If it gets only columns, column retrieval needs its own work.
- **A less friendly test.** The Spider questions overstate lexical methods. Paraphrased questions that avoid schema words, or a schema with renamed tables, would show how much of the embedding models' lead is real.

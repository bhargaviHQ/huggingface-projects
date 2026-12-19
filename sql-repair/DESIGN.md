# sql-repair: design

## Problem

The duckdb-text2sql model (Qwen3.5-0.8B, run 2) answers about two thirds of Spider-DuckDB validation correctly with one greedy query. Many of its failures are queries that do not run: an unknown column, a missing GROUP BY, a function DuckDB does not have. In those cases the database says what is wrong, and DuckDB's messages are specific (an unknown column comes with "Candidate bindings" naming the columns that do exist). A person would read the message and fix the query. This project measures whether a 0.8B model can do the same.

## Question

Given its own failed query and what happened when it ran, how often does the model write a correct query in one, two or three more tries, and what does that cost compared with sampling several queries at once?

## Who would use the answer

Anyone running a small text-to-SQL model locally (the browser demo, a laptop) who has to decide how to spend a fixed budget of generated tokens: on repair rounds after a failure, on several samples up front, or on a bigger model.

## What the model may see

Only what is available at inference time. The repair loop never sees the gold query or the gold result.

| Outcome of a round | Feedback given | Round counted as |
|---|---|---|
| No SQL in the reply | "Reply with one DuckDB query in a sql code block." | failed, repair |
| Error (parser, binder, catalog, type, timeout, not a single SELECT) | First line of the error message, plus the candidate list if DuckDB gives one | failed, repair |
| Runs, no rows | "The query returned no rows." | suspicious, repair |
| Runs, at least one row | none | accepted, stop |

An empty result is treated as suspicious because a question rarely asks for nothing; how often the gold result is actually empty is measured, since repairing those turns right answers wrong.

The loop also stops when the model repeats a query it already wrote for this question (normalized with sqlglot): another round would get the same feedback.

## Measurements

- Execution accuracy after round 0 (the first query), 1, 2 and 3.
- Per question: fixed (wrong at round 0, right at the end), broken (right at round 0, wrong at the end), unchanged.
- Which kinds of first-round failure get fixed, using the error kinds from rl-study (`unknown_column`, `group_by`, `type_mismatch`, ...).
- Cost: prompt and generated tokens per question, and wall time on CPU.
- How many repair rounds were triggered by an empty result whose gold result was also empty.

## Comparison

The fair alternative is sampling. For each question, draw n queries at temperature 1, run them, drop the ones that fail or return nothing, and answer with the result set most queries agree on (execution-based self-consistency). It uses the same information (does the query run, is the result empty) with no extra prompt. Compare the two at the same number of generated tokens, not the same number of calls.

rl-study's GRPO scan gives a reason to expect sampling to be strong: for 946 of 1,000 training questions, at least one of 8 samples from run 2 was right.

## Sets and model

- Hand-written evaluation set (50 questions, `duckdb-text2sql/evals/baseline_v0.jsonl`): quick checks while building.
- Spider-DuckDB validation v2 (895 questions): the result.
- BIRD-DuckDB dev with hints (1,389) if Spider shows a gain: wider schemas, more type errors.
- Model: run 2 as the published `Q8_0` GGUF, on CPU with llama.cpp, greedy decoding with thinking off; the same setup the browser demo and the phase 0 baseline use. No GPU needed.

## Success and stopping rules

- Worth continuing: one repair round adds at least 3 points on Spider validation, and breaks fewer than a third as many questions as it fixes.
- Stop and write up a negative result: under 3 points after one round, or sampling beats repair at every token budget.
- Either way the per-kind breakdown is reported: if repair fixes unknown columns but nothing else, that is a finding about where feedback helps.

## Outcome (2026-12-18)

The stopping rule applies: one round of repair added 2 questions of 895 (0.2 points) in chat style and 3 (0.3 points) in single-prompt style, against the 3 points set above, and every question counted as fixed was right by accident. Prompted repair stops here; the numbers are in the [README](README.md).

The comparison went the other way: majority voting over 8 samples gets 637 questions right against 596 for the greedy answer. At equal cost (about 39 generated tokens per question), sampling one new query after a failure fixes 12 questions, repair 2 (chat) or 4 (single).

Next: confirm sampling after a failure on BIRD-DuckDB, then add it to the browser demo.

Two things changed while building it:

- A single-prompt style was added after the chat style fixed nothing on the 50 hand-written questions, in case the model only copied its own earlier turn. It repeats itself just as much.
- A repeated query is now kept as a round. It was dropped at first, which hid its tokens and undercounted the questions that got a repair.

## Prior work

Self-correction from execution feedback for text-to-SQL is not new: Self-Debugging (Chen et al., 2023) and the correction step of DIN-SQL (Pourreza and Rafiei, 2023) use it with large models. What is open is whether a 0.8B model fine-tuned only to write SQL can use the feedback, without training on repair examples, and whether it beats sampling at the same cost.

## Confirming the fallback on BIRD (planned 2026-12-19, before the samples exist)

Sampling only after a failed first query was tried after seeing the Spider results, on the same questions. BIRD-DuckDB dev with hints (1,389 questions) is the test on new ones. It reuses saved answers of run 2: the greedy predictions of duckdb-text2sql and the samples rl-study draws for pass@k.

- Setting, fixed in advance: 5 samples after a failure, as in the browser demo. The other sample counts are reported but not used to pick a better one.
- Known beforehand: the first query is right on 249 questions (17.9%). It fails on 579 and returns nothing on 230, so the fallback triggers on 809 (58.2%), against 169 of 895 (18.9%) on Spider. None of the 809 is right, so no question can be lost.
- Because nothing can be lost, a significance test says little. The fallback counts as confirmed if it adds at least 2 points (28 questions); Spider gave 4.0.
- Also reported: how often the retried answer is right when 3 or more samples agree and when fewer do, since the demo's warning relies on that.
- Difference from Spider: both the greedy answers and the samples come from the original model on a GPU, not from the `Q8_0` GGUF on CPU, and token counts were not saved.

### Result (2026-12-19)

Confirmed: 5 samples added 65 questions (4.7 points) and lost none; 60 of the 65 also match on the altered databases. The agreement rule did not carry over: 5 of 12 right with 3 or more samples in agreement, against 11 of 11 on Spider. Numbers in the [README](README.md).

## Out of scope for now

- Training on repair examples. If plain prompting fails, fine-tuning on (failed query, error, fixed query) triples built from rl-study's samples is the next step.
- Feedback that needs the gold result ("wrong number of rows"). It is not available at inference time.

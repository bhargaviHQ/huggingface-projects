---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- text-to-sql
- sql
- duckdb
- lora
datasets:
- bhargavis/spider-duckdb
- bhargavis/duckdb-text2sql-synth
---

# DuckDB text-to-SQL: Qwen3.5-0.8B LoRA

A LoRA adapter for [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) that turns an English question plus a database schema into a DuckDB query. It was trained only on examples whose SQL was verified by execution, and it is scored the same way: a prediction counts as correct only if it runs and returns the same rows as the reference query.

This is the second supervised fine-tuning run of [duckdb-text2sql](https://github.com/bhargaviHQ/huggingface-projects/tree/main/duckdb-text2sql) and the model of its v1.0 release; merged and converted to GGUF it is [bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf), which the [browser demo](https://huggingface.co/spaces/bhargavis/duckdb-text2sql) runs. A reinforcement learning stage (GRPO with an execution reward) continues from this adapter: [bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo). The [roadmap](https://github.com/bhargaviHQ/huggingface-projects/blob/main/duckdb-text2sql/ROADMAP.md) has what comes next.

## Results

Execution accuracy. The base model, the first run and this run were scored in the same session on the same questions (full precision, greedy decoding, thinking off). None of the evaluation databases were used for training.

| Evaluation set | Questions | Base | Run 1 | Run 2 (this version) |
|---|---|---|---|---|
| Hand-written questions over 4 DuckDB databases | 50 | 30.0% | 56.0% | 60.0% |
| Spider-DuckDB validation v2 (20 databases) | 895 | 33.2% | 66.3% | 66.5% |
| DuckDB-specific validation v2 (held-out `repos` database) | 220 | 3.6% | 80.5% | 84.1% |

Compared with the base model, most of the gain is SQL that runs: on Spider validation, queries that fail with an error dropped from 358 to 131.

Compared with run 1, which was trained on v1 of both datasets for 2 epochs:

- **Hard hand-written questions: 6 of 13**, up from 1 of 13 (the base model had 2).
- **Per-group ranking works**: "top N per group with ties broken by Z" 18 of 18 (run 1: 6), "the most X in each group" 9 of 9 (run 1: 0). Window functions and `QUALIFY` are used more, not less.
- **No `T1`/`T2` aliases.** Run 1 used them in 336 of 895 Spider answers; this run writes table names.
- **Spider validation is flat** (595 against 593 correct, with 63 questions gained and 61 lost).

## Known weaknesses

- **Wrong column names.** The most common error on Spider validation is a column that does not exist in the schema (90 of 131 errors), often a plausible name the question suggests (`pet_type` when the column is `pettype`). Removing the `T1`/`T2` aliases did not reduce these much (99 in run 1).
- **Some DuckDB list and struct questions got worse** than in run 1, which saw those examples twice as often: list membership returning rows 18 of 24 (run 1: 24), list membership after a join 0 of 8 (run 1: 2), struct field filters 1 of 6 (run 1: 4).
- **The DuckDB-specific number is optimistic.** Its validation questions come from the same templates as the training questions, on a new schema. It shows the adapter learned DuckDB's list, struct and `QUALIFY` syntax, not that it handles freely worded questions about them as well.
- The hand-written set has only 50 questions, so 2 points is one question. Each run used one seed.

## Versions

Each training run is a tag in this repository; `main` is the latest.

| Tag | Data | Training | Hand-written | Spider val v2 | DuckDB-specific val v2 |
|---|---|---|---|---|---|
| `run1` | Spider-DuckDB v1, synthetic v1 (7,707 examples) | 2 epochs | 56.0% | 66.3% | 80.5% |
| `run2` | Spider-DuckDB v2, synthetic v2 (7,827 examples) | 1 epoch | 60.0% | 66.5% | 84.1% |

To load a specific run, pass `revision="run1"` to `PeftModel.from_pretrained`. Run 1's own model card reported 62.7% and 89.1% on the v1 validation sets; the numbers above are both runs on the v2 sets.

## Usage

The adapter expects the same prompt it was trained with: the system prompt below, then `Schema:` followed by the `CREATE TABLE` statements, then `Question:`. Thinking must be off.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id, adapter_id = "Qwen/Qwen3.5-0.8B", "bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora"
tok = AutoTokenizer.from_pretrained(adapter_id)
model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float32)
model = PeftModel.from_pretrained(model, adapter_id).eval()

system = ("You are an expert data engineer who writes correct DuckDB SQL. "
          "Given a database schema and a question, reply with a single DuckDB SQL query "
          "in a ```sql code block and nothing else.")
schema = "CREATE TABLE artists(artist_id INTEGER, name VARCHAR, genres VARCHAR[]);"
question = "Which artists have 'jazz' among their genres?"

messages = [{"role": "system", "content": system},
            {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {question}"}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(prompt, return_tensors="pt", add_special_tokens=False)
out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

`AutoModelForCausalLM` loads only the text part of Qwen3.5 (about 752M parameters); the vision encoder is not needed. Tested with transformers 5.23.0 and peft 0.21.3.

## Training

| | |
|---|---|
| Data | Spider-DuckDB v2 train (6,195) plus the DuckDB-specific v2 train set repeated 4 times (1,632): 7,827 examples |
| Method | LoRA, r=16, alpha=32, dropout 0.05, on attention, linear-attention and MLP projections (10.2M trainable parameters) |
| Loss | Cross-entropy on the answer tokens only |
| Schedule | 1 epoch, 489 optimizer steps, batch 16, learning rate 2e-4 with 3% warmup and cosine decay |
| Precision | fp16 mixed precision with fp32 weights |
| Hardware | One Kaggle T4, about 40 minutes of training |

The training loss went from 0.95 to about 0.09 halfway through and ended at 0.06. Run 1 trained for 2 epochs and its loss dropped sharply at the start of the second, a sign of memorization; this run uses one.

`results/` in this repository has each run's configuration, loss history and every prediction with its status.

## License

Apache 2.0, the license of the base model. The training data is CC BY-SA 4.0 (Spider-DuckDB) and MIT (the DuckDB-specific set).

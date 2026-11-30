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

This is the first supervised fine-tuning run of [duckdb-text2sql](https://github.com/bhargaviHQ/huggingface-projects/tree/main/duckdb-text2sql). The [roadmap](https://github.com/bhargaviHQ/huggingface-projects/blob/main/duckdb-text2sql/ROADMAP.md) has what comes next.

## Results

Execution accuracy, base model and adapter evaluated in the same setup (full precision, greedy decoding, thinking off). None of the evaluation databases were used for training.

| Evaluation set | Questions | Base | With adapter |
|---|---|---|---|
| Hand-written questions over 4 DuckDB databases | 50 | 30.0% | 56.0% |
| Spider-DuckDB validation (20 databases, random sample) | 300 | 31.0% | 62.7% |
| DuckDB-specific validation (held-out `repos` database) | 193 | 3.1% | 89.1% |

Most of the gain is SQL that runs: on Spider validation, queries that fail with an error dropped from 124 to 59. On the hand-written set, the database with `LIST` columns went from 8% to 67%, and easy questions from 58% to 100%.

## Known weaknesses

- **Hard questions did not improve** (2 of 13 before, 1 of 13 after). The adapter picked up the style of Spider's reference SQL: short, flat queries with `T1`/`T2` aliases. It rarely uses window functions or `QUALIFY` now, so "top N per group" and "most X per Y with ties broken by Z" questions often come back as a plain `ORDER BY`.
- **Spider-style aliases cause errors.** Answers that use `T1`/`T2` aliases are correct 35% of the time (49 of 138), and most remaining errors are a column attached to the wrong alias.
- **The DuckDB-specific number is optimistic.** Its validation questions come from the same templates as the training questions, on a new schema. It shows the adapter learned DuckDB's list, struct and `QUALIFY` syntax, not that it handles freely worded questions about them as well.
- The hand-written set has only 50 questions, so 2 points is one question. This is a single training run with one seed.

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
| Data | Spider-DuckDB train (6,339) plus the DuckDB-specific train set repeated 4 times (1,368): 7,707 examples |
| Method | LoRA, r=16, alpha=32, dropout 0.05, on attention, linear-attention and MLP projections (10.2M trainable parameters) |
| Loss | Cross-entropy on the answer tokens only |
| Schedule | 2 epochs, 963 optimizer steps, batch 16, learning rate 2e-4 with 3% warmup and cosine decay |
| Precision | fp16 mixed precision with fp32 weights |
| Hardware | One Kaggle T4, about 80 minutes of training |

The training loss dropped sharply at the start of the second epoch (from about 0.08 to 0.04), a sign the model began memorizing examples it had already seen. Validation accuracy was still far above the base model, but a single epoch may do as well.

`results/` in this repository has the run's configuration, loss history and every prediction with its status.

## License

Apache 2.0, the license of the base model. The training data is CC BY-SA 4.0 (Spider-DuckDB) and MIT (the DuckDB-specific set).

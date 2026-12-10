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
- grpo
datasets:
- bhargavis/spider-duckdb
---

# DuckDB text-to-SQL: Qwen3.5-0.8B LoRA, GRPO

A LoRA adapter for [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) that turns an English question plus a database schema into a DuckDB query. It is the supervised run 2 adapter of [duckdb-text2sql](https://github.com/bhargaviHQ/huggingface-projects/tree/main/duckdb-text2sql), trained further with reinforcement learning (GRPO): for each question the model wrote 8 queries, each was run, and the model was pushed towards the ones whose result matched the reference query's.

It is published with the project's v1.1 release. The [GGUF](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf) and the [browser demo](https://huggingface.co/spaces/bhargavis/duckdb-text2sql) still use run 2.

## Results

Execution accuracy: a prediction counts only if it runs and returns the same rows as the reference query. Run 2 and this adapter were scored in the same session on the same questions (full precision, greedy decoding, thinking off). None of the evaluation databases were used for training.

| Evaluation set | Questions | Run 2 | GRPO (this adapter) | Gained | Lost |
|---|---|---|---|---|---|
| Hand-written questions over 4 DuckDB databases | 50 | 60.0% | 60.0% | 0 | 0 |
| Spider-DuckDB validation v2 (20 unseen databases) | 895 | 66.0% | 68.4% | 48 | 27 |
| DuckDB-specific validation v2 (held-out `repos` database) | 220 | 85.5% | 85.9% | 5 | 4 |

- **Spider validation improves** by 2.4 points. On the 75 questions where the two adapters disagree, an exact McNemar test gives p = 0.02, so this is unlikely to be noise from that evaluation. Training used one seed, so the run-to-run spread is not measured.
- **The other sets do not move.** The hand-written questions are the best test of transfer to new wording, and they are unchanged.
- **Made-up column names are not reduced** (92 to 91 errors on Spider validation), although they were the main target. What fell were references to tables that are not in the query or not in the schema (17 to 10), failed type conversions (10 to 4) and wrong results (165 to 156).
- Run 2 scored 66.5% on Spider validation in its own evaluation and 66.0% here; the table compares both adapters from the same session.

## Known weaknesses

The ones listed for [run 2](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora) still apply: wrong column names are the most common error on unseen schemas, some DuckDB list and struct question types are weaker than in run 1, and the DuckDB-specific validation set shares templates with its training set. The hand-written set has only 50 questions, so 2 points is one question.

## Usage

The same prompt as run 2: the system prompt below, then `Schema:` followed by the `CREATE TABLE` statements, then `Question:`. Thinking must be off.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id, adapter_id = "Qwen/Qwen3.5-0.8B", "bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo"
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

The adapter holds the full LoRA weights, so it loads on the base model directly; run 2 is not needed.

## Training

| | |
|---|---|
| Start | Run 2 LoRA (r=16, alpha=32, on attention, linear-attention and MLP projections) |
| Data | 553 Spider-DuckDB v2 training questions on which run 2's 8 samples disagreed (from a scan of 1,000; 393 were always right and 54 never) |
| Method | GRPO (TRL's `GRPOTrainer`), 8 samples per question at temperature 1.0, no KL penalty (`beta` 0) |
| Reward | 1.0 if the query returns the reference rows, 0.1 if it runs but returns other rows, 0 if it fails; queries run in a read-only sandbox with a timeout |
| Schedule | One pass, 138 steps of 4 questions (32 samples), learning rate 1e-5 |
| Precision | fp16 mixed precision; 131 of 138 steps had finite gradients (fp16 skips steps while its gradient scale settles) |
| Hardware | One Kaggle T4, 74 minutes of training |

The mean reward per step rose from 0.68 over the first quarter of training to 0.77 over the last. `results/` in this repository has the scan, the run's configuration and history, and every prediction of both adapters with its status.

## License

Apache 2.0, the license of the base model. The training data is CC BY-SA 4.0 (Spider-DuckDB).

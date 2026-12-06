---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
pipeline_tag: text-generation
language:
- en
tags:
- text-to-sql
- sql
- duckdb
- gguf
- llama.cpp
datasets:
- bhargavis/spider-duckdb
- bhargavis/duckdb-text2sql-synth
---

# DuckDB text-to-SQL: Qwen3.5-0.8B GGUF

[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) with the `run2` LoRA adapter from [bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora](https://huggingface.co/bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora) merged in, converted to GGUF for llama.cpp. It turns an English question plus a database schema into a DuckDB query, and runs on a CPU.

| File | Size |
|---|---|
| `duckdb-text2sql-qwen3.5-0.8b-run2-Q8_0.gguf` | 812 MB |

## Results

Execution accuracy on 50 hand-written questions over four DuckDB databases (a prediction counts only if it runs and returns the reference rows), llama.cpp on CPU, thinking off, temperature 0:

| Model | Overall | Hard (13) |
|---|---|---|
| Base Qwen3.5-0.8B, `Q4_K_M` | 30.0% | 0 |
| This model, full precision on GPU | 60.0% | 6 |
| This model, `Q8_0` (this file) | 60.0% | 6 |
| This model, `Q4_K_M` (not published) | 46.0% | 3 |

`Q8_0` matches the full-precision result. 4-bit loses 7 of the questions the fine-tuning gained, so only `Q8_0` is published. Results on larger evaluation sets and the known weaknesses (mainly made-up column names on unfamiliar schemas) are in the adapter's model card.

## Usage

Use the same system prompt as in training, and turn thinking off:

```bash
llama-server -m duckdb-text2sql-qwen3.5-0.8b-run2-Q8_0.gguf -c 8192 --jinja --reasoning off
```

System message:

~~~
You are an expert data engineer who writes correct DuckDB SQL. Given a database schema and a question, reply with a single DuckDB SQL query in a ```sql code block and nothing else.
~~~

User message:

```
Schema:
CREATE TABLE singer(singer_id INTEGER, name VARCHAR, genres VARCHAR[]);

Question: Which singers have 'jazz' among their genres?
```

Model-written SQL should run read-only and sandboxed; see `src/text2sql/compare.py` in the [code repository](https://github.com/bhargaviHQ/huggingface-projects/tree/main/duckdb-text2sql) for the setup used here.

## How it was made

```bash
scripts/export_gguf.sh ~/models/run2 bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora@run2 Q8_0
```

The script merges the adapter into the base model in fp32, converts it with llama.cpp's `convert_hf_to_gguf.py` to f16 and quantizes to `Q8_0`.

## License

Apache 2.0, the license of the base model. The training data is CC BY-SA 4.0 (Spider-DuckDB) and MIT (the DuckDB-specific set).

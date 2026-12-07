"""Data for the browser demo in web/: the model (wllama, llama.cpp compiled to WebAssembly) and DuckDB
(duckdb-wasm) both run in the visitor's browser, so it can be hosted as a free static Space.

    uv run python -m text2sql.web_demo web/data

writes web/data/manifest.json and one Parquet file per table. The browser's DuckDB is an older
release than the Python one, so the databases are rebuilt there from the schema and the Parquet
files instead of opening .duckdb files. The manifest also carries the exact training prompt, split
around the question, so the page does not have to rebuild the chat template, and the same prompt
split around both schema and question, for tables the visitor loads from their own files.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import duckdb

from .demo import EXAMPLES, MAX_ROWS, MAX_NEW_TOKENS, MODEL_FILE, MODEL_REPO
from .prompt import SYSTEM, user_prompt
from .schemas import build_all, schema_ddl

# Qwen3.5 chat template with thinking off, as used in training (sft.prompt_text)
PROMPT_START = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
PROMPT_END = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QUESTION = "\x00"  # placeholder used to split user_prompt around the question
SCHEMA = "\x01"  # placeholder used to split it around the schema


def prompt_parts(schema: str) -> tuple[str, str]:
    """The prompt before and after the question; before + question + after is the training prompt."""
    head, tail = (PROMPT_START + user_prompt(schema, QUESTION) + PROMPT_END).split(QUESTION)
    return head, tail


def prompt_template() -> dict[str, str]:
    """The prompt split around schema and question, for schemas built in the browser:
    before_schema + schema + before_question + question + after_question is the training prompt."""
    before_question, after_question = (PROMPT_START + user_prompt(SCHEMA, QUESTION) + PROMPT_END).split(QUESTION)
    before_schema, before_question = before_question.split(SCHEMA)
    return {"before_schema": before_schema, "before_question": before_question, "after_question": after_question}


def build(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model_url": f"https://huggingface.co/{MODEL_REPO}/resolve/main/{MODEL_FILE}",
        "max_rows": MAX_ROWS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "stop": ["<|im_end|>"],
        "prompt": prompt_template(),
        "databases": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, path in build_all(Path(tmp)).items():
            schema = schema_ddl(path)
            head, tail = prompt_parts(schema)
            tables = []
            with duckdb.connect(str(path), read_only=True) as con:
                for (table,) in con.execute("SELECT table_name FROM duckdb_tables() ORDER BY table_name").fetchall():
                    file = f"{name}/{table}.parquet"
                    (out_dir / name).mkdir(exist_ok=True)
                    con.execute(f"COPY {table} TO '{out_dir / file}' (FORMAT parquet)")
                    tables.append({"name": table, "file": file})
            manifest["databases"][name] = {"schema": schema, "tables": tables, "prompt_head": head,
                                           "prompt_tail": tail, "examples": EXAMPLES[name]}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("web/data")
    m = build(out)
    print(f"wrote {out}/manifest.json and {sum(len(d['tables']) for d in m['databases'].values())} tables")

"""The real Qwen3.5 tokenizer and a tiny random model, from the tests of ../duckdb-text2sql."""

import importlib.util
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "duckdb-text2sql/tests/conftest.py"


def tiny_model():
    spec = importlib.util.spec_from_file_location("text2sql_conftest", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    unwrap = lambda f: getattr(f, "__wrapped__", None) or f._get_wrapped_function()  # noqa: E731
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    return unwrap(module.tiny)(tok), tok

"""Embedding baselines: rank tables and columns by cosine similarity to the question.

    uv run --group embed python -m schema_retrieval.evaluate --retriever bge-small --set wide10_validation

Each table is written as a short sentence from its schema, such as
"singer: singer id, name, country, song name, song release year, age, is male", and each column
as "singer age". Words come from the same identifier splitting as the lexical baselines, without
stemming, since the models have their own tokenizers. The question and the texts are embedded with
an off-the-shelf model on CPU, without fine-tuning. A column's score is its own similarity plus
half its table's, as in the BM25 baseline.

Models are pinned by commit, like the dataset. A fine-tuned model (schema_retrieval.train) is
loaded from a folder or Hub repository with `--model-path`, with the query prompt saved in it. sentence-transformers is in the optional `embed`
dependency group, so the default install and CI do not pull in torch; tests use a fake encoder.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .lexical import _CAMEL, _WORD, _Cached, _column_key
from .schema import Schema

Encoder = Callable[[Sequence[str]], list[list[float]]]


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str | None
    query_prefix: str = ""


MODELS = {
    # bge asks for an instruction in front of short retrieval queries; documents go in as they are
    "bge-small": Model("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
                       "Represent this sentence for searching relevant passages: "),
    "minilm": Model("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
}


def words(identifier: str) -> str:
    """'Song_release_year' -> 'song release year'."""
    return " ".join(p.lower() for chunk in _WORD.findall(identifier) for p in _CAMEL.split(chunk) if p)


def table_text(schema: Schema, key: str) -> str:
    t = schema.tables[key]
    return f"{words(t.name)}: " + ", ".join(words(c.name) for c in t.columns)


def column_text(schema: Schema, key: str, column: str) -> str:
    return f"{words(schema.tables[key].name)} {words(column)}"


def _normalize(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def load_encoder(model: Model, batch_size: int = 64) -> tuple[Encoder, str]:
    """A sentence-transformers model on CPU, pinned to `model.revision`, and its query prompt:
    `model.query_prefix`, or for a fine-tuned model the "query" prompt saved with it."""
    from sentence_transformers import SentenceTransformer  # optional dependency

    st = SentenceTransformer(model.repo, revision=model.revision, device="cpu")

    def encode(texts):
        return st.encode(list(texts), batch_size=batch_size, normalize_embeddings=True).tolist()

    return encode, model.query_prefix or st.prompts.get("query", "")


class EmbeddingRetriever(_Cached):
    TABLE_BONUS = 0.5

    def __init__(self, name: str, encoder: Encoder | None = None, query_prefix: str | None = None,
                 path: str | None = None):
        """A model from MODELS by `name`, or a fine-tuned one from `path` (a folder or a Hub
        repository) under that name; `encoder` replaces the model in tests."""
        super().__init__()
        self.name = name
        model = Model(path, None) if path else MODELS.get(name)
        saved_prefix = ""
        if encoder is None:
            if model is None:
                raise ValueError(f"unknown model {name!r}; known: {', '.join(MODELS)}")
            encoder, saved_prefix = load_encoder(model)
        self.encode = encoder
        self.query_prefix = query_prefix if query_prefix is not None else saved_prefix
        self._last: tuple[str, list[float]] | None = None

    def _build(self, schema):
        order = schema.table_names()
        col_keys = [(k, _column_key(k, c.name)) for k in order for c in schema.tables[k].columns]
        texts = [table_text(schema, k) for k in order]
        texts += [column_text(schema, k, key.split(".", 1)[1]) for k, key in col_keys]
        vecs = [_normalize(v) for v in self.encode(texts)]
        return order, vecs[: len(order)], col_keys, vecs[len(order):]

    def _query(self, question: str) -> list[float]:
        # rank_tables and rank_columns ask about the same question back to back
        if self._last is None or self._last[0] != question:
            self._last = (question, _normalize(self.encode([self.query_prefix + question])[0]))
        return self._last[1]

    def _table_scores(self, question, schema) -> dict[str, float]:
        order, tvecs, _, _ = self._get(schema)
        q = self._query(question)
        return {k: _dot(q, v) for k, v in zip(order, tvecs)}

    def rank_tables(self, question, schema):
        scores = self._table_scores(question, schema)
        return sorted(scores, key=lambda k: -scores[k])

    def rank_columns(self, question, schema):
        _, _, col_keys, cvecs = self._get(schema)
        q = self._query(question)
        tscores = self._table_scores(question, schema)
        scored = [(_dot(q, v) + self.TABLE_BONUS * tscores[t], i, key)
                  for i, ((t, key), v) in enumerate(zip(col_keys, cvecs))]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [key for _, _, key in scored]

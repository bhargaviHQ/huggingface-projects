"""Lexical baselines: rank tables and columns by the words they share with the question.

Both retrievers read only the schema (table and column names), never the data, the same
information a text-to-SQL prompt has.

- keyword: counts question words that appear in a table's name (weight 2) or its column names
  (weight 1). Ties keep schema order.
- bm25: Okapi BM25 with two fields per table, scored separately and added: the table's name
  (weight 2) and its column names. With one field, a short link table such as
  `singer_in_concert` beats `singer` on the word "singer" just for being shorter. Each column is
  a document of its own name, and gets half its table's (normalised) score on top. Document
  frequencies come from the schema being searched, so a word that every table has (`id`, `name`)
  counts for little in a wide schema.

For columns, words that repeat the table's name are left out: `singer.singer_id` should not
match "singers" better than `singer.age` matches "age".

Names are split the way people write them: `Song_release_year`, `songReleaseYear` and
`song release year` all give `song release year`. Words are lower-cased and plurals cut back with
a small suffix rule, which is enough for Spider's English names; a stemmer is not worth a
dependency here. Questions also get each pair of adjacent words joined into one, for compound
table names (`Highschooler`), the most missed table in the first error analysis.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .schema import Schema

STOPWORDS = frozenset(
    "a an and are as at be by did do does each for from had has have how i in is it its list me "
    "of on or show than that the their them there these they this those to was were what when "
    "where which who whose with all any give find return tell".split()
)

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD = re.compile(r"[A-Za-z0-9]+")


def stem(word: str) -> str:
    """Plural to singular for common English endings: cities -> city, classes -> class, songs -> song."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "shes", "ches", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Words of a question or identifier, split on case changes and punctuation, stemmed, no stopwords."""
    words = []
    for chunk in _WORD.findall(text):
        for part in _CAMEL.split(chunk):
            w = part.lower()
            if w and w not in STOPWORDS:
                words.append(stem(w))
    return words


def query_tokens(text: str) -> list[str]:
    """Question words plus each adjacent pair written as one word, so "high schoolers" also gives
    `highschooler` and can match a table named Highschooler. Schema names are not joined."""
    words = tokenize(text)
    return words + [a + b for a, b in zip(words, words[1:])]


def _column_key(table: str, column: str) -> str:
    return f"{table}.{column.lower()}"


class _Cached:
    """Builds the per-schema index once; evaluate() reuses one Schema object per database."""

    def __init__(self):
        self._index: dict[int, tuple[Schema, object]] = {}

    def _get(self, schema: Schema):
        hit = self._index.get(id(schema))
        if hit is None or hit[0] is not schema:
            hit = (schema, self._build(schema))
            self._index[id(schema)] = hit
        return hit[1]

    def _build(self, schema: Schema):
        raise NotImplementedError


class KeywordRetriever(_Cached):
    name = "keyword"
    TABLE_WEIGHT = 2.0

    def _build(self, schema):
        tables = {}
        for key, t in schema.tables.items():
            cols = {c.name: set(tokenize(c.name)) for c in t.columns}
            tables[key] = (set(tokenize(t.name)), cols)
        return tables

    def _table_score(self, q: set[str], name: set[str], cols: dict[str, set[str]]) -> float:
        in_cols = set().union(*cols.values()) if cols else set()
        return self.TABLE_WEIGHT * len(q & name) + len(q & (in_cols - name))

    def rank_tables(self, question, schema):
        q = set(query_tokens(question))
        index = self._get(schema)
        order = schema.table_names()
        scores = {k: self._table_score(q, *index[k]) for k in order}
        return sorted(order, key=lambda k: -scores[k])  # stable: ties keep schema order

    def rank_columns(self, question, schema):
        q = set(query_tokens(question))
        index = self._get(schema)
        tables = self.rank_tables(question, schema)
        rank = {t: i for i, t in enumerate(tables)}
        cells = []
        for t in tables:
            name, cols = index[t]
            for i, c in enumerate(schema.tables[t].columns):
                own = len(q & (cols[c.name] - name))
                cells.append((own + 0.5 * len(q & name), rank[t], i, _column_key(t, c.name)))
        cells.sort(key=lambda x: (-x[0], x[1], x[2]))
        return [c[3] for c in cells]


class BM25:
    """Okapi BM25 over a fixed list of token lists."""

    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = (sum(self.len) / len(docs)) if docs else 0.0
        df = Counter(w for d in docs for w in set(d))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, length in zip(self.tf, self.len):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / self.avg) if self.avg else self.k1
            for w in query:
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out


class BM25Retriever(_Cached):
    name = "bm25"
    NAME_WEIGHT = 2.0  # table-name field against column-names field
    TABLE_BONUS = 0.5  # share of the table's normalised score added to each of its columns

    def _build(self, schema):
        order = schema.table_names()
        names, columns, col_keys, col_docs = [], [], [], []
        for k in order:
            t = schema.tables[k]
            name = tokenize(t.name)
            names.append(name)
            columns.append([w for c in t.columns for w in tokenize(c.name)])
            for c in t.columns:
                col_keys.append((k, _column_key(k, c.name)))
                col_docs.append([w for w in tokenize(c.name) if w not in name])
        return order, BM25(names), BM25(columns), col_keys, BM25(col_docs)

    def _table_scores(self, question, schema) -> dict[str, float]:
        order, names, columns, _, _ = self._get(schema)
        q = query_tokens(question)
        return {k: self.NAME_WEIGHT * n + c for k, n, c in zip(order, names.scores(q), columns.scores(q))}

    def rank_tables(self, question, schema):
        scores = self._table_scores(question, schema)
        return sorted(scores, key=lambda k: -scores[k])

    def rank_columns(self, question, schema):
        _, _, _, col_keys, cols = self._get(schema)
        tscores = self._table_scores(question, schema)
        top = max(tscores.values(), default=0.0) or 1.0
        cscores = cols.scores(query_tokens(question))
        scored = [(s + self.TABLE_BONUS * tscores[t] / top, i, key)
                  for i, ((t, key), s) in enumerate(zip(col_keys, cscores))]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [key for _, _, key in scored]

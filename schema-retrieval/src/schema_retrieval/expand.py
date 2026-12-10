"""Join expansion: after a retriever ranks tables, bring in the tables the top ones refer to.

The error analysis of the baselines (DESIGN.md) found that the largest group of gold tables no
retriever finds are parent tables reached through a key: "names of poker players" needs `people`,
since `poker_player` holds only `People_ID`, and the question never mentions people.

Spider-DuckDB's schemas have no foreign-key constraints, but keys follow one convention: a table's
key is its first column, and other tables refer to it by the same column name (`People_ID`,
`StuID`). So table A refers to table B when A has a column named like B's first column, and that
name looks like a key (`_id` or `_code` at the end, or `ID`, `Id` or `Code` after a lower-case
letter; a bare `id` is too common to mean anything). Not every database follows
this (car_1 uses `Maker` for `car_makers.Id`), and in a merged schema two databases can share a
key name, so the links are a guess. A link table whose first column is a key
(`has_pet(StuID, PetID)`) counts as owning that name too, so `student` refers to `has_pet`: by
accident, but it brings in the link table a question about students' pets needs.

`expand` rewrites a ranking: walking down the first `n` tables, the tables each one refers to are
moved up to just after it. The order of everything else is kept. Each moved table takes a slot, so
expansion can push a gold table out of the top k; the evaluation counts that.

The setting (n = 3, parents only) was chosen on a wide version of the training split, not on
validation. Also moving up link tables (a table that refers to two tables already placed, such as
`has_pet`) was tried there and lowered complete@5 slightly, so it is not included.
"""

from __future__ import annotations

import re

from .schema import Schema

_KEY = re.compile(r"(_id|_code)$", re.IGNORECASE)
_CAMEL_KEY = re.compile(r"[a-z](ID|Id|Code)$")  # StuID, MakeId, CountryCode


def is_key(column: str) -> bool:
    return bool(_KEY.search(column) or _CAMEL_KEY.search(column))


def references(schema: Schema) -> dict[str, set[str]]:
    """table -> tables it refers to, by the first-column naming convention."""
    owners: dict[str, set[str]] = {}
    for key, t in schema.tables.items():
        if t.columns and is_key(t.columns[0].name):
            owners.setdefault(t.columns[0].name.lower(), set()).add(key)
    refs: dict[str, set[str]] = {}
    for key, t in schema.tables.items():
        found = set()
        for c in t.columns:
            found |= owners.get(c.name.lower(), set())
        found.discard(key)
        refs[key] = found
    return refs


def expand(ranking: list[str], refs: dict[str, set[str]], n: int = 3) -> list[str]:
    """The ranking with each of the first `n` tables followed by the tables it refers to."""
    out: list[str] = []
    placed: set[str] = set()
    order = {t: i for i, t in enumerate(ranking)}
    for i, t in enumerate(ranking):
        group = [t] + (sorted(refs.get(t, ()), key=order.__getitem__) if i < n else [])
        for u in group:
            if u not in placed:
                out.append(u)
                placed.add(u)
    return out


class Expanded:
    """Any retriever, with its table ranking expanded along key links. Columns keep the base
    retriever's ranking."""

    def __init__(self, base, n: int = 3):
        self.base, self.n = base, n
        self.name = f"{base.name}+joins"
        self._refs: dict[int, tuple[Schema, dict[str, set[str]]]] = {}

    def _references(self, schema: Schema) -> dict[str, set[str]]:
        hit = self._refs.get(id(schema))
        if hit is None or hit[0] is not schema:
            hit = (schema, references(schema))
            self._refs[id(schema)] = hit
        return hit[1]

    def rank_tables(self, question, schema):
        ranking = self.base.rank_tables(question, schema)
        return expand(ranking, self._references(schema), self.n)

    def rank_columns(self, question, schema):
        if hasattr(self.base, "rank_columns"):
            return self.base.rank_columns(question, schema)
        return [f"{t}.{c.name.lower()}" for t in self.rank_tables(question, schema)
                for c in schema.tables[t].columns]

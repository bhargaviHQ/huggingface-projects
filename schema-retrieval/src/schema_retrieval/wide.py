"""Wide databases: several Spider databases merged into one schema.

Spider's validation databases have 4 tables on average (at most 11), so a retriever could return the
whole schema and lose nothing. Real warehouses are wider. Merging databases gives schemas of 20 or
40 tables where most tables are irrelevant to a given question but look like plausible answers.

Databases are only merged when their table names are disjoint, so every question's reference SQL
still runs unchanged on the merged schema and its gold labels stay the same. Which databases go
together is decided by a seeded shuffle, so the sets are reproducible.
"""

from __future__ import annotations

import random
from dataclasses import replace

from .data import Example
from .schema import Schema


def group_databases(schemas: dict[str, Schema], size: int, seed: int = 0) -> list[list[str]]:
    """Split databases into groups of up to `size` with no table name in common."""
    order = sorted(schemas)
    random.Random(seed).shuffle(order)
    groups: list[list[str]] = []
    names: list[set[str]] = []
    for db in order:
        tables = set(schemas[db].tables)
        for g, n in zip(groups, names):
            if len(g) < size and not tables & n:
                g.append(db)
                n |= tables
                break
        else:
            groups.append([db])
            names.append(set(tables))
    return [sorted(g) for g in groups]


def merge(schemas: list[Schema]) -> Schema:
    tables = [t for s in schemas for t in s.tables.values()]
    merged = Schema(tables)
    if len(merged) != len(tables):
        raise ValueError("table names overlap")
    return merged


def widen(examples: list[Example], size: int, seed: int = 0) -> list[Example]:
    """The same questions, each with the schema of its database's group instead of its own."""
    schemas = {e.db_id: Schema.from_ddl(e.schema) for e in examples}
    wide: dict[str, tuple[str, str]] = {}  # db_id -> (group name, merged DDL)
    for i, group in enumerate(group_databases(schemas, size, seed)):
        ddl = merge([schemas[db] for db in group]).ddl()
        for db in group:
            wide[db] = (f"wide{size}_{i:02d}", ddl)
    return [replace(e, db_id=wide[e.db_id][0], schema=wide[e.db_id][1]) for e in examples]

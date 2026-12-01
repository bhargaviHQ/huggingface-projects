"""Replace Spider's T1/T2 table aliases with table names.

Spider's gold SQL aliases every joined table as T1, T2, ... A model trained on it copies the habit,
and then often attaches a column to the wrong alias: the alias says nothing about which table it
stands for. After this rewrite a qualified column names its table (`department.name`), which the
model can check against the schema. A table used more than once in the same query (a self-join)
gets a numbered alias instead (`flights1`, `flights2`).

The rewrite only renames; callers still verify by execution that the result is unchanged.
"""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

_T_ALIAS = re.compile(r"^t\d+$", re.IGNORECASE)


def has_t_aliases(sql: str) -> bool:
    return bool(re.search(r"\bT\d+\.", sql, re.IGNORECASE))


def _new_names(scope: Scope) -> dict[str, str | None]:
    """{old alias: new alias, or None to drop the alias and use the table name} for one scope."""
    tables = {name: src for name, src in scope.sources.items() if isinstance(src, exp.Table)}
    counts: dict[str, int] = {}
    for src in tables.values():
        counts[src.name.lower()] = counts.get(src.name.lower(), 0) + 1
    taken = {name.lower() for name in scope.sources}
    out: dict[str, str | None] = {}
    used: dict[str, int] = {}
    for alias, src in sorted(tables.items(), key=lambda kv: kv[0].lower()):
        if not _T_ALIAS.match(alias):
            continue
        table = src.name
        if counts[table.lower()] == 1 and table.lower() not in taken:
            out[alias] = None
        else:
            k = used.get(table.lower(), 0)
            while True:
                k += 1
                candidate = f"{table}{k}"
                if candidate.lower() not in taken:
                    break
            used[table.lower()] = k
            taken.add(candidate.lower())
            out[alias] = candidate
    return out


def _source_name(scope: Scope, qualifier: str) -> str | None:
    """The source name in `scope` that `qualifier` refers to. DuckDB identifiers are
    case-insensitive, and Spider mixes `AS t2` with `T2.col`."""
    if qualifier in scope.sources:
        return qualifier
    return next((n for n in scope.sources if n.lower() == qualifier.lower()), None)


def _owner(scope: Scope, qualifier: str) -> tuple[Scope, str] | None:
    """Innermost scope (this one or an enclosing one) that defines `qualifier`, with its source name."""
    s: Scope | None = scope
    while s is not None:
        name = _source_name(s, qualifier)
        if name is not None:
            return s, name
        s = s.parent
    return None


def readable_aliases(sql: str, dialect: str = "duckdb") -> str:
    """Rewrite T1/T2-style aliases; returns the input unchanged if there are none or parsing fails."""
    if not has_t_aliases(sql):
        return sql
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
        scopes = traverse_scope(tree)
    except Exception:
        return sql
    plans = {id(s): _new_names(s) for s in scopes}
    if not any(plans.values()):
        return sql
    for s in scopes:
        for col in s.columns:
            q = col.table
            if not q:
                continue
            found = _owner(s, q)
            if found is None:
                continue
            owner, name = found
            if name in plans[id(owner)]:
                new = plans[id(owner)][name]
                col.set("table", exp.to_identifier(owner.sources[name].name if new is None else new))
    # tables last: column lookups above go through the scopes' alias names
    for s in scopes:
        for alias, new in plans[id(s)].items():
            table = s.sources[alias]
            table.set("alias", None if new is None else exp.TableAlias(this=exp.to_identifier(new)))
    return tree.sql(dialect=dialect)

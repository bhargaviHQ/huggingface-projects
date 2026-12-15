"""Right by accident: does a correct answer stay correct when the data changes?

An answer counts as correct when it returns the same rows as the gold query on the one database
the question comes with. Some do so by luck: a filter on the wrong column that happens to select the
same rows, a hard-coded value read off this data, or a missing ORDER BY on a table stored in the
right order. Test-suite accuracy (Zhong, Yu and Klein, 2020) catches these by running both queries
on other databases with the same schema. This module does a simpler version of that, with altered
copies of each database:

    shuffle   every table's rows stored in another order
    permute   each column's values permuted independently within its table: the same values (and so
              the same uniqueness), but different rows go together. Id-like columns whose values
              correspond one to one (an id and an external id for the same player) move together
    subset    about a fifth of each table's rows removed (not by default, see below)

A correct answer is robust if it still returns the gold query's rows on every copy where the gold
answer is determined. A copy is skipped for an answer when the gold query fails on it, or when a
LIMIT in either query cuts through tied rows there (then the right rows depend on tie-breaking).
On a question whose order matters, rows in another order count against the answer only if the gold
query has an ORDER BY and the answer has none; otherwise the difference is between tied rows.

Shuffle and permute keep foreign keys intact: permuting a column keeps its set of values, so every
key still points at an existing row. Subset does not: a removed row leaves keys elsewhere pointing at
nothing, and then an extra inner join that is harmless on consistent data drops rows. On the first
859 Spider questions sampled from the base model, 54 of the 95 distinct answers that failed some copy
failed only the subset copy, and the ones read were mostly such joins. So subset is a stricter
reading (the answer must not depend on the data being consistent), used only when asked for with
--kinds. With the default copies, 42 of the 2,092 correct samples (2.0%) were fragile; of six read,
five were right by accident (a hard-coded country code, a join that counts friendships instead of
students) and one was not: permute keeps single columns unique but can repeat a pair of values, so
COUNT(DISTINCT x) and COUNT(*) can differ on a copy where a two-column key is no longer unique.

    python -m rl_study.robust results/samples_base_<run_id>.jsonl [more files]

writes results/samples_base_<run_id>_robust.jsonl: the same records with, per sample, robust
true/false (null for answers that were not correct), n_correct_robust, and the failing copies of
each fragile answer. `report --robust` then computes pass@k from n_correct_robust.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from functools import lru_cache
from pathlib import Path

import duckdb
import sqlglot

from .score import CORRECT, normalize_sql

KINDS = ("shuffle", "permute", "subset")
DEFAULT_KINDS = ("shuffle", "permute")
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "variants"


# --------------------------------------------------------------------------- altered databases
def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def build_variant(src: Path, dst: Path, kind: str, seed: int) -> Path:
    """Write an altered copy of src to dst. Tables only, without constraints: every table is
    rebuilt from a query. One thread, so the stored row order follows the ORDER BY."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; choose from {KINDS}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    with duckdb.connect(str(tmp), config={"threads": 1}) as con:
        con.execute(f"ATTACH '{src}' AS src (READ_ONLY)")
        tables = [(s, t) for s, t in con.execute(
            "SELECT schema_name, table_name FROM duckdb_tables() WHERE database_name = 'src' ORDER BY 1, 2").fetchall()]
        for schema, table in tables:
            if schema != "main":
                con.execute(f"CREATE SCHEMA IF NOT EXISTS {_q(schema)}")
            source = f"src.{_q(schema)}.{_q(table)}"
            salt = "'" + table.replace("'", "''") + "'"  # in every hash, so each table is altered independently
            if kind == "shuffle":
                body = f"SELECT * FROM {source} ORDER BY hash(rowid, {seed}, {salt})"
            elif kind == "subset":
                body = f"SELECT * FROM {source} WHERE hash(rowid, {seed}, {salt}) % 5 <> 0"
            else:
                cols = [c for (c,) in con.execute(
                    "SELECT column_name FROM duckdb_columns() WHERE database_name = 'src' AND schema_name = ? "
                    "AND table_name = ? ORDER BY column_index", [schema, table]).fetchall()]
                # id-like columns that correspond one to one (an id and an external id for the same
                # thing) move together, so a join on either still finds the same rows
                groups = _key_groups(con, source, cols)
                parts = [f"(SELECT {', '.join(map(_q, g))} FROM {source} ORDER BY hash(rowid, {seed}, {salt}, {i}))"
                         for i, g in enumerate(groups)]
                body = f"SELECT {', '.join(map(_q, cols))} FROM " + " POSITIONAL JOIN ".join(parts)
            con.execute(f"CREATE TABLE {_q(schema)}.{_q(table)} AS {body}")
        con.execute("DETACH src")
    tmp.rename(dst)
    return dst


KEY_NAME = re.compile(r"(id|code|key)$", re.IGNORECASE)


def _key_groups(con, source: str, cols: list[str]) -> list[list[str]]:
    """Columns grouped for permuting: id-like columns (named ...id, ...code or ...key) whose values
    correspond one to one in this table share a group; every other column is a group of its own."""
    keys = [c for c in cols if KEY_NAME.search(c)]
    parent = {c: c for c in cols}

    def root(c):
        while parent[c] != c:
            c = parent[c]
        return c

    pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]]
    if pairs:
        # one to one: about as many distinct pairs as distinct values in either column. 1% slack for
        # dirty data (BIRD's Player_Attributes has 11,069 pairs of 11,060 and 11,062 ids); two
        # unrelated id columns form far more pairs than that
        exprs = ", ".join(f"count(DISTINCT ({_q(a)}, {_q(b)})) <= 1.01 * greatest(count(DISTINCT {_q(a)}), "
                          f"count(DISTINCT {_q(b)}))" for a, b in pairs)
        for (a, b), one_to_one in zip(pairs, con.execute(f"SELECT {exprs} FROM {source}").fetchone()):
            if one_to_one:
                parent[root(b)] = root(a)
    groups: dict[str, list[str]] = {}
    for c in cols:
        groups.setdefault(root(c), []).append(c)
    return list(groups.values())


def variants_for(db_path: str | Path, seeds: tuple[int, ...] = (1,), cache: Path = CACHE,
                 kinds: tuple[str, ...] = DEFAULT_KINDS) -> list[tuple[str, Path]]:
    """(name, path) of each altered copy of a database, built on first use and kept in cache."""
    src = Path(db_path)
    folder = cache / f"{src.stem}-{hashlib.sha1(str(src.resolve()).encode()).hexdigest()[:8]}"
    out = []
    for kind in kinds:
        for seed in seeds:
            path = folder / f"{kind}-{seed}.duckdb"
            if not path.exists():
                build_variant(src, path, kind, seed)
            out.append((f"{kind}-{seed}", path))
    return out


# --------------------------------------------------------------------------- checking answers
def _has_order_by(sql: str) -> bool:
    try:
        return sqlglot.parse_one(sql, read="duckdb").args.get("order") is not None
    except Exception:
        return False


@lru_cache(maxsize=4096)
def _gold(path: str, gold_sql: str, timeout_s: float) -> tuple | None:
    """Gold rows on a copy, or None when the gold answer is not determined there."""
    from text2sql.compare import run_query
    from text2sql.spider import limit_tie

    try:
        rows = run_query(Path(path), gold_sql, timeout_s=timeout_s, threads=1)
    except Exception:
        return None
    if limit_tie(gold_sql, Path(path)):
        return None
    return tuple(rows)


def check_answer(gold_sql: str, sql: str, ordered: bool, variants: list[tuple[str, Path]],
                 timeout_s: float = 10.0) -> dict[str, str]:
    """Outcome on each copy: ok, differs, order, error, or skipped (gold not determined there)."""
    from text2sql.compare import results_match, run_query
    from text2sql.spider import limit_tie

    out = {}
    for name, path in variants:
        gold = _gold(str(path), gold_sql, timeout_s)
        if gold is None:
            out[name] = "skipped"
            continue
        gold = list(gold)
        try:
            pred = run_query(path, sql, timeout_s=timeout_s, threads=1, sandbox=True, max_rows=len(gold) + 1)
        except Exception:
            out[name] = "error"
            continue
        if results_match(gold, pred, ordered):
            out[name] = "ok"
        elif limit_tie(sql, path):
            out[name] = "skipped"
        elif ordered and results_match(gold, pred, False):
            # same rows in another order: a missing ORDER BY, or ties broken another way
            out[name] = "order" if _has_order_by(gold_sql) and not _has_order_by(sql) else "skipped"
        else:
            out[name] = "differs"
    return out


def is_robust(outcomes: dict[str, str]) -> bool:
    return all(v in ("ok", "skipped") for v in outcomes.values())


def check_record(rec: dict, ex: dict, variants: list[tuple[str, Path]], timeout_s: float = 10.0) -> dict:
    """The sample record with robust per sample, n_correct_robust and the fragile answers' outcomes.
    Each distinct correct answer (after normalize_sql) is checked once."""
    verdicts: dict[str, dict[str, str]] = {}
    robust = []
    for sql, status in zip(rec["sqls"], rec["statuses"]):
        if status != CORRECT:
            robust.append(None)
            continue
        key = normalize_sql(sql)
        if key not in verdicts:
            verdicts[key] = check_answer(ex["gold_sql"], sql, ex["ordered"], variants, timeout_s)
        robust.append(is_robust(verdicts[key]))
    fragile = {k: {n: o for n, o in v.items() if o not in ("ok", "skipped")}
               for k, v in verdicts.items() if not is_robust(v)}
    return {**rec, "robust": robust, "n_correct_robust": sum(r is True for r in robust), "fragile": fragile}


def check_file(path: Path, seeds: tuple[int, ...] = (1,), timeout_s: float = 10.0, cache: Path = CACHE,
               examples: dict[tuple[str, str], dict] | None = None, kinds: tuple[str, ...] = DEFAULT_KINDS,
               log=print) -> Path:
    from .data import load_set

    recs = [json.loads(line) for line in path.read_text().splitlines()]
    if examples is None:
        examples = {(name, ex["id"]): ex for name in sorted({r["set"] for r in recs}) for ex in load_set(name)}
    out = path.with_name(path.stem + "_robust.jsonl")
    t0, correct, robust = time.time(), 0, 0
    with open(out, "w") as f:
        for i, rec in enumerate(recs, 1):
            ex = examples[(rec["set"], rec["id"])]
            checked = check_record(rec, ex, variants_for(ex["db_path"], seeds, cache, kinds), timeout_s) \
                if rec["n_correct"] else {**rec, "robust": [None] * rec["n"], "n_correct_robust": 0, "fragile": {}}
            correct += rec["n_correct"]
            robust += checked["n_correct_robust"]
            f.write(json.dumps(checked) + "\n")
            if i % 100 == 0 or i == len(recs):
                log(f"{path.name}: {i}/{len(recs)} questions, {robust}/{correct} correct samples robust, "
                    f"{time.time() - t0:.0f}s")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="samples_<label>_<run_id>.jsonl files")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1], help="one altered copy of each kind per seed")
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(DEFAULT_KINDS))
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--cache", type=Path, default=CACHE, help="where the altered databases are kept")
    args = ap.parse_args()
    for p in args.files:
        print("wrote", check_file(p, tuple(args.seeds), args.timeout, args.cache, kinds=tuple(args.kinds)))


if __name__ == "__main__":
    main()

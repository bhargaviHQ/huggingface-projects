"""Convert the BIRD dev set (SQLite) into an execution-verified DuckDB text-to-SQL eval set.

Same verification as spider.py (transpile with sqlglot, keep a query only if DuckDB returns the
same result as SQLite, reject LIMITs that cut through ties, make T1/T2 aliases readable), with two
differences:
  - BIRD databases are large (up to 600 MB), so column types are inferred with SQL over the whole
    column and rows are copied in batches instead of being loaded into memory at once;
  - each example keeps BIRD's `evidence` (a hint that maps question terms to columns or formulas)
    and `difficulty`, so evaluation can run with or without the hint in the prompt.

Only the dev split is converted (BIRD's test set is hidden). It is written as `validation`.

Run: python -m text2sql.bird      (expects data/raw/bird/dev_20240627, see README)

--text-numbers also rewrites SQLite's implicit conversions between text and numbers
(spider.fix_text_numbers). It is off by default, so the build stays the published v1.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import duckdb
import pyarrow as pa

from .schemas import schema_ddl
from .spider import (_NUMERIC_DECL, Result, _arrow_column, _infer_type, _q, _sqlite_connect,
                     duckdb_schema, verify_example)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "bird" / "dev_20240627"
OUT = ROOT / "data" / "processed" / "bird_duckdb"
SPLIT = "validation"
BATCH_ROWS = 50_000

# one stand-in value per SQLite storage class, so spider._infer_type decides the DuckDB type
_SAMPLE = {"integer": 1, "real": 1.0, "blob": b"", "text": "x"}


def column_storage_classes(con, table: str, column: str, declared: str) -> set[str]:
    """SQLite storage classes present in a column, ignoring NULLs (and blank strings in a column
    declared numeric, which _infer_type treats as missing values)."""
    col = _q(column)
    where = f"{col} IS NOT NULL"
    if any(t in declared.upper() for t in _NUMERIC_DECL):
        where += f" AND NOT (typeof({col}) = 'text' AND trim({col}) = '')"
    rows = con.execute(f"SELECT DISTINCT typeof({col}) FROM {_q(table)} WHERE {where}").fetchall()
    return {r[0] for r in rows}


def copy_sqlite_to_duckdb(sqlite_path: Path, duck_path: Path, batch_rows: int = BATCH_ROWS) -> None:
    """Streaming version of spider.copy_sqlite_to_duckdb: same type rules, bounded memory."""
    src = _sqlite_connect(sqlite_path)
    duck_path.unlink(missing_ok=True)
    with duckdb.connect(str(duck_path)) as dst:
        tables = [r[0] for r in src.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        for table in tables:
            cols = src.execute(f"PRAGMA table_info({_q(table)})").fetchall()  # cid,name,type,...
            types = [_infer_type(c[2] or "", [_SAMPLE[k] for k in sorted(
                column_storage_classes(src, table, c[1], c[2] or ""))]) for c in cols]
            dst.execute(f"CREATE TABLE {_q(table)} "
                        f"({', '.join(f'{_q(c[1])} {t}' for c, t in zip(cols, types))})")
            cur = src.execute(f"SELECT * FROM {_q(table)}")
            while rows := cur.fetchmany(batch_rows):
                arrow = pa.table([_arrow_column([r[i] for r in rows], t) for i, t in enumerate(types)],
                                 names=[f"c{i}" for i in range(len(cols))])
                dst.register("src_rows", arrow)
                dst.execute(f"INSERT INTO {_q(table)} SELECT * FROM src_rows")
                dst.unregister("src_rows")
    src.close()


def build(raw: Path = RAW, out: Path = OUT, text_numbers: bool = False) -> dict:
    db_out = out / "databases"
    db_out.mkdir(parents=True, exist_ok=True)
    examples = json.loads((raw / "dev.json").read_text())
    results: list[tuple[Result, dict]] = []
    seen, schemas = set(), {}
    for ex in examples:
        db_id = ex["db_id"]
        sqlite_path = raw / "dev_databases" / db_id / f"{db_id}.sqlite"
        duck_path = db_out / f"{db_id}.duckdb"
        if db_id not in schemas:
            if not duck_path.exists():
                copy_sqlite_to_duckdb(sqlite_path, duck_path)
            schemas[db_id] = duckdb_schema(duck_path)
        r = verify_example(f"bird_dev_{ex['question_id']:04d}", db_id, ex["question"], ex["SQL"],
                           sqlite_path, duck_path, schemas[db_id], text_numbers)
        key = (db_id, " ".join(r.question.lower().split()), ex["evidence"].strip())
        if r.status == "verified" and key in seen:
            r.status = "duplicate"
        seen.add(key)
        results.append((r, ex))
    _write(out, results)
    verified = [(r, ex) for r, ex in results if r.status == "verified"]
    report = {SPLIT: {
        "total": len(results),
        "status": dict(Counter(r.status for r, _ in results).most_common()),
        "verified_by_difficulty": dict(Counter(ex["difficulty"] for _, ex in verified)),
        "total_by_difficulty": dict(Counter(ex["difficulty"] for _, ex in results)),
        "verified_by_method": dict(Counter(r.method for r, _ in verified)),
        "verified_with_rewrite": dict(Counter(w for r, _ in verified for w in r.rewrites)),
    }}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def _write(out: Path, results: list[tuple[Result, dict]]) -> None:
    schemas: dict[str, str] = {}
    rows = []
    for r, ex in results:
        if r.status != "verified":
            continue
        schema = schemas.setdefault(r.db_id, schema_ddl(out / "databases" / f"{r.db_id}.duckdb"))
        rows.append({"id": r.id, "db_id": r.db_id, "question": r.question,
                     "evidence": ex["evidence"].strip(), "difficulty": ex["difficulty"],
                     "sql": r.sql, "schema": schema, "ordered": r.ordered, "source": "bird",
                     "transpile_method": r.method, "rewrites": r.rewrites,
                     "original_sqlite_sql": r.sqlite_sql, "num_rows": r.num_rows})
    with open(out / f"{SPLIT}_rejected.jsonl", "w") as f:
        for r, ex in results:
            if r.status != "verified":
                f.write(json.dumps({**asdict(r), "difficulty": ex["difficulty"]}) + "\n")
    jsonl = out / f"{SPLIT}.jsonl"
    jsonl.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with duckdb.connect() as con:
        con.execute(f"COPY (SELECT * FROM read_json('{jsonl}', format='newline_delimited')) "
                    f"TO '{out / f'{SPLIT}.parquet'}' (FORMAT parquet)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--text-numbers", action="store_true", help="recover queries that rely on SQLite's "
                    "implicit conversions between text and numbers (not in v1)")
    args = ap.parse_args()
    t0 = time.time()
    print(json.dumps(build(out=args.out, text_numbers=args.text_numbers), indent=2))
    print(f"done in {time.time() - t0:.0f}s, output: {args.out}")

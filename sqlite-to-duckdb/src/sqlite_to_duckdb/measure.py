"""Run the converter on every Spider and BIRD query and count the outcomes.

    python -m sqlite_to_duckdb.measure                  # all sets, results/limits.jsonl
    python -m sqlite_to_duckdb.measure --limit 50       # a quick check
    python -m sqlite_to_duckdb.report                   # the README tables from results/limits.jsonl

Each query goes through verify.verify, as in the Space: plain, typed and qualified conversions in turn,
compared with SQLite's rows. The SQLite databases are the raw Spider and BIRD files in
../duckdb-text2sql/data/raw; the DuckDB copies are the ones the dataset builds made (Spider with
copy_sqlite_to_duckdb, as the Space does; BIRD with bird.py's SQL copy, since its files are too
large to copy row by row in Python). Databases are spread over worker processes.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "duckdb-text2sql" / "data"
RESULTS = ROOT / "results"
SPIDER_RAW = DATA / "raw" / "spider_data"
BIRD_RAW = DATA / "raw" / "bird" / "dev_20240627"

# name: (questions file, SQLite folder, DuckDB folder, key of the SQL in the questions file)
SETS = {
    "spider_train": (SPIDER_RAW / "train_spider.json", SPIDER_RAW / "database",
                     DATA / "processed" / "spider_duckdb" / "databases", "query"),
    "spider_dev": (SPIDER_RAW / "dev.json", SPIDER_RAW / "database",
                   DATA / "processed" / "spider_duckdb" / "databases", "query"),
    "bird_dev": (BIRD_RAW / "dev.json", BIRD_RAW / "dev_databases",
                 DATA / "processed" / "bird_duckdb" / "databases", "SQL"),
}


def load(name: str, limit: int = 0) -> list[dict]:
    path, sqlite_dir, duck_dir, key = SETS[name]
    rows = []
    for i, ex in enumerate(json.loads(path.read_text())):
        db = ex["db_id"]
        rows.append({"set": name, "id": f"{name}_{i:05d}", "db": db, "sql": ex[key],
                     "sqlite": str(sqlite_dir / db / f"{db}.sqlite"), "duckdb": str(duck_dir / f"{db}.duckdb")})
    return rows[:limit] if limit else rows


def check_one(q: dict) -> dict:
    from .convert import NotAQuery
    from .verify import verify

    t0 = time.monotonic()
    try:
        c = verify(q["sql"], Path(q["sqlite"]), Path(q["duckdb"]))
        out = {"verdict": c.verdict, "method": c.conversion.method if c.conversion else None,
               "rewrites": [r.name for r in c.conversion.rewrites] if c.conversion else [],
               "detail": c.detail[:300], "duckdb_sql": c.conversion.sql if c.conversion else None}
    except NotAQuery as e:
        out = {"verdict": "not_a_query", "method": None, "rewrites": [], "detail": str(e)[:300], "duckdb_sql": None}
    except Exception as e:  # noqa: BLE001 - recorded, so one query cannot stop the run
        out = {"verdict": "crash", "method": None, "rewrites": [], "detail": f"{type(e).__name__}: {e}"[:300],
               "duckdb_sql": None}
    return {"set": q["set"], "id": q["id"], "db": q["db"], "sql": q["sql"], **out,
            "seconds": round(time.monotonic() - t0, 3)}


def check_db(queries: list[dict]) -> list[dict]:
    return [check_one(q) for q in queries]


def run(sets: list[str], limit: int, workers: int, out: Path) -> Counter:
    by_db: dict[tuple[str, str], list[dict]] = {}
    for name in sets:
        for q in load(name, limit):
            by_db.setdefault((q["set"], q["db"]), []).append(q)
    # biggest groups first, so the slow BIRD databases do not end up last
    groups = sorted(by_db.values(), key=len, reverse=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    done, total, t0 = 0, sum(map(len, groups)), time.monotonic()
    with open(out, "w") as f, ProcessPoolExecutor(workers) as pool:
        for recs in pool.map(check_db, groups):
            for r in recs:
                f.write(json.dumps(r) + "\n")
                counts[(r["set"], r["verdict"])] += 1
            done += len(recs)
            print(f"{done}/{total} queries, {time.monotonic() - t0:.0f} s", flush=True)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", type=lambda s: s.split(","), default=list(SETS))
    ap.add_argument("--limit", type=int, default=0, help="first N queries of each set (0 = all)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=RESULTS / "limits.jsonl")
    args = ap.parse_args()
    counts = run(args.sets, args.limit, args.workers, args.out)
    for (name, verdict), n in sorted(counts.items()):
        print(f"{name:<14}{verdict:<16}{n:>6}")


if __name__ == "__main__":
    main()

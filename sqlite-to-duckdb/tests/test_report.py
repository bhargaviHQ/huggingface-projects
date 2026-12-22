import json

import pytest

from sqlite_to_duckdb import report


def rec(set_name, verdict, detail="", sql="SELECT 1"):
    return {"set": set_name, "id": "x", "db": "d", "sql": sql, "verdict": verdict, "detail": detail,
            "duckdb_sql": sql, "method": "plain", "rewrites": []}


@pytest.mark.parametrize("detail, expected", [
    ('Binder Error: column "average" must appear in the GROUP BY clause or must be part of an aggregate function.',
     "Column neither grouped nor aggregated"),
    ("Binder Error: Cannot compare values of type BIGINT and VARCHAR in IN/ANY/ALL clause",
     "Text compared with a number (IN, JOIN or comparison)"),
    ("Conversion Error: Could not convert string 'K' to INT64", "Text that is not a number used as one"),
    ("Catalog Error: Table with name v does not exist!", "Table or view missing (views are not copied)"),
    ("Something new", "Other DuckDB errors"),
])
def test_cause_from_the_error(detail, expected):
    assert report.cause(rec("spider_dev", "duckdb_error", detail)) == expected


@pytest.mark.parametrize("detail, expected", [
    ("row 1: SQLite ('Sunscour',), DuckDB ('Rimescale Dragon',)", "Different rows"),
    ("SQLite returns 121 rows, DuckDB 0", "Different rows"),
    ("row 2: SQLite ('',), DuckDB (None,)", "Different rows: blank text became NULL in the database copy (not the query)"),
    ("row 6: SQLite ('Frank', 'Ralston', 43.62), DuckDB ('Julia', 'Barnett', 43.620000000000005)",
     "Different rows: floating-point sums differ in the last digits"),
    ("row 1: SQLite (43.6,), DuckDB (43.7,)", "Different rows"),
])
def test_kinds_of_different_rows(detail, expected):
    assert report.cause(rec("bird_dev", "different", detail)) == expected


def test_column_added_to_group_by():
    r = rec("spider_dev", "different", "SQLite returns 233 rows, DuckDB 984") | {"rewrites": ["bare_group_by_column"]}
    assert report.cause(r).startswith("Different rows: column added to GROUP BY")


def test_text_read_as_a_number():
    r = {**rec("spider_dev", "different", "row 1: SQLite (28.86,), DuckDB (29.29,)"), "rewrites": ["text_to_number"]}
    assert report.cause(r).startswith("Different rows: text read as a number")


@pytest.mark.parametrize("detail, expected", [
    ("Binder Error: No function matches the given name and argument types 'avg(VARCHAR)'. You might need",
     "Text column in AVG, SUM or arithmetic"),
    ("Catalog Error: Scalar Function with name julianday does not exist!", "Function DuckDB does not have"),
    ("Invalid Input Error: More than one row returned by a subquery used as an expression",
     "Subquery returns several rows where SQLite takes the first"),
])
def test_more_causes(detail, expected):
    assert report.cause(rec("bird_dev", "duckdb_error", detail)) == expected


def test_tables_count_per_set(tmp_path):
    recs = [rec("spider_dev", "same"), rec("spider_dev", "same"), rec("spider_dev", "duckdb_error", "Conversion Error: x"),
            rec("bird_dev", "different", "row 1", sql="SELECT long_query_here"), rec("bird_dev", "different", "row 2")]
    path = tmp_path / "l.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    verdicts = report.verdict_table(report.load(path))
    assert "| Same rows | 2 (66.7%) | 0 (0.0%) |" in verdicts
    assert "| Queries | 3 | 2 |" in verdicts and "spider_train" not in verdicts
    causes, example = report.cause_table(recs)
    assert "| Different rows | 0 | 2 | 2 |" in causes
    assert example["Different rows"]["sql"] == "SELECT 1"  # the shortest query is the example

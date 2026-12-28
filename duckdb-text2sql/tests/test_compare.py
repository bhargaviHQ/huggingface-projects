from datetime import date, datetime
from decimal import Decimal

import duckdb
import pytest

from text2sql.compare import UnsafeQuery, results_match, run_query
from text2sql.prompt import extract_sql


def test_numeric_types_and_rounding_match():
    assert results_match([(3,)], [(3.0,)], ordered=False)
    assert results_match([(Decimal("12.345"),)], [(12.35,)], ordered=False)
    assert not results_match([(12.3,)], [(12.4,)], ordered=False)


@pytest.mark.parametrize("gold, pred", [
    (None, "NULL"), (3, "3.0"), (Decimal("3.00"), "3.0"), (True, "True"), (True, 1), ([None], ["NULL"]), ({"a": 3}, {"a": "3.0"}),
])
def test_values_of_different_kinds_never_match(gold, pred):
    assert results_match([(gold,)], [(gold,)], ordered=False)
    assert not results_match([(gold,)], [(pred,)], ordered=False)


def test_a_date_matches_the_same_date_as_text():
    assert results_match([(date(2024, 1, 1),)], [("2024-01-01",)], ordered=False)


def test_column_order_ignored_but_count_enforced():
    assert results_match([("a", 1)], [(1, "a")], ordered=False)
    assert not results_match([("a",)], [("a", 1)], ordered=False)


def test_row_order_only_when_ordered():
    gold, pred = [(1,), (2,)], [(2,), (1,)]
    assert results_match(gold, pred, ordered=False)
    assert not results_match(gold, pred, ordered=True)


def test_duplicates_matter():
    assert not results_match([(1,), (1,)], [(1,), (2,)], ordered=False)


def test_dates():
    assert results_match([(date(2024, 1, 1),)], [(date(2024, 1, 1),)], ordered=True)


def test_midnight_timestamp_equals_date_but_other_times_do_not():
    assert results_match([(date(2024, 1, 1),)], [(datetime(2024, 1, 1),)], ordered=True)
    assert not results_match([(date(2024, 1, 1),)], [(datetime(2024, 1, 1, 9, 30),)], ordered=True)


def test_extract_sql():
    assert extract_sql("Here:\n```sql\nSELECT 1;\n```\nDone") == "SELECT 1"
    assert extract_sql("SELECT a FROM t;") == "SELECT a FROM t"
    assert extract_sql("Sure! SELECT 2") == "SELECT 2"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "s.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE t AS SELECT range AS x FROM range(1000)")
    return path


@pytest.mark.parametrize("sql", [
    "SELECT 1; SELECT 2",
    "CREATE TEMP TABLE u AS SELECT 1",
    "PRAGMA version",
    "SET threads = 4",
])
def test_sandbox_allows_only_one_select(db, sql):
    with pytest.raises(UnsafeQuery):
        run_query(db, sql, sandbox=True)


@pytest.mark.parametrize("sql", [
    "SELECT * FROM read_csv('/etc/hosts')",
    "COPY (SELECT 1) TO 'leak.csv'",
    "SELECT * FROM 'leak.parquet'",
])
def test_sandbox_blocks_file_access(db, sql):
    with pytest.raises(Exception):
        run_query(db, sql, sandbox=True)


def test_sandbox_runs_normal_queries_and_limits_rows(db, tmp_path):
    assert run_query(db, "WITH a AS (SELECT max(x) m FROM t) FROM a", sandbox=True, threads=1) == [(999,)]
    assert len(run_query(db, "SELECT x FROM t", sandbox=True, max_rows=5)) == 5
    assert not (tmp_path / "leak.csv").exists()


def test_timeout_interrupts_a_slow_query(db):
    with pytest.raises(duckdb.InterruptException):
        run_query(db, "SELECT count(*) FROM t a, t b, t c, t d", timeout_s=0.2, sandbox=True)

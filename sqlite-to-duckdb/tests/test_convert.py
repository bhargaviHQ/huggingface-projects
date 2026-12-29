"""Real queries from Spider (dev) and BIRD (dev) that needed each rewrite in the dataset builds."""

import sqlite3

import duckdb
import pytest

from sqlite_to_duckdb.convert import REASONS, NotAQuery, affinity, check_query, convert, schema_from_ddl

SPIDER = """
CREATE TABLE stadium (Stadium_ID int, Location text, Name text, Capacity int);
CREATE TABLE concert (concert_ID int, concert_Name text, Stadium_ID text, Year text);
CREATE TABLE singer (Singer_ID int, Name text, Country text, Song_Name text);
CREATE TABLE airlines (uid INTEGER PRIMARY KEY, Airline TEXT, Abbreviation TEXT, Country TEXT);
"""
BIRD = """
CREATE TABLE frpm (CDSCode TEXT, "School Name" TEXT, "Low Grade" TEXT, "High Grade" TEXT);
CREATE TABLE schools (CDSCode TEXT, County TEXT);
CREATE TABLE drivers (driverId INTEGER, forename TEXT, surname TEXT, dob DATE, nationality TEXT);
"""


def names(c):
    return [r.name for r in c.rewrites]


def test_like_needs_no_schema():
    c = convert("SELECT name ,  country FROM singer WHERE song_name LIKE '%Hey%'")
    assert c.sql == "SELECT name, country FROM singer WHERE song_name ILIKE '%Hey%'"
    assert names(c) == ["like_to_ilike"] and c.method == "plain"


def test_double_quoted_string_becomes_a_string():
    c = convert('SELECT Country FROM AIRLINES WHERE Airline  =  "JetBlue Airways"', schema_from_ddl(SPIDER))
    assert "Airline = 'JetBlue Airways'" in c.sql and names(c) == ["double_quoted_string"]


def test_grouped_column_takes_a_row_of_the_group():
    c = convert("SELECT T2.name ,  count(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id  =  T2.stadium_id "
                "GROUP BY T1.stadium_id", schema_from_ddl(SPIDER))
    assert c.sql.startswith("SELECT FIRST(T2.name) AS name, ") and c.sql.endswith("GROUP BY T1.stadium_id")
    assert names(c) == ["grouped_column", "comparison_cast"]  # concert.stadium_id is text, stadium's is int


@pytest.mark.parametrize("sql, expected", [
    # one min or max: the column comes from that row
    ("SELECT name, maker, max(price) FROM p GROUP BY maker",
     "SELECT ARG_MAX_NULL(name, price) AS name, maker, MAX(price) FROM p GROUP BY maker"),
    # both: no single row to take it from
    ("SELECT name, min(price), max(price) FROM p GROUP BY maker",
     "SELECT FIRST(name) AS name, MIN(price), MAX(price) FROM p GROUP BY maker"),
    # the extreme may be in ORDER BY, and a column there needs the same
    ("SELECT name FROM p GROUP BY maker ORDER BY max(price)",
     "SELECT ARG_MAX_NULL(name, price) AS name FROM p GROUP BY maker ORDER BY MAX(price) NULLS FIRST"),
    ("SELECT maker FROM p GROUP BY maker HAVING price > 5",
     "SELECT maker FROM p GROUP BY maker HAVING FIRST(price) > 5"),
    # grouped, under another spelling, by position or by alias: unchanged
    ("SELECT p.maker, count(*) FROM p GROUP BY maker", "SELECT p.maker, COUNT(*) FROM p GROUP BY maker"),
    ("SELECT maker, count(*) FROM p GROUP BY 1", "SELECT maker, COUNT(*) FROM p GROUP BY 1"),
    ("SELECT price + 10 AS band, count(*) FROM p GROUP BY band", "SELECT price + 10 AS band, COUNT(*) FROM p GROUP BY band"),
    # a column of the outer query has one value in the subquery
    ("SELECT id FROM q WHERE q.id IN (SELECT q.id FROM p GROUP BY p.maker)",
     "SELECT id FROM q WHERE q.id IN (SELECT q.id FROM p GROUP BY p.maker)"),
])
def test_grouped_column(sql, expected):
    assert convert(sql).sql == expected


def test_number_compared_with_a_text_column_becomes_text():
    c = convert("SELECT COUNT(T1.`School Name`) FROM frpm AS T1 INNER JOIN schools AS T2 ON T1.CDSCode = T2.CDSCode "
                "WHERE T2.County = 'Amador' AND T1.`Low Grade` = 9 AND T1.`High Grade` = 12", schema_from_ddl(BIRD))
    assert """T1."Low Grade" = '9'""" in c.sql and """T1."High Grade" = '12'""" in c.sql
    assert names(c) == ["number_to_text"]


def test_text_in_arithmetic_becomes_a_number():
    c = convert("SELECT STRFTIME('%Y', CURRENT_TIMESTAMP) - STRFTIME('%Y', dob), forename , surname FROM drivers "
                "WHERE nationality = 'Japanese' ORDER BY dob DESC LIMIT 1", schema_from_ddl(BIRD))
    assert c.sql.count("TRY_CAST(") == 2 and names(c) == ["text_to_number"]


def test_without_rewrites_the_query_is_only_reformatted():
    c = convert("SELECT count(*) FROM singer", schema_from_ddl(SPIDER))
    assert c.sql == "SELECT COUNT(*) FROM singer" and c.rewrites == [] and c.method == "typed"


def test_columns_without_a_table_have_types():
    c = convert("SELECT forename FROM drivers WHERE nationality = 9", schema_from_ddl(BIRD))
    assert c.sql == "SELECT forename FROM drivers WHERE nationality = '9'" and names(c) == ["number_to_text"]


def test_qualified_types_columns_of_a_subquery():
    schema = schema_from_ddl(BIRD)
    sql = "SELECT f FROM (SELECT forename AS f, nationality AS x FROM drivers) AS q WHERE x = 9"
    assert convert(sql, schema).rewrites == []  # typed: x is no column of a table
    c = convert(sql, schema, "qualified")
    assert "x = '9'" in c.sql and names(c) == ["number_to_text"]


def test_every_rewrite_has_a_reason():
    assert set(REASONS) == {"like_to_ilike", "double_quoted_string", "grouped_column", "date_function", "text_to_number",
                            "number_to_text", "bare_column", "comparison_cast", "cast", "total_function", "boolean_number",
                            "number_like"}


@pytest.mark.parametrize("sql, message", [
    ("DELETE FROM singer", "only SELECT"),
    ("SELECT 1; SELECT 2", "one statement"),
    ("SELEC name FROM", "cannot parse"),
])
def test_only_one_select_is_converted(sql, message):
    with pytest.raises(NotAQuery, match=message):
        check_query(sql)


def test_schema_uses_sqlite_affinity():
    s = schema_from_ddl(BIRD + "CREATE TABLE t (a VARCHAR(10), b FLOAT, c, d DECIMAL(5,2), e BIGINT);")
    assert s["frpm"]["Low Grade"] == "TEXT" and s["drivers"]["dob"] == "NUMERIC"
    assert s["t"] == {"a": "TEXT", "b": "REAL", "c": "BLOB", "d": "NUMERIC", "e": "INTEGER"}
    assert affinity("CHARINT") == "INTEGER"  # INT is checked first, as in SQLite


@pytest.mark.parametrize("ddl", ["CREATE TABLE t (a); DROP TABLE t;", "INSERT INTO t VALUES (1)",
                                 "CREATE TABLE t (a); CREATE VIEW v AS SELECT 1;"])
def test_schema_accepts_only_create_table(ddl):
    with pytest.raises(ValueError, match="only contain CREATE TABLE"):
        schema_from_ddl(ddl)


@pytest.mark.parametrize("schema", [None, {"t": {"a": "VARCHAR"}}])
def test_not_like_stays_negated(schema):
    assert convert("SELECT a FROM t WHERE a NOT LIKE '%x%'", schema).sql == "SELECT a FROM t WHERE a NOT ILIKE '%x%'"


@pytest.mark.parametrize("sql, expected", [
    ("SELECT max(capacity), average FROM stadium",  # Spider dev 16
     "SELECT MAX(capacity), ARG_MAX_NULL(average, capacity) AS average FROM stadium"),
    ("SELECT min(a), count(*), b || '!' FROM t", "SELECT MIN(a), COUNT(*), ARG_MIN_NULL(b, a) || '!' FROM t"),
    ("SELECT count(*), b FROM t", "SELECT COUNT(*), ANY_VALUE(b) AS b FROM t"),
    ("SELECT min(a), max(a), b FROM t", "SELECT MIN(a), MAX(a), ANY_VALUE(b) AS b FROM t"),
    ("SELECT count(*) FROM t ORDER BY b LIMIT 1", "SELECT COUNT(*) FROM t LIMIT 1"),
])
def test_bare_column_without_group_by(sql, expected):
    c = convert(sql)
    assert c.sql == expected and names(c) == ["bare_column"]


@pytest.mark.parametrize("sql", [
    "SELECT b, COUNT(*) FROM t GROUP BY b",
    "SELECT b, COUNT(*) OVER () FROM t",
    "SELECT b FROM t WHERE a = (SELECT MAX(a) FROM t)",
    "SELECT (SELECT MAX(a) FROM t), b FROM t",
    "SELECT MAX(a) AS m FROM t ORDER BY MAX(a)",
    "SELECT COUNT(*) FILTER(WHERE b > 3) FROM t",
    "SELECT c, SUM(a) FILTER(WHERE b > 3) FROM t GROUP BY c HAVING COUNT(*) FILTER(WHERE b > 1) > 0",
])
def test_columns_that_are_not_bare(sql):
    assert names(convert(sql)) == []


TYPES = {"n": {"i": "BIGINT", "r": "DOUBLE"}, "s": {"t": "VARCHAR", "k": "BIGINT"}}


@pytest.mark.parametrize("sql, expected", [
    ("SELECT n.i FROM n JOIN s ON n.i = s.t", "SELECT n.i FROM n JOIN s ON n.i = TRY_CAST(s.t AS DOUBLE)"),
    ("SELECT n.i FROM n JOIN s ON n.i <> s.t", "SELECT n.i FROM n JOIN s ON CAST(n.i AS TEXT) <> s.t"),
    ("SELECT n.i FROM n WHERE n.i NOT IN (SELECT s.t FROM s)",
     "SELECT n.i FROM n WHERE NOT CAST(n.i AS TEXT) IN (SELECT s.t FROM s)"),
    ("SELECT s.t FROM s WHERE s.t IN (SELECT n.i AS x FROM n)",
     "SELECT s.t FROM s WHERE s.t IN (SELECT CAST(n.i AS TEXT) AS x FROM n)"),
    ("SELECT n.i FROM n WHERE n.i <> 'null'", "SELECT n.i FROM n WHERE CAST(n.i AS TEXT) <> 'null'"),
    ("SELECT n.i FROM n WHERE n.i IN ('null', 5)", "SELECT n.i FROM n WHERE CAST(n.i AS TEXT) IN ('null', '5')"),
])
def test_comparison_casts(sql, expected):
    c = convert(sql, TYPES)
    assert c.sql == expected and names(c) == ["comparison_cast"]


@pytest.mark.parametrize("sql", ["SELECT n.i FROM n JOIN s ON n.i = s.k", "SELECT n.i FROM n WHERE n.i = '5'",
                                 "SELECT n.i FROM n WHERE n.i IN (SELECT s.k FROM s)"])
def test_no_cast_when_the_types_agree(sql):
    assert names(convert(sql, TYPES)) == []


@pytest.mark.parametrize("value", [
    "julianday('2020-01-02')", "julianday('2020-01-02 18:30:00')", "julianday('1899-12-31') - julianday('2001-03-01')",
    "datetime('2020-01-02')", "datetime('2020-01-02 03:04:05')", "julianday('not a date')", "julianday(NULL)",
    "datetime('2020-05-01') - datetime('1990-06-01')",  # SQLite subtracts the years
])
def test_date_functions_give_sqlites_value(value):
    sql = f"SELECT {value}"
    c = convert(sql, {"t": {"a": "TEXT"}})
    assert "date_function" in names(c)
    expected = sqlite3.connect(":memory:").execute(sql).fetchone()[0]
    got = duckdb.sql(c.sql).fetchall()[0][0]
    assert got == expected if isinstance(expected, (str, type(None))) else abs(got - expected) < 1e-6


@pytest.mark.parametrize("value", ["julianday('now')", "julianday()", "julianday(datetime('now'))", "julianday(datetime())"])
def test_now_is_utc(value):
    expected = sqlite3.connect(":memory:").execute("SELECT julianday('now')").fetchone()[0]
    assert abs(duckdb.sql(convert(f"SELECT {value}").sql).fetchall()[0][0] - expected) < 0.001  # about a minute


@pytest.mark.parametrize("value", ["datetime(a, 'localtime')", "date(a, '+1.5 days')", "date(a, 'weekday 0')", "date(a, b)",
                                   "date(a, '+1 day', 'localtime')", "strftime('%f', a, '+1 day')"])
def test_other_date_modifiers_are_left_alone(value):
    assert names(convert(f"SELECT {value} FROM t")) == []


ROWS = """
CREATE TABLE v (id INTEGER, n INTEGER, r REAL, d TEXT, s TEXT);
INSERT INTO v VALUES (1, 7, 1.5, '2024-01-31', '10'), (2, 2, NULL, '2024-02-29 10:20:30', '3.9 kg'),
                     (3, NULL, -2.5, '2023-12-31', 'x'), (4, -7, 0.75, NULL, NULL);
"""


def both(sql, **options):
    """The conversion, and the rows of the query in SQLite and of the converted one in DuckDB."""
    lite, duck = sqlite3.connect(":memory:"), duckdb.connect()
    lite.executescript(ROWS)
    duck.execute(ROWS.replace("REAL", "DOUBLE"))
    c = convert(sql, **options)
    return c, lite.execute(sql).fetchall(), duck.execute(c.sql).fetchall()


@pytest.mark.parametrize("value, name", [
    ("total(n)", "total_function"), ("total(DISTINCT n)", "total_function"), ("total(r) + 1", "total_function"),
    ("total(n) FILTER (WHERE n > 99)", "total_function"),
    ("avg(n > 3)", "boolean_number"), ("sum((n > 3) + 1)", "boolean_number"), ("avg(n IS NULL OR r < 0)", "boolean_number"),
])
def test_numbers_that_duckdb_does_not_have(value, name):
    c, expected, got = both(f"SELECT {value} FROM v")
    assert got == expected and names(c) == [name]


def test_total_without_rows():
    assert both("SELECT total(n) FROM v WHERE id > 99")[1:] == ([(0.0,)], [(0.0,)])


@pytest.mark.parametrize("value", [
    "date(d)", "time(d)", "datetime(d)", "date(d, '+1 day')", "date(d, '-1 month')", "date(d, '+1 month')", "date(d, '+1 year')",
    "date(d, '-13 months')", "date(d, 'start of month', '+1 month', '-1 day')", "datetime(d, 'start of year')",
    "datetime(d, '-3 hours', '+90 seconds')", "time(d, '+5 minutes')", "strftime('%Y-%m', d, '+1 month')", "strftime('%j', d, '1 day')",
    "julianday(d, '+1 day') - julianday(d)", "date(d) - date('2000-01-01')", "date(datetime(d, '+1 day'), '+1 day')",
])
def test_dates_give_sqlites_text(value):
    c, expected, got = both(f"SELECT {value} FROM v ORDER BY id", schema={"v": {"id": "INTEGER", "d": "TEXT"}})
    assert got == expected and "date_function" in names(c)


@pytest.mark.parametrize("value", ["time('10:20')", "time('')", "time('x')", "date('2023-02-29x')"])
def test_times_alone_and_text_that_is_no_date(value):
    _, expected, got = both(f"SELECT {value}")
    assert got == expected


@pytest.mark.parametrize("where", ["d > date('2024-01-01')", "date(d) = '2024-02-29'", "date(d) < date('2024-03-31', '-1 month')",
                                   "d >= date('now', '-100 years')"])
def test_dates_compare_with_text(where):
    _, expected, got = both(f"SELECT id FROM v WHERE {where} ORDER BY id")
    assert got == expected and got


V = {"v": {"id": "INTEGER", "n": "INTEGER", "r": "REAL", "d": "TEXT", "s": "TEXT"}}


@pytest.mark.parametrize("value, rewrites", [
    ("CAST(v.r AS INTEGER)", ["cast"]), ("CAST(v.s AS INTEGER)", ["cast"]), ("CAST(v.s AS REAL)", ["cast"]),
    ("CAST(v.s AS INTEGER) / 2", ["cast"]), ("CAST(v.r AS INTEGER) / 2", ["cast"]), ("CAST(v.s AS REAL) / 2", ["cast"]),
    ("CAST(CAST(v.s AS REAL) AS INTEGER)", ["cast"]), ("CAST(v.n AS REAL) / 2", []), ("CAST(v.n AS INTEGER)", []),
    ("CAST(strftime('%Y', v.d) AS INTEGER) - 1", []), ("CAST('12' AS INTEGER)", []), ("CAST(v.n AS TEXT)", []),
])
def test_casts_to_numbers(value, rewrites):
    c, expected, got = both(f"SELECT {value} FROM v ORDER BY v.id", schema=V)
    assert got == expected and [type(r[0]) for r in got] == [type(r[0]) for r in expected]
    assert names(c) == rewrites


@pytest.mark.parametrize("sql", [
    "SELECT n/2 FROM v ORDER BY id", "SELECT N/2 FROM V ORDER BY ID", "SELECT sum(n)/count(*) FROM v", "SELECT max(n)/2, id FROM v",
    "SELECT n/2 AS h FROM v AS a ORDER BY id", "SELECT v.n/2 FROM v ORDER BY id", "SELECT r/2 FROM v ORDER BY id",
    "SELECT id FROM v AS a WHERE EXISTS (SELECT 1 FROM w WHERE k = n/2) ORDER BY id",  # n is of the outer query
    "SELECT a.id, k/2 FROM v AS a JOIN w ON k = a.id ORDER BY a.id", "SELECT CAST(r AS INTEGER) FROM v ORDER BY id",
])
def test_integers_divide_as_integers(sql):
    lite, duck = sqlite3.connect(":memory:"), duckdb.connect()
    for con in (lite.executescript, duck.execute):
        con(ROWS.replace("REAL", "DOUBLE") + "CREATE TABLE w (k INTEGER); INSERT INTO w VALUES (1), (3);")
    c = convert(sql, {**V, "w": {"k": "INTEGER"}})
    expected, got = lite.execute(sql).fetchall(), duck.execute(c.sql).fetchall()
    assert got == expected and [type(x) for r in got for x in r] == [type(x) for r in expected for x in r]


@pytest.mark.parametrize("sql", [
    "SELECT n / 2 FROM (SELECT r AS n FROM v) AS q", "WITH v AS (SELECT 1.5 AS n) SELECT n / 2 FROM v",
    "SELECT r AS n FROM v ORDER BY n / 2",
])
def test_a_name_that_is_not_the_tables_column_gets_no_type(sql):
    assert "//" not in convert(sql, V).sql


@pytest.mark.parametrize("where", ["n LIKE '-%'", "n NOT LIKE '7%'", "r LIKE '%.5'", "n GLOB '[0-9]'", "s LIKE 10", "n + 1 LIKE '8'"])
def test_like_with_a_number(where):
    c, expected, got = both(f"SELECT id FROM v WHERE {where} ORDER BY id", schema=V)
    assert got == expected and got and names(c)[-1] == "number_like"


def test_like_with_text_gets_no_cast():
    assert "number_like" not in names(convert("SELECT id FROM v WHERE s LIKE '1%' AND d GLOB '2*'", V))


@pytest.mark.parametrize("value", [
    "datetime(n, 'unixepoch')", "date(n * 86400, 'unixepoch')", "time(n, 'UnixEpoch')", "datetime(s, 'unixepoch')",
    "strftime('%Y-%m', n * 10000000, 'unixepoch')", "date(1577836800, 'unixepoch', '+1 month')", "date('1577836800', 'unixepoch')",
    "julianday(n, 'unixepoch')", "datetime(r, 'unixepoch', 'start of day')",
])
def test_seconds_since_1970(value):
    c, expected, got = both(f"SELECT {value} FROM v ORDER BY id")
    assert names(c) == ["date_function"]
    for (e,), (g,) in zip(expected, got, strict=True):
        assert g == e if isinstance(e, (str, type(None))) else abs(g - e) < 1e-6


def test_unixepoch_counts_only_as_the_first_modifier():
    assert names(convert("SELECT datetime(n, '+1 day', 'unixepoch') FROM v")) == []


@pytest.mark.parametrize("value", [
    "strftime('%s', d)", "strftime('%s', d, '+1 day')", "CAST(strftime('%s', d) AS INTEGER)", "unixepoch(d)", "unixepoch(d, '-1 month')",
    "unixepoch('1969-12-31 23:59:58')", "unixepoch('x')", "strftime('%s', '2024-01-01') - strftime('%s', d)",
    "(strftime('%s', '2024-01-01') - strftime('%s', d)) / 7", "sum(strftime('%s', d)) OVER ()", "strftime('%s', n, 'unixepoch')",
])
def test_seconds_from_a_date(value):
    c, expected, got = both(f"SELECT {value} FROM v ORDER BY id", schema=V)
    assert got == expected and [type(r[0]) for r in got] == [type(r[0]) for r in expected]
    assert "date_function" in names(c)


@pytest.mark.parametrize("value", ["strftime('%s', 'now')", "strftime('%s')", "unixepoch()"])
def test_seconds_now(value):
    _, expected, got = both(f"SELECT {value}")
    assert abs(int(got[0][0]) - int(expected[0][0])) <= 5 and type(got[0][0]) is type(expected[0][0])


@pytest.mark.parametrize("schema", [None, V])
@pytest.mark.parametrize("value, rewrites", [
    ("CAST(3.9 AS INTEGER)", ["cast"]), ("CAST(-3.9 AS INTEGER)", ["cast"]), ("CAST('3.9' AS INTEGER)", ["cast"]),
    ("CAST('12abc' AS INTEGER)", ["cast"]), ("CAST('x' AS REAL)", ["cast"]), ("CAST(' 12 ' AS INTEGER)", []),
    ("CAST('3.9' AS REAL)", []), ("CAST(3 AS INTEGER)", []), ("CAST(3.9 AS TEXT)", []), ("CAST(NULL AS INTEGER)", []),
])
def test_casts_of_constants(value, rewrites, schema):
    c, expected, got = both(f"SELECT {value}", schema=schema)
    assert got == expected and names(c) == rewrites


@pytest.mark.parametrize("sql", [
    "SELECT n > 3 FROM v ORDER BY id", "SELECT n > 3 AND d IS NULL AS x, id FROM v ORDER BY id", "SELECT NOT n FROM v ORDER BY id",
    "SELECT (s IN ('x', '10')) FROM v ORDER BY id", "SELECT s LIKE 'X' FROM v ORDER BY id", "SELECT n BETWEEN 1 AND 5 FROM v ORDER BY id",
    "SELECT EXISTS (SELECT n > 3 FROM v), TRUE", "SELECT max(n > 3), min(n > 3) FROM v", "SELECT s LIKE 'a!%' ESCAPE '!' FROM v ORDER BY id",
    "SELECT n > 3, count(*) FROM v GROUP BY n > 3 ORDER BY 1", "SELECT n > 3 AS big, count(*) FROM v GROUP BY big ORDER BY big",
    "SELECT DISTINCT n > 3 FROM v ORDER BY n > 3 DESC", "SELECT x + 1 FROM (SELECT id, n > 3 AS x FROM v) AS q ORDER BY id",
    "SELECT id FROM v WHERE 1 IN (SELECT n > 3 FROM v) ORDER BY id", "SELECT n > 3 FROM v UNION SELECT 5 ORDER BY 1",
    "SELECT count(*) > 3 FROM v", "SELECT id, count(*) > 1 FROM v GROUP BY id HAVING count(*) > 0 ORDER BY id",
])
@pytest.mark.parametrize("schema", [None, V])
def test_comparisons_come_out_as_0_or_1(sql, schema):
    c, expected, got = both(sql, schema=schema)
    assert got == expected and not any(isinstance(x, bool) for r in got for x in r) and "boolean_number" in names(c)


def test_comparisons_that_are_not_returned_stay():
    assert names(convert("SELECT id FROM v WHERE n > 3 AND EXISTS (SELECT 1 FROM v) ORDER BY n > 3")) == []

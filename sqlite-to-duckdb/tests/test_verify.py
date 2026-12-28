import sqlite3

import pytest

from sqlite_to_duckdb.convert import NotAQuery
from sqlite_to_duckdb.verify import MAX_BYTES, BadDatabase, first_difference, prepare, verify


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "shop.sqlite"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE singer (id INTEGER, name TEXT, song_name TEXT, grade TEXT, born TEXT);
        INSERT INTO singer VALUES (1, 'Ada', 'Hey Jude', '9', '1990-05-01'), (2, 'Bo', 'hey there', '12', '1985-01-01'),
                                  (3, 'Cy', 'Yesterday', '9', '1990-07-01'), (4, 'Di', 'Hello', 'K', '2001-02-03');
        CREATE TABLE score (singer_id INTEGER, points INTEGER);
        INSERT INTO score VALUES (1, 10), (2, 10), (3, 5);
        CREATE VIEW v AS SELECT * FROM singer;
    """)
    con.close()
    return path, prepare(path, tmp_path)


def test_same_rows_after_a_rewrite(db):
    c = verify("SELECT name FROM singer WHERE song_name LIKE '%hey%'", *db)
    assert c.verdict == "same" and [r.name for r in c.conversion.rewrites] == ["like_to_ilike"]
    assert sorted(c.sqlite_rows) == sorted(c.duckdb_rows) == [("Ada",), ("Bo",)]


def test_not_like_stays_negated(db):
    c = verify("SELECT name FROM singer WHERE song_name NOT LIKE '%hey%'", *db)
    assert c.verdict == "same" and sorted(c.duckdb_rows) == [("Cy",), ("Di",)]


def test_column_names_are_each_engines_own(db):
    c = verify("SELECT name AS who, count(*) FROM singer WHERE id = 1 GROUP BY name", *db)
    assert c.sqlite_columns == ["who", "count(*)"] and c.duckdb_columns == ["who", "count_star()"]
    failed = verify("SELECT count(*) AS n FROM v", *db)  # the view is not in the DuckDB copy
    assert failed.sqlite_columns == ["n"] and failed.duckdb_columns == []


def test_typed_conversion_is_tried_when_plain_fails(db):
    # grade holds 'K', so it stays text in DuckDB. SQLite compares it with 9 as text; DuckDB, given the plain
    # conversion, tries to turn every grade into a number and fails on 'K'
    c = verify("SELECT name FROM singer WHERE grade = 9", *db)
    assert c.verdict == "same" and c.tried == ["plain", "typed"] and c.conversion.method == "typed"
    assert [r.name for r in c.conversion.rewrites] == ["number_to_text"]


def test_qualified_conversion_is_tried_last(db):
    # typed does not know the type of a subquery's column
    c = verify("SELECT who FROM (SELECT name AS who, grade AS g FROM singer) AS q WHERE g = 9", *db)
    assert c.verdict == "same" and c.tried == ["plain", "typed", "qualified"] and c.conversion.method == "qualified"


def test_text_arithmetic(db):
    c = verify("SELECT name, strftime('%Y', '2020-01-01') - strftime('%Y', born) FROM singer", *db)
    assert c.verdict == "same", c.detail


def test_a_limit_through_ties_is_flagged(db):
    c = verify("SELECT singer_id FROM score ORDER BY points DESC LIMIT 1", *db)
    assert c.verdict == "tie"


def test_different_rows_from_a_tie_are_a_tie(db):
    # Ada and Bo both have 10 points; SQLite and DuckDB may each keep a different one
    c = verify("SELECT s.name FROM score JOIN singer s ON s.id = score.singer_id ORDER BY points DESC LIMIT 1", *db)
    assert c.verdict == "tie" and c.tried == ["plain"]


def test_tied_rows_in_another_order_are_not_different(db):
    from sqlite_to_duckdb import verify as v

    c = v.verify("SELECT name, grade FROM singer ORDER BY grade", *db)  # Ada and Cy both have grade 9
    assert c.verdict in ("same", "tie_order")
    assert not v.order_keys_unique("SELECT name FROM singer ORDER BY grade", db[1])
    assert v.order_keys_unique("SELECT name FROM singer ORDER BY id DESC", db[1])
    assert v.order_keys_unique("SELECT name, id FROM singer ORDER BY 2", db[1])


def test_no_rows_is_not_called_verified(db):
    assert verify("SELECT name FROM singer WHERE id > 10", *db).verdict == "same_empty"


def test_a_query_that_fails_in_sqlite(db):
    c = verify("SELECT nope FROM singer", *db)
    assert c.verdict == "sqlite_error" and "nope" in c.detail


def test_views_are_not_copied(db):
    c = verify("SELECT count(*) FROM v", *db)
    assert c.verdict == "duckdb_error" and c.tried == ["plain", "typed", "qualified"]


def test_large_results_are_not_compared(db):
    c = verify("SELECT a.id FROM singer a, singer b", *db, max_rows=5)
    assert c.verdict == "too_many_rows"


def test_only_select(db):
    with pytest.raises(NotAQuery):
        verify("DELETE FROM singer", *db)


def test_duckdb_cannot_read_files(db, tmp_path):
    from sqlite_to_duckdb.verify import _duck

    secret = tmp_path / "secret.csv"
    secret.write_text("a\n1\n")
    with pytest.raises(Exception, match="disabled"):
        _duck(db[1], f"SELECT * FROM read_csv('{secret}')")
    # a SQLite query never reaches DuckDB with it: SQLite has no read_csv and fails first
    assert verify(f"SELECT * FROM read_csv('{secret}')", *db).verdict == "sqlite_error"


def test_uploads_must_be_sqlite_and_small(tmp_path):
    bad = tmp_path / "x.sqlite"
    bad.write_bytes(b"not a database")
    with pytest.raises(BadDatabase, match="not a SQLite"):
        prepare(bad, tmp_path)
    big = tmp_path / "big.sqlite"
    with open(big, "wb") as f:
        f.write(b"SQLite format 3\x00")
        f.truncate(MAX_BYTES + 1)
    with pytest.raises(BadDatabase, match="limit"):
        prepare(big, tmp_path)


def test_first_difference():
    assert first_difference([(1,), (2,)], [(1,)]) == "SQLite returns 2 rows, DuckDB 1"
    assert first_difference([(1, 2)], [(1,)]) == "SQLite returns 2 columns, DuckDB 1"
    assert first_difference([(1,), (2,)], [(1,), (3,)]) == "row 2: SQLite (2,), DuckDB (3,)"


@pytest.mark.parametrize("sql", [
    "SELECT max(born), name FROM singer",          # the row with the maximum: Di
    "SELECT min(born), name, count(*) FROM singer",
    "SELECT count(*), name FROM singer WHERE id = 3 ORDER BY born LIMIT 1",
])
def test_bare_columns_take_sqlites_row(db, sql):
    assert verify(sql, *db).verdict == "same"


@pytest.mark.parametrize("sql", [
    "SELECT name FROM singer WHERE id NOT IN (SELECT grade FROM singer)",
    "SELECT a.name FROM singer a JOIN singer b ON a.id = b.grade - 8",
    "SELECT points FROM score JOIN singer ON points = grade + 1",
    "SELECT name FROM singer WHERE id != 'null'",
    "SELECT name FROM singer WHERE grade < (SELECT avg(points) FROM score)",
])
def test_text_compared_with_numbers(db, sql):
    assert verify(sql, *db).verdict == "same"


@pytest.mark.parametrize("sql", [
    "SELECT avg(born), sum(grade) FROM singer",  # dates count as their year, 'K' as 0
    "SELECT id, born - grade FROM singer",
])
def test_text_is_read_as_the_number_it_starts_with(db, sql):
    c = verify(sql, *db)
    assert c.verdict == "same" and "text_to_number" in [r.name for r in c.conversion.rewrites]


def test_odd_texts_as_numbers(tmp_path):
    path = tmp_path / "odd.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (id INTEGER, v TEXT)")
    # not "inf" or "nan": SQLite on the Linux CI runner reads "inf" as infinity, on macOS as 0
    values = ["1", "2.5", "abc", None, "", " 7x", "1988-05-01", "-3", "+4", ".5", "5.", "1e3", "1e", "1:26.5", "-",
              "--3", "0x1A", "1_000"]
    con.executemany("INSERT INTO t VALUES (?, ?)", list(enumerate(values)))
    con.commit()
    con.close()
    c = verify("SELECT id, v + 0 FROM t", path, prepare(path, tmp_path))
    assert c.verdict == "same", c.detail


@pytest.fixture
def blanks(tmp_path):
    path = tmp_path / "players.sqlite"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE player (name TEXT, height INTEGER, team TEXT);
        INSERT INTO player VALUES ('Ada', 70, 'A'), ('Bo', '', 'A'), ('Cy', 80, ''), ('Di', ' ', 'B');
        CREATE TRIGGER t AFTER UPDATE ON player BEGIN DELETE FROM player; END;
    """)
    con.close()
    return path, prepare(path, tmp_path)


@pytest.mark.parametrize("sql", [
    "SELECT avg(height) FROM player",  # 37.5 in SQLite, which counts the blanks as 0
    "SELECT name FROM player WHERE height > 75",  # blank text is larger than any number
    "SELECT height FROM player",
])
def test_blank_text_in_a_number_column_is_named_as_the_cause(blanks, sql):
    c = verify(sql, *blanks)
    assert c.verdict == "blank_text" and "SQLite" in c.detail


def test_blank_text_elsewhere_is_not_blamed(blanks):
    assert verify("SELECT name FROM player WHERE team = ''", *blanks).verdict == "same"
    path, duck = blanks
    assert verify("SELECT name FROM player WHERE height = 70", path, duck).verdict == "same"


def test_other_differences_stay_different(blanks, monkeypatch):
    from sqlite_to_duckdb import verify as v
    real = v._duck_table
    monkeypatch.setattr(v, "_duck_table", lambda *a, **k: (real(*a, **k)[0], [("someone else",)]))
    assert verify("SELECT name FROM player WHERE height > 75", *blanks).verdict == "different"


def test_the_file_is_not_changed(blanks):
    before = blanks[0].read_bytes()
    verify("SELECT avg(height) FROM player", *blanks)
    assert blanks[0].read_bytes() == before

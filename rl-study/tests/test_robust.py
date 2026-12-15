from collections import Counter

import duckdb
import pytest

from rl_study.robust import KINDS, build_variant, check_answer, check_record, is_robust, variants_for


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "cities.duckdb"
    with duckdb.connect(str(path)) as con:
        # stored in id order; names and populations in the same order, so several wrong queries
        # happen to give the right answer here
        con.execute("CREATE TABLE city AS SELECT range AS id, 'c' || lpad(range::VARCHAR, 3, '0') AS name, "
                    "range * 100 AS population FROM range(200)")
        con.execute('CREATE TABLE "odd ""name""" AS SELECT 1 AS "a b"')
    return path


def _rows(path, sql):
    with duckdb.connect(str(path), read_only=True) as con:
        return con.execute(sql).fetchall()


@pytest.mark.parametrize("kind", KINDS)
def test_variants_keep_the_schema(db, tmp_path, kind):
    out = build_variant(db, tmp_path / f"{kind}.duckdb", kind, seed=1)
    cols = "SELECT table_name, column_name, data_type FROM duckdb_columns() ORDER BY ALL"
    assert _rows(out, cols) == _rows(db, cols)
    assert _rows(out, 'SELECT * FROM "odd ""name"""') in ([(1,)], [])


def test_shuffle_keeps_rows_and_changes_order(db, tmp_path):
    out = build_variant(db, tmp_path / "s.duckdb", "shuffle", seed=1)
    before, after = _rows(db, "SELECT * FROM city"), _rows(out, "SELECT * FROM city")
    assert Counter(before) == Counter(after) and before != after


def test_permute_keeps_each_column_and_breaks_rows(db, tmp_path):
    out = build_variant(db, tmp_path / "p.duckdb", "permute", seed=1)
    for col in ("id", "name", "population"):
        assert sorted(_rows(db, f"SELECT {col} FROM city")) == sorted(_rows(out, f"SELECT {col} FROM city"))
    assert set(_rows(db, "SELECT * FROM city")) != set(_rows(out, "SELECT * FROM city"))


def test_subset_removes_about_a_fifth(db, tmp_path):
    out = build_variant(db, tmp_path / "x.duckdb", "subset", seed=1)
    n = _rows(out, "SELECT count(*) FROM city")[0][0]
    assert 120 < n < 190
    assert set(_rows(out, "SELECT * FROM city")) <= set(_rows(db, "SELECT * FROM city"))


def test_variants_are_built_once(db, tmp_path):
    first = variants_for(db, cache=tmp_path / "cache")
    mtimes = [p.stat().st_mtime_ns for _, p in first]
    again = variants_for(db, cache=tmp_path / "cache")
    assert [n for n, _ in first] == ["shuffle-1", "permute-1"]  # subset only when asked for
    assert [p.stat().st_mtime_ns for _, p in again] == mtimes


GOLD = "SELECT name FROM city WHERE population > 15000"


@pytest.mark.parametrize("sql, robust, failing", [
    # the same query written differently
    ("SELECT c.name FROM city AS c WHERE c.population >= 15001", True, set()),
    # filters on id, which goes with population only in this copy of the data
    ("SELECT name FROM city WHERE id > 150", False, {"permute-1"}),
    # names read off this data
    ("SELECT name FROM city WHERE name > 'c150'", False, {"permute-1"}),
])
def test_accidental_answers_fail_on_altered_copies(db, tmp_path, sql, robust, failing):
    variants = variants_for(db, cache=tmp_path / "cache")
    out = check_answer(GOLD, sql, False, variants)
    assert is_robust(out) is robust
    assert {n for n, o in out.items() if o not in ("ok", "skipped")} >= failing


def test_missing_order_by_counts_only_against_ordered_questions(db, tmp_path):
    variants = variants_for(db, cache=tmp_path / "cache")
    gold = "SELECT name FROM city WHERE population > 19000 ORDER BY id"
    pred = "SELECT name FROM city WHERE population > 19000"  # right order only because of storage order
    assert check_answer(gold, pred, True, variants)["shuffle-1"] == "order"
    assert is_robust(check_answer(gold, pred, False, variants))


def test_limit_ties_on_a_copy_are_skipped_not_failed(tmp_path):
    path = tmp_path / "t.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE t AS SELECT * FROM (VALUES (1, 'a', 10), (2, 'b', 20), (3, 'c', 10), (4, 'd', 30)) "
                    "v(id, g, x)")
    variants = variants_for(path, cache=tmp_path / "cache")
    # on the original, the top group by sum is unique; removing rows can create a tie
    gold = "SELECT g FROM t GROUP BY g ORDER BY sum(x) DESC LIMIT 1"
    out = check_answer(gold, "SELECT g FROM t ORDER BY x DESC LIMIT 1", False, variants)
    assert set(out.values()) <= {"ok", "skipped", "differs"}


def test_check_record_marks_each_sample(db, tmp_path):
    variants = variants_for(db, cache=tmp_path / "cache")
    ex = {"gold_sql": GOLD, "ordered": False}
    good, lucky = "SELECT name FROM city WHERE population > 15000", "SELECT name FROM city WHERE id > 150"
    rec = {"sqls": [good, lucky, "SELECT 1", good], "statuses": ["correct", "correct", "wrong_result", "correct"],
           "n": 4, "n_correct": 3}
    out = check_record(rec, ex, variants)
    assert out["robust"] == [True, False, None, True]
    assert out["n_correct_robust"] == 2
    (outcomes,) = out["fragile"].values()  # one fragile answer, with its failing copies
    assert outcomes == {"permute-1": "differs"}


def test_subset_breaks_foreign_keys_so_it_is_not_a_default(tmp_path):
    path = tmp_path / "fk.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE people AS SELECT range AS id, 'p' || range AS name FROM range(50)")
        con.execute("CREATE TABLE player AS SELECT range AS people_id, range * 10 AS earnings FROM range(50)")
    gold = "SELECT earnings FROM player"
    joined = "SELECT p.earnings FROM player AS p JOIN people AS q ON p.people_id = q.id"  # harmless join
    default = check_answer(gold, joined, False, variants_for(path, cache=tmp_path / "c"))
    strict = check_answer(gold, joined, False, variants_for(path, cache=tmp_path / "c", kinds=("subset",)))
    assert is_robust(default) and not is_robust(strict)


def test_permute_keeps_alternative_keys_paired(tmp_path):
    path = tmp_path / "players.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE player AS SELECT range AS api_id, 1000 + range AS fifa_id, 'p' || range AS name "
                    "FROM range(100)")
        con.execute("CREATE TABLE attrs AS SELECT range % 100 AS api_id, 1000 + range % 100 AS fifa_id, "
                    "range AS rating FROM range(300)")
    out = build_variant(path, tmp_path / "p.duckdb", "permute", seed=1)
    pairs = _rows(out, "SELECT api_id, fifa_id FROM player")
    assert all(f == a + 1000 for a, f in pairs)  # the two keys still match
    assert all(f == a + 1000 for a, f in _rows(out, "SELECT api_id, fifa_id FROM attrs"))
    assert _rows(out, "SELECT name FROM player") != _rows(path, "SELECT name FROM player")
    gold = "SELECT max(rating) FROM player p JOIN attrs t ON p.api_id = t.api_id WHERE p.name = 'p7'"
    other_key = "SELECT max(rating) FROM player p JOIN attrs t ON p.fifa_id = t.fifa_id WHERE p.name = 'p7'"
    assert is_robust(check_answer(gold, other_key, False, variants_for(path, cache=tmp_path / "c")))


def test_unrelated_id_columns_are_permuted_separately(tmp_path):
    path = tmp_path / "u.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE t AS SELECT range % 50 AS user_id, (range * 7) % 30 AS post_id FROM range(1000)")
    from rl_study.robust import _key_groups

    with duckdb.connect(str(path), read_only=True) as con:
        assert _key_groups(con, "t", ["user_id", "post_id"]) == [["user_id"], ["post_id"]]

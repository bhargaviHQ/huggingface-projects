import duckdb
import pytest

from text2sql.aliases import has_t_aliases, readable_aliases


def test_join_aliases_become_table_names():
    sql = ("SELECT T1.name, T2.year FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id "
           "WHERE T2.year > 2014")
    assert readable_aliases(sql) == (
        "SELECT singer.name, concert.year FROM singer JOIN concert ON singer.singer_id = concert.singer_id "
        "WHERE concert.year > 2014")


def test_self_join_gets_numbered_aliases():
    sql = "SELECT T2.name FROM employees AS T1 JOIN employees AS T2 ON T1.id = T2.reports_to WHERE T1.name = 'A'"
    assert readable_aliases(sql) == (
        "SELECT employees2.name FROM employees AS employees1 JOIN employees AS employees2 "
        "ON employees1.id = employees2.reports_to WHERE employees1.name = 'A'")


def test_alias_case_is_ignored():
    # Spider sometimes declares "AS t2" and then writes "T2.col"
    sql = "SELECT T1.a FROM x AS T1 JOIN y AS t2 ON T1.id = T2.id WHERE t2.b = 1"
    out = readable_aliases(sql)
    assert not has_t_aliases(out)
    assert out == "SELECT x.a FROM x JOIN y ON x.id = y.id WHERE y.b = 1"


def test_each_scope_is_rewritten_on_its_own():
    # the same alias names are reused inside a subquery for different tables
    sql = ("SELECT T1.a FROM x AS T1 WHERE T1.id IN (SELECT T1.x_id FROM y AS T1 JOIN z AS T2 ON T1.id = T2.y_id)")
    assert readable_aliases(sql) == (
        "SELECT x.a FROM x WHERE x.id IN (SELECT y.x_id FROM y JOIN z ON y.id = z.y_id)")


def test_correlated_reference_to_an_outer_alias():
    sql = "SELECT T1.a FROM x AS T1 WHERE EXISTS(SELECT 1 FROM y AS T2 WHERE T2.x_id = T1.id)"
    assert readable_aliases(sql) == "SELECT x.a FROM x WHERE EXISTS(SELECT 1 FROM y WHERE y.x_id = x.id)"


@pytest.mark.parametrize("sql", ["SELECT count(*) FROM singer", "SELECT s.name FROM singer AS s",
                                 "SELECT Total FROM t1"])
def test_queries_without_t_aliases_are_unchanged(sql):
    assert readable_aliases(sql) == sql


def test_rewrite_returns_the_same_rows():
    con = duckdb.connect()
    con.execute("CREATE TABLE emp AS SELECT * FROM (VALUES (1, 'Ann', NULL), (2, 'Bo', 1), (3, 'Cy', 1)) "
                "t(id, name, reports_to)")
    sql = "SELECT T2.name FROM emp AS T1 JOIN emp AS T2 ON T1.id = T2.reports_to WHERE T1.name = 'Ann' ORDER BY 1"
    assert con.execute(readable_aliases(sql)).fetchall() == con.execute(sql).fetchall() == [("Bo",), ("Cy",)]

import pytest

from schema_retrieval.gold import check_tables, duckdb_tables, gold
from schema_retrieval.schema import Schema


@pytest.fixture
def schema(concert_ddl):
    return Schema.from_ddl(concert_ddl)


def test_simple(schema):
    g = gold("SELECT count(*) FROM singer", schema)
    assert g.tables == {"singer"} and g.columns == set()
    g = gold("SELECT Name, Country, Age FROM singer ORDER BY Age DESC", schema)
    assert g.columns == {"singer.name", "singer.country", "singer.age"}


def test_aliases_joins_and_unqualified_columns(schema):
    sql = ("SELECT T2.concert_Name, count(*) FROM singer_in_concert AS T1 JOIN concert AS T2 "
           "ON T1.concert_ID = T2.concert_ID WHERE Theme = 'Free choice' GROUP BY T2.concert_Name")
    g = gold(sql, schema)
    assert g.tables == {"singer_in_concert", "concert"}
    assert g.columns == {"concert.concert_name", "concert.concert_id", "concert.theme", "singer_in_concert.concert_id"}


def test_cte_and_subquery_columns_count_at_their_table(schema):
    sql = ("WITH x AS (SELECT Singer_ID FROM singer_in_concert) SELECT s.Name FROM singer s JOIN x "
           "ON s.Singer_ID = x.Singer_ID WHERE Age > (SELECT avg(Age) FROM singer)")
    g = gold(sql, schema)
    assert g.tables == {"singer", "singer_in_concert"}
    assert g.columns == {"singer.name", "singer.singer_id", "singer.age", "singer_in_concert.singer_id"}


def test_star_uses_every_column(schema):
    assert len(gold("SELECT * FROM stadium", schema).columns) == 7


def test_unknown_names_are_errors(schema):
    with pytest.raises(ValueError):
        gold("SELECT pet_type FROM singer", schema)
    with pytest.raises(ValueError):
        gold("SELECT FROM WHERE", schema)


def test_duckdb_parser_agrees(schema):
    sql = "WITH x AS (SELECT * FROM stadium) SELECT Name FROM x UNION SELECT Name FROM singer"
    assert duckdb_tables(sql, schema) == {"stadium", "singer"}
    assert check_tables(sql, schema, gold(sql, schema))

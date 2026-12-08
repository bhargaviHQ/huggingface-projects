import pytest

from schema_retrieval.schema import Schema


def test_parse(concert_ddl):
    s = Schema.from_ddl(concert_ddl)
    assert s.table_names() == ["concert", "singer", "singer_in_concert", "stadium"]
    assert [c.name for c in s.tables["concert"].columns] == ["concert_ID", "concert_Name", "Theme", "Stadium_ID", "Year"]
    assert s.tables["singer"].columns[5].type == "BIGINT"
    assert "Singer" in s and "band" not in s
    assert len(s.columns()) == 5 + 7 + 2 + 7
    assert "stadium.location" in s.columns()


def test_ddl_round_trip(concert_ddl):
    s = Schema.from_ddl(concert_ddl)
    assert s.ddl() == concert_ddl
    assert Schema.from_ddl(s.ddl()).ddl() == concert_ddl


def test_subset_keeps_given_order(concert_ddl):
    s = Schema.from_ddl(concert_ddl)
    sub = s.ddl(["Stadium", "concert"])
    assert sub.splitlines()[0].startswith("CREATE TABLE stadium(")
    assert Schema.from_ddl(sub).table_names() == ["concert", "stadium"]
    with pytest.raises(KeyError, match="band"):
        s.ddl(["band"])

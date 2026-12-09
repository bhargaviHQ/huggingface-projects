import pytest

from schema_retrieval import data, evaluate
from schema_retrieval.lexical import BM25, BM25Retriever, KeywordRetriever, query_tokens, stem, tokenize
from schema_retrieval.schema import Schema


@pytest.fixture
def schema(concert_ddl):
    return Schema.from_ddl(concert_ddl)


def test_tokenize_splits_identifiers_and_drops_stopwords():
    assert tokenize("Song_release_year") == ["song", "release", "year"]
    assert tokenize("songReleaseYear") == ["song", "release", "year"]
    assert tokenize("concert_ID") == ["concert", "id"]
    assert tokenize("HTTPServer") == ["http", "server"]
    assert tokenize("What are the names of all the stadiums?") == ["name", "stadium"]


def test_query_tokens_join_adjacent_words():
    assert query_tokens("high schoolers") == ["high", "schooler", "highschooler"]
    assert query_tokens("singers") == ["singer"]


@pytest.mark.parametrize("cls", [KeywordRetriever, BM25Retriever])
def test_compound_table_names(cls):
    schema = Schema.from_ddl("CREATE TABLE Highschooler(ID BIGINT, grade BIGINT);;\n"
                             "CREATE TABLE school(ID BIGINT, \"name\" VARCHAR);;")
    assert cls().rank_tables("How many high schoolers are in grade 9?", schema)[0] == "highschooler"


@pytest.mark.parametrize("word,expected", [
    ("cities", "city"), ("classes", "class"), ("songs", "song"), ("status", "status"),
    ("is", "is"), ("matches", "match"), ("gas", "gas"),
])
def test_stem(word, expected):
    assert stem(word) == expected


def test_bm25_prefers_rare_words_and_short_documents():
    bm = BM25([["id", "stadium"], ["id", "singer"], ["id", "singer", "song", "age", "country"]])
    s = bm.scores(["singer"])
    assert s[0] == 0 and s[1] > s[2] > 0
    # 'id' is in every document, so it adds less than 'stadium', which is in one
    both = bm.scores(["id", "stadium"])
    assert both[0] - bm.scores(["id"])[0] > bm.scores(["id"])[0]


@pytest.mark.parametrize("cls", [KeywordRetriever, BM25Retriever])
def test_table_ranking(cls, schema):
    r = cls()
    assert r.rank_tables("How many singers are there?", schema)[0] == "singer"
    assert r.rank_tables("What is the capacity of each stadium?", schema)[0] == "stadium"
    top2 = r.rank_tables("Names of stadiums that held a concert in 2014", schema)[:2]
    assert set(top2) == {"stadium", "concert"}
    # every table is returned once, whatever the question
    assert sorted(r.rank_tables("zzz", schema)) == schema.table_names()


@pytest.mark.parametrize("cls", [KeywordRetriever, BM25Retriever])
def test_column_ranking(cls, schema):
    r = cls()
    cols = r.rank_columns("What is the average age of singers from each country?", schema)
    assert set(cols[:2]) == {"singer.age", "singer.country"}
    assert sorted(cols) == sorted(schema.columns())


def test_keyword_ties_keep_schema_order(schema):
    assert KeywordRetriever().rank_tables("zzz", schema) == schema.table_names()


def test_cli_runs_lexical_retrievers(concert_ddl, tmp_path):
    rows = [("q1", "c", "How many singers?", "SELECT count(*) FROM singer", concert_ddl),
            ("q2", "c", "Capacity of each stadium", "SELECT Capacity FROM stadium", concert_ddl)]
    data.write_jsonl(data.label(rows)[0], tmp_path / "eval" / "tiny.jsonl")
    for name in ("keyword", "bm25"):
        summary = evaluate.main(["--retriever", name, "--set", "tiny", "--data-dir", str(tmp_path),
                                 "--out-dir", str(tmp_path / "results")])
        assert summary["tables"]["complete@1"] == 100.0

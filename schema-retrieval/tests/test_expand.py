from schema_retrieval import data, evaluate
from schema_retrieval.evaluate import SchemaOrderRetriever
from schema_retrieval.expand import Expanded, expand, is_key, references
from schema_retrieval.schema import Schema

POKER = ("CREATE TABLE people(People_ID BIGINT, Nationality VARCHAR, \"Name\" VARCHAR);;\n"
         "CREATE TABLE poker_player(Poker_Player_ID BIGINT, People_ID BIGINT, Earnings DOUBLE);;")
PETS = ("CREATE TABLE has_pet(StuID BIGINT, PetID BIGINT);;\n"
        "CREATE TABLE pets(PetID BIGINT, PetType VARCHAR);;\n"
        "CREATE TABLE student(StuID BIGINT, LName VARCHAR, city_code VARCHAR);;\n"
        "CREATE TABLE city(id BIGINT, city_code VARCHAR);;")


def test_is_key():
    assert is_key("People_ID") and is_key("StuID") and is_key("breed_code")
    assert is_key("MakeId") and is_key("CountryCode")
    assert not is_key("id") and not is_key("Name") and not is_key("valid") and not is_key("Code")


def test_references_follow_first_column_names():
    assert references(Schema.from_ddl(POKER)) == {"people": set(), "poker_player": {"people"}}
    refs = references(Schema.from_ddl(PETS))
    assert refs["has_pet"] == {"pets", "student"}
    # has_pet's first column is StuID, so student refers to it too; city's first column is a
    # plain `id`, so student.city_code links nowhere
    assert refs["student"] == {"has_pet"} and refs["city"] == set()


def test_expand_moves_parents_up_and_keeps_the_rest():
    refs = {"a": {"c"}, "b": set(), "c": set(), "d": {"b"}}
    assert expand(["a", "b", "c", "d"], refs) == ["a", "c", "b", "d"]
    assert expand(["d", "a", "b", "c"], refs, n=1) == ["d", "b", "a", "c"]
    # only the first n tables are expanded
    assert expand(["b", "c", "a", "d"], refs, n=2) == ["b", "c", "a", "d"]


def test_expanded_retriever_finds_the_parent(tmp_path):
    rows = [("q1", "p", "Names of poker players?", "SELECT T1.Name FROM people AS T1 JOIN poker_player AS T2 "
             "ON T1.People_ID = T2.People_ID", POKER)]
    data.write_jsonl(data.label(rows)[0], tmp_path / "eval" / "tiny.jsonl")

    class PokerFirst:
        name = "poker-first"

        def rank_tables(self, question, schema):
            return ["poker_player", "people"]

    ex = data.read_jsonl(tmp_path / "eval" / "tiny.jsonl")
    r = Expanded(PokerFirst())
    assert r.name == "poker-first+joins"
    assert r.rank_tables("q", Schema.from_ddl(POKER)) == ["poker_player", "people"]
    summary, _ = evaluate.evaluate(Expanded(SchemaOrderRetriever(), n=1), ex, ks=(2,))
    assert summary["tables"]["complete@2"] == 100.0


def test_cli_joins_flag(concert_ddl, tmp_path):
    rows = [("q1", "c", "Concerts per stadium?", "SELECT T2.Name, count(*) FROM concert AS T1 JOIN stadium AS T2 "
             "ON T1.Stadium_ID = T2.Stadium_ID GROUP BY T2.Name", concert_ddl)]
    data.write_jsonl(data.label(rows)[0], tmp_path / "eval" / "tiny.jsonl")
    summary = evaluate.main(["--retriever", "bm25", "--joins", "--set", "tiny", "--data-dir", str(tmp_path),
                             "--out-dir", str(tmp_path / "results")])
    assert summary["retriever"] == "bm25+joins" and summary["tables"]["complete@3"] == 100.0
    assert (tmp_path / "results" / "bm25+joins_tiny.json").exists()

from pathlib import Path

import pytest

from schema_retrieval.data import Example
from schema_retrieval.schema import Schema
from schema_retrieval.sql_eval import attach, by_complete, compare, label, mcnemar, prompt_sets, pruned, rank

SINGER = "CREATE TABLE singer(Singer_ID BIGINT, \"Name\" VARCHAR, Age BIGINT);;"
CONCERT = "CREATE TABLE concert(concert_ID BIGINT, Singer_ID BIGINT, \"Year\" VARCHAR);;"
PETS = "CREATE TABLE pets(PetID BIGINT, PetType VARCHAR);;"
WIDE = "\n".join([CONCERT, PETS, SINGER])


def example(id_, question, tables, own_schema):
    own = Example(id_, "concert_singer", question, "SELECT 1", own_schema, tables, [])
    wide = Example(id_, "wide10_00", question, "SELECT 1", WIDE, tables, [])
    return own, wide


def test_pruned_keeps_schema_order_not_rank_order():
    schema = Schema.from_ddl(WIDE)
    assert pruned(schema, ["singer", "concert", "pets"], 2) == CONCERT + "\n" + SINGER
    assert pruned(schema, ["Singer"], 5) == SINGER


def test_prompt_sets_hold_one_schema_per_condition():
    own, wide = example("q1", "How many singers?", ["singer"], CONCERT + "\n" + SINGER)
    sets = prompt_sets([wide], {"q1": own}, {"bm25": {"q1": ["pets", "singer", "concert"]}}, k=2)
    assert list(sets) == ["own", "full", "bm25@2", "gold"]
    assert sets["own"][0]["schema"] == own.schema
    assert sets["full"][0]["schema"] == WIDE
    assert sets["bm25@2"][0]["schema"] == PETS + "\n" + SINGER
    assert sets["gold"][0]["schema"] == SINGER
    assert all(s[0]["question"] == "How many singers?" and s[0]["id"] == "q1" for s in sets.values())


def test_attach_adds_scoring_fields_by_id():
    sets = {"full": [{"id": "q1", "question": "q", "schema": "s"}]}
    rows = {"q1": {"db_id": "concert_singer", "sql": "SELECT count(*) FROM singer", "ordered": False}}
    ex = attach(sets, rows, Path("/dbs"))["full"][0]
    assert ex["db"] == "concert_singer" and ex["db_path"] == "/dbs/concert_singer.duckdb"
    assert ex["gold_sql"] == "SELECT count(*) FROM singer" and ex["ordered"] is False and ex["schema"] == "s"


def test_mcnemar():
    assert mcnemar(0, 0) == 1.0
    assert mcnemar(5, 5) == 1.0
    assert mcnemar(0, 6) == pytest.approx(2 / 64)
    assert mcnemar(48, 27) == pytest.approx(0.0206, abs=1e-3)  # the GRPO comparison in duckdb-text2sql


def test_compare_counts_gains_and_losses_against_full():
    records = [{"condition": c, "id": i, "correct": ok} for c, i, ok in [
        ("full", "a", True), ("full", "b", False), ("full", "c", False),
        ("gold", "a", True), ("gold", "b", True), ("gold", "c", True),
        ("bm25@5", "a", False), ("bm25@5", "b", True), ("bm25@5", "c", False)]]
    out = compare(records)
    assert out["full"] == {"n": 3, "accuracy": 33.3, "gained_vs_full": 0, "lost_vs_full": 0, "p": 1.0}
    assert (out["gold"]["accuracy"], out["gold"]["gained_vs_full"], out["gold"]["lost_vs_full"]) == (100.0, 2, 0)
    assert (out["bm25@5"]["gained_vs_full"], out["bm25@5"]["lost_vs_full"]) == (1, 1)


def test_by_complete_splits_on_whether_every_gold_table_was_kept():
    _, w1 = example("a", "q", ["singer"], SINGER)
    _, w2 = example("b", "q", ["concert", "singer"], SINGER)
    records = [{"condition": "bm25@1", "id": "a", "correct": True, "tables": ["singer"]},
               {"condition": "bm25@1", "id": "b", "correct": False, "tables": ["singer"]},
               {"condition": "full", "id": "a", "correct": True}]
    assert by_complete(records, [w1, w2], 1) == {"bm25@1": {"complete": {"n": 1, "accuracy": 100.0},
                                                            "incomplete": {"n": 1, "accuracy": 0.0}}}


def test_rank_names_match_the_evaluation_cli():
    _, wide = example("q1", "Show the year of each concert", ["concert"], CONCERT)
    out = rank(["bm25", "bm25+joins"], [wide])
    assert out["bm25"]["q1"][0] == "concert"
    # concert refers to singer through Singer_ID, so join expansion moves singer up
    assert out["bm25+joins"]["q1"][:2] == ["concert", "singer"]


def test_label_renames_set_and_adds_the_prompt_tables():
    records = [{"set": "full", "id": "q1", "correct": True},
               {"set": "bm25+joins@2", "id": "q1", "correct": False},
               {"set": "gold", "id": "q1", "correct": True}]
    out = label(records, {"bm25+joins": {"q1": ["a", "b", "c"]}}, 2)
    assert out[0] == {"condition": "full", "id": "q1", "correct": True}
    assert out[1] == {"condition": "bm25+joins@2", "id": "q1", "correct": False, "tables": ["a", "b"]}
    assert "tables" not in out[2] and records[0]["set"] == "full"  # the input is not changed

from collections import Counter

import duckdb
import pytest

from rl_study.columns import cause, column_names, count_causes, table


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "x.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute('CREATE TABLE patient(id INT, sex VARCHAR); '
                    'CREATE TABLE examination(id INT, "Examination Date" DATE, symptoms VARCHAR)')
    return str(path)


@pytest.mark.parametrize("sql, expected", [
    ("SELECT p.symptoms FROM patient p", "other_table"),
    ("SELECT SYMPTOMS FROM patient", "other_table"),
    ("SELECT examination_date FROM examination", "punctuation"),
    ('SELECT id FROM patient WHERE sex = "F"', "quoted_text"),
    ("SELECT age FROM patient", "invented"),
    ("SELECT id FROM patient", "unclear"),
    ("SELECT id FROM nowhere", "unclear"),
])
def test_cause(db, sql, expected):
    with duckdb.connect(db, read_only=True) as con:
        assert cause(con, column_names(con), sql) == expected


def test_count_causes_counts_every_answer_and_only_unknown_columns(db):
    records = [{"db": "x", "sqls": ["SELECT age FROM patient"] * 2 + ["SELECT symptoms FROM patient", "SELECT"],
                "kinds": ["unknown_column"] * 3 + ["syntax"]},
               {"db": "x", "sqls": ["SELECT age FROM patient"]}]  # scored before kinds existed
    assert count_causes(records, {"x": db}) == Counter(invented=2, other_table=1)


def test_table():
    text = table({("run2", "bird_hint"): Counter(invented=1, other_table=3), ("run2", "spider_val"): Counter()})
    assert "| run2 | bird_hint | 4 | 75.0% | 0.0% | 0.0% | 25.0% | 0.0% |" in text
    assert "| run2 | spider_val | 0 | - | - | - | - | - |" in text

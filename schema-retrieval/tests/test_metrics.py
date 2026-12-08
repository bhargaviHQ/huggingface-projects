import pytest

from schema_retrieval.metrics import aggregate, complete_at, needed, recall_at, score

RANKING = ["stadium", "Concert", "singer", "singer_in_concert"]


def test_recall_and_complete():
    gold = ["concert", "singer_in_concert"]
    assert recall_at(RANKING, gold, 1) == 0.0
    assert recall_at(RANKING, gold, 2) == 0.5
    assert recall_at(RANKING, gold, 4) == 1.0
    assert complete_at(RANKING, gold, 3) == 0.0
    assert complete_at(RANKING, gold, 4) == 1.0


def test_needed():
    assert needed(RANKING, ["stadium"], 4) == 1
    assert needed(RANKING, ["concert", "stadium"], 4) == 2
    assert needed(RANKING, ["singer_in_concert"], 4) == 4
    assert needed(["a", "b"], ["c"], 30) == 30  # missing: the whole schema is needed
    assert needed(["a", "a", "b"], ["b"], 5) == 3  # positions in the ranking as given


def test_score_and_aggregate():
    s1 = score(RANKING, ["stadium"], 4, ks=(1, 3))
    s2 = score(RANKING, ["concert", "singer_in_concert"], 4, ks=(1, 3))
    assert s1 == {"recall@1": 1.0, "recall@3": 1.0, "complete@1": 1.0, "complete@3": 1.0, "needed": 1.0}
    assert s2["recall@3"] == 0.5 and s2["needed"] == 4.0
    agg = aggregate([s1, s2])
    assert agg == {"recall@1": 50.0, "recall@3": 75.0, "complete@1": 50.0, "complete@3": 50.0,
                   "needed": 2.5, "questions": 2}
    assert aggregate([]) == {}


def test_empty_gold_is_an_error():
    with pytest.raises(ZeroDivisionError):
        recall_at(RANKING, [], 3)

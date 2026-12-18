from sql_repair.report import markdown, summarize


def rnd(status, kind=None, feedback="rows", p=100, c=10):
    return {"sql": "", "feedback": feedback, "message": "", "status": status, "kind": kind or status,
            "prompt_tokens": p, "completion_tokens": c}


RECORDS = [
    # right at once
    {"id": "a", "stop": "accepted", "gold_empty": False, "seconds": 1.0, "rounds": [rnd("correct")]},
    # unknown column fixed in round 1
    {"id": "b", "stop": "accepted", "gold_empty": False, "seconds": 2.0,
     "rounds": [rnd("exec_error", "unknown_column", "error"), rnd("correct", p=200)]},
    # right but empty: repaired into a wrong answer in round 2
    {"id": "c", "stop": "accepted", "gold_empty": True, "seconds": 3.0,
     "rounds": [rnd("correct", feedback="empty"), rnd("correct", feedback="empty"), rnd("wrong_result", "wrong_values")]},
    # never fixed
    {"id": "d", "stop": "repeated", "gold_empty": False, "seconds": 2.0,
     "rounds": [rnd("exec_error", "group_by", "error")]},
]


def test_accuracy_carries_the_last_query_forward():
    s = summarize(RECORDS)
    assert s["correct_after_round"] == [2, 3, 2, 2]
    assert (s["fixed"], s["broken"], s["repaired_questions"]) == (1, 1, 2)


def test_failures_by_kind_and_empty_triggers():
    s = summarize(RECORDS)
    assert s["first_failures"] == {"unknown_column": {"failed": 1, "fixed": 1}, "group_by": {"failed": 1, "fixed": 0}}
    assert (s["empty_triggers"], s["empty_triggers_gold_empty"]) == (1, 1)
    assert s["stops"] == {"accepted": 3, "repeated": 1}


def test_tokens_and_markdown():
    s = summarize(RECORDS)
    assert s["tokens_per_question"] == {"prompt": 200.0, "completion": 17.5, "completion_first_try": 10.0}
    md = markdown(s)
    assert "| 0 (first try) | 2 of 4 | 50.0% |" in md and "| `unknown_column` | 1 | 1 |" in md

from schema_retrieval import report


def result(set_, retriever, c5, needed=3.0, by=None):
    tables = {"complete@3": c5 / 2, "complete@5": c5, "complete@10": 100.0, "needed": needed}
    return {"set": set_, "retriever": retriever, "tables": tables,
            "tables_by_gold_size": by or {"1": {"complete@5": c5, "questions": 10}}}


def test_main_table_order_and_format():
    rs = [result("wide10_validation", "random", 8.8, 25.0), result("spider_validation", "bm25", 90.0),
          result("wide10_validation", "gold", 100.0, 1.0), result("spider_validation", "random", 87.2)]
    lines = report.main_table(rs).splitlines()
    assert lines[0] == "| Set | Retriever | complete@3 | complete@5 | complete@10 | Tables needed (median) |"
    assert [ln.split(" | ")[0:2] for ln in lines[2:]] == [
        ["| `spider_validation`", "random"], ["| `spider_validation`", "bm25"],
        ["| `wide10_validation`", "gold"], ["| `wide10_validation`", "random"]]
    assert lines[5] == "| `wide10_validation` | random | 4.4% | 8.8% | 100.0% | 25 |"


def test_by_gold_size_table():
    by = {"1": {"complete@5": 14.8, "questions": 508}, "2": {"complete@5": 1.2, "questions": 326},
          "3+": {"complete@5": 0.0, "questions": 61}}
    out = report.by_gold_size_table([result("wide10_validation", "random", 8.8, by=by)])
    assert out.splitlines()[0] == "| Set | Retriever | 1 table | 2 tables | 3+ tables |"
    assert out.splitlines()[2] == "| `wide10_validation` | random | 14.8% | 1.2% | 0.0% |"
    assert out.endswith("complete@5; questions per column: 1: 508, 2: 326, 3+: 61.")


def test_joins_rows_follow_their_base():
    names = ["bm25+joins", "zeta", "minilm", "bm25", "minilm+joins", "random"]
    rs = [result("wide10_validation", n, 50.0) for n in names]
    rows = [ln.split(" | ")[1] for ln in report.main_table(rs).splitlines()[2:]]
    assert rows == ["random", "bm25", "bm25+joins", "minilm", "minilm+joins", "zeta"]

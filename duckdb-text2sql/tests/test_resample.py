import json
import shutil
import subprocess
from pathlib import Path

import pytest

from text2sql.resample import SAMPLING, Winner, resample, result_key, retry_note

WEB = Path(__file__).resolve().parents[1] / "web"


def vote(queries, answers):
    """resample over fixed queries; `answers` maps a query to its rows and a missing one fails."""
    ran = []

    def run(sql):
        ran.append(sql)
        return ["c"], answers[sql]

    return resample(lambda i: queries[i], run, len(queries)), ran


def test_result_key_ignores_order_and_tiny_differences_but_counts_duplicates():
    assert result_key([(1, "a"), (2, "b")]) == result_key([("b", 2), ("a", 1.001)])
    assert result_key([("a",)]) != result_key([("a",), ("a",)])


def test_majority_wins_and_failed_or_empty_queries_get_no_vote():
    best, _ = vote(["bad", "a", "empty", "b", "b2"], {"a": [(1,)], "empty": [], "b": [(2,)], "b2": [(2,)]})
    assert (best.sql, best.votes, best.tried) == ("b", 2, 5)


def test_ties_go_to_the_result_seen_first():
    assert vote(["a", "b"], {"a": [(1,)], "b": [(2,)]})[0].sql == "a"


def test_stops_only_when_the_leader_cannot_be_overtaken():
    answers = {"a": [(1,)], "b": [(2,)]}
    best, ran = vote(["a", "a", "a", "b", "b"], answers)
    assert (best.votes, best.tried, ran) == (3, 3, ["a", "a", "a"])
    assert vote(["a", "a", "b", "b", "b"], answers)[0].sql == "b"


def test_none_when_nothing_returns_rows_after_trying_every_sample():
    best, ran = vote(["bad", "", "empty"], {"empty": []})
    assert best is None and ran == ["bad", "empty"]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_notes_and_settings_match_the_browser_demo():
    cases = [(None, 0), (1, 1), (2, 5), (3, 3), (5, 5)]
    script = ("import { SAMPLING, retryNote } from './resample.js';"
              f"const cases = {json.dumps(cases)};"
              "console.log(JSON.stringify([SAMPLING, cases.map(([votes, tried]) =>"
              " retryNote('returned no rows', votes && { votes, tried }, 5).text)]));")
    out = subprocess.run(["node", "--input-type=module", "-e", script], cwd=WEB, capture_output=True,
                         text=True, check=True).stdout
    sampling, notes = json.loads(out)
    assert sampling == SAMPLING
    assert notes == [retry_note("returned no rows", votes and Winner("", ([], []), votes, tried), 5)
                     for votes, tried in cases]

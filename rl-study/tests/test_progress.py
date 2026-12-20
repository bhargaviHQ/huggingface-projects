import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import huggingface_hub
import pytest

from rl_study import progress
from rl_study.progress import describe, parse_totals, rate, uploads_of

T0 = datetime(2026, 12, 20, 17, 0, tzinfo=timezone.utc)
MIN = timedelta(minutes=1)
PATH = "partial/samples_base_20261214-013814.jsonl"
TOTALS = {"spider_val": 10, "bird_hint": 100}


def commit(id, minutes, path=PATH):
    return SimpleNamespace(commit_id=id, created_at=T0 + minutes * MIN, title=f"Upload {path} with huggingface_hub")


def test_uploads_of_ignores_other_files():
    other = commit("x", 5, "partial/samples_run2_20261219-173509.jsonl")
    assert [u.revision for u in uploads_of([commit("b", 10), other, commit("a", 0)], PATH)] == ["b", "a"]


def test_rate_needs_two_uploads_of_one_session():
    now, before = Counter(bird_hint=80), Counter(bird_hint=20)
    assert rate(now, before, 10 * MIN) == 10.0
    assert rate(now, None, 10 * MIN) is None and rate(now, now, 10 * MIN) is None
    assert rate(now, before, 5 * 24 * 60 * MIN) is None  # resumed days later


def test_describe_gives_time_left_since_the_upload():
    text, alive = describe(Counter(spider_val=10, bird_hint=40), TOTALS, 10.0, 4 * MIN)
    assert alive and "bird_hint: 40 of 100" in text and "about 6 minutes left" in text


def test_describe_flags_a_quiet_run():
    text, alive = describe(Counter(), TOTALS, 10.0, 31 * MIN)
    assert not alive and "NO RECENT UPLOAD" in text and "minutes left" not in text


def test_parse_totals():
    assert parse_totals("spider_val=600,bird_hint=600") == {"spider_val": 600, "bird_hint": 600}


@pytest.fixture
def hub(tmp_path, monkeypatch):
    files, revisions, commits = [], {}, []
    monkeypatch.setattr(progress, "hub_files", lambda: files)
    monkeypatch.setattr(huggingface_hub, "HfApi",
                        lambda: SimpleNamespace(list_repo_commits=lambda *a, **k: commits))

    def download(repo, path, repo_type, revision):
        out = tmp_path / revision
        out.write_text("".join(json.dumps({"set": s}) + "\n" for s, n in revisions[revision].items() for _ in range(n)))
        return str(out)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return files, revisions, commits


def test_main_reports_a_moving_run_then_a_stalled_one(hub, capsys):
    files, revisions, commits = hub
    files.append(PATH)
    revisions.update(new={"spider_val": 895, "bird_hint": 160}, old={"spider_val": 895, "bird_hint": 100})
    commits += [commit("new", 10), commit("old", 0)]
    assert progress.main(["base"], now=T0 + 12 * MIN) == 0
    out = capsys.readouterr().out
    assert "bird_hint: 160 of 1389" in out and "10.0 s per question" in out
    assert progress.main(["base"], now=T0 + 60 * MIN) == 1


def test_main_for_a_finished_and_an_unknown_run(hub, capsys):
    hub[0].append("samples/samples_run2_20261219-173509.jsonl")
    assert progress.main(["run2"]) == 0 and "complete" in capsys.readouterr().out
    assert progress.main(["grpo"]) == 2


def test_main_for_a_file_uploaded_by_hand(hub, capsys):
    files, revisions, commits = hub
    files.append(PATH)
    revisions["main"] = {"spider_val": 859}
    commits.append(SimpleNamespace(commit_id="m", created_at=T0, title="Partial base samples, for --resume"))
    assert progress.main(["base"]) == 1
    assert "spider_val 859" in capsys.readouterr().out

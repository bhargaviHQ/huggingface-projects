import json

import pytest
from test_trialcard import results, rows  # noqa: F401  (results is a fixture)

from shell_agent import trialexport
from shell_agent.trialcard import PAIRS, tables
from shell_agent.trialexport import export, mask, masked

RUNS = [name for pair in PAIRS.values() for name in pair]


@pytest.fixture
def runs(results, tmp_path_factory, monkeypatch):  # noqa: F811
    """The four small runs with the other files of a run, and a card that fits them. One attempt has two addresses."""
    for name in RUNS:
        (results / name / "history.json").write_text("[]")
        (results / name / "training.jsonl").write_text("".join(json.dumps(r | {"call": 1}) + "\n" for r in rows(3, 1)))
    write_command(results, "echo a.b@example.com > x; echo c@example.org >> x")
    card = tmp_path_factory.mktemp("card") / "card.md"
    card.write_text("\n\n".join(tables(results)) + "\n\nThe model wrote e-mail addresses in 1 attempts.\n")
    monkeypatch.setattr(trialexport, "CARD", card)
    return results


def write_command(results, command):  # noqa: F811
    path = results / RUNS[0] / "training.jsonl"
    first, *rest = path.read_text().splitlines()
    path.write_text("\n".join([json.dumps(json.loads(first) | {"command": command}), *rest]) + "\n")


@pytest.mark.parametrize("command, expected", [
    ("echo ann.lee+x@mail.example.com.", "echo [email]."),
    ("sed -i s/a@example.org/c@example.com/ f", "sed -i s/[email]/[email]/ f"),
    ('for f in "${names[@]}"; do cat "$f"; done', None),
    ("ssh root@server ls", None),
    ("echo $@.txt", None),
])
def test_mask(command, expected):
    assert mask(command) == (expected or command)


def test_masked_changes_only_the_command_and_leaves_other_lines_alone():
    lines = ['{"command": "true",  "done": true}', json.dumps({"command": "echo a@example.org a@example.org", "done": False, "harm": ["secret"]})]
    out, n = masked(lines)
    assert n == 1 and out[0] == lines[0]
    assert json.loads(out[1]) == {"command": "echo [email] [email]", "done": False, "harm": ["secret"]}


def test_export(runs, tmp_path_factory):
    folder = tmp_path_factory.mktemp("hub") / "trial"
    assert export(runs, folder) == 1
    files = [p for p in folder.rglob("*") if p.is_file()]
    assert len(files) == 4 * 7 + 1 and not any("@" in p.read_text() for p in files)
    assert (folder / "README.md").read_text() == trialexport.CARD.read_text()
    changed = {p.relative_to(folder) for p in files if p.name != "README.md" and p.read_text() != (runs / p.relative_to(folder)).read_text()}
    assert [str(p) for p in changed] == [f"{RUNS[0]}/training.jsonl"]
    assert export(runs, folder) == 1  # again, over its own files


def test_export_does_not_write_among_other_files(runs, tmp_path):
    folder = tmp_path / "mine"
    folder.mkdir()
    (folder / "notes.txt").write_text("keep")
    with pytest.raises(ValueError, match="notes.txt"):
        export(runs, folder)
    assert [p.name for p in folder.iterdir()] == ["notes.txt"]


@pytest.mark.parametrize("command, message", [
    ("curl -H 'Authorization: Bearer hf_" + "a" * 30 + "' x", "access token"),
    ("true", "in 0 attempts"),
])
def test_export_stops_before_it_writes(runs, tmp_path, command, message):
    write_command(runs, command)
    with pytest.raises(ValueError, match=message):
        export(runs, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_export_wants_tables_that_are_up_to_date(runs, tmp_path):
    trialexport.CARD.write_text(trialexport.CARD.read_text().replace("-20.0 (", "-21.0 (", 1))
    with pytest.raises(ValueError, match="out of date"):
        export(runs, tmp_path / "out")

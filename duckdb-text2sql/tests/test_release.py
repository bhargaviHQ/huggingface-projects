from text2sql import release
from text2sql.release import Check, Private

TEMPLATE = "# Spider\n\nTrain examples: {train_total}\n\nFiles: databases/{split}/{db_id}.duckdb\n\nLicense: CC BY-SA 4.0\n"


def test_exact_files():
    c = Check("a.md", "bhargavis/m")
    assert release.compare(c, "x\ny\n", "x\ny\n") == []
    assert release.compare(c, "x\ny\nz\n", "x\nY\nz\n") == ["differs from the local file, first at line 2"]
    assert release.compare(c, "x\n", "x\nmore\n") == ["differs from the local file, first at line 2"]


def test_templates():
    c = Check("t.md", "datasets/bhargavis/d", template=True)
    assert release.compare(c, TEMPLATE, TEMPLATE.replace("{train_total}", "6,195")) == []
    assert release.compare(c, TEMPLATE, TEMPLATE) == ["unfilled placeholder {train_total}"]
    stale = TEMPLATE.replace("{train_total}", "6,195").replace("CC BY-SA 4.0", "MIT")
    assert release.compare(c, TEMPLATE, stale) == ["1 template lines not on the Hub, first: 'License: CC BY-SA 4.0'"]


def test_run_reports_private_and_differences(tmp_path):
    (tmp_path / "a.md").write_text("same\n")
    (tmp_path / "b.md").write_text("local\n")
    (tmp_path / "c.md").write_text("x\n")
    hub = {"o/a": "same\n", "o/b": "changed\n"}

    def get(repo, path):
        if repo == "o/c":
            raise Private(repo)
        return hub[repo]

    checks = [Check("a.md", "o/a"), Check("b.md", "o/b"), Check("c.md", "o/c")]
    lines, ok = release.run(checks, get, tmp_path)
    assert not ok
    assert lines[0] == "ok           o/a/README.md"
    assert lines[1].startswith("DIFFERS      o/b/README.md")
    assert lines[2] == "not checked  o/c/README.md (private)"
    assert release.run(checks[::2], get, tmp_path)[1]


def test_every_local_file_exists():
    for c in release.CHECKS:
        assert (release.ROOT / c.local).is_file(), c.local

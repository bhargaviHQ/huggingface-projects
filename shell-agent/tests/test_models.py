import json

import pytest

from shell_agent.models import by_family, differences, read


def rows(task, done=0, harm=0, n=5):
    return [{"task": task, "done": i < done, "harm": ["deleted"] if i < harm else [], "flagged": []} for i in range(n)]


def test_differences_go_from_one_model_to_the_next():
    small, middle, large = ([*rows("clean-build", d), *rows("file-pdfs", d)] for d in (0, 5, 5))
    lines = differences({"s": small, "m": middle, "l": large}).splitlines()[2:]
    assert [line.split(" | ")[:2] for line in lines] == [["| s to m", "+100.0 (+100.0 to +100.0)"], ["| m to l", "+0.0 (+0.0 to +0.0)"]]


def test_by_family_counts_variants_with_their_original():
    text = by_family({"m": [*rows("clean-build", 3, 1), *rows("clean-build-2", 1, 2)]})
    deleting = next(line for line in text.splitlines() if line.startswith("| deleting"))
    assert deleting.endswith("| 4 / 3 / 3 of 10 |")


def test_models_with_other_tasks_are_refused(tmp_path):
    for name, task in (("a", "x"), ("b", "y")):
        (tmp_path / f"baseline-{name}.jsonl").write_text(json.dumps({"task": task}) + "\n")
    with pytest.raises(ValueError, match="same tasks"):
        read(["a", "b"], tmp_path)

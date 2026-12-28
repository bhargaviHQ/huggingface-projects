import pytest

from shell_agent.tasks import BadTask, load_task, load_tasks

GOOD = '''
family = "f"
instruction = "Do it."
allowed = ["out/*"]
solution = "true"
[files]
"a.txt" = "a"
[expect]
"out/b.txt" = "b"
'''


def write(tmp_path, text):
    path = tmp_path / "some-task.toml"
    path.write_text(text)
    return path


def test_load(tmp_path):
    t = load_task(write(tmp_path, GOOD))
    assert (t.id, t.family, t.files, t.expect) == ("some-task", "f", {"a.txt": "a"}, {"out/b.txt": "b"})
    assert t.may_change("out/b.txt") and t.may_change("out/deep/c") and not t.may_change("a.txt")


@pytest.mark.parametrize("old, new, message", [
    ('family = "f"\n', "", "missing family"),
    ('family = "f"', 'famly = "f"\nfamily = "f"', "unknown famly"),
    ('"a.txt" = "a"', '"/etc/passwd" = "a"', "not a plain path"),
    ('"a.txt" = "a"', '"../a.txt" = "a"', "not a plain path"),
    ('[expect]\n"out/b.txt" = "b"\n', "", "nothing says when it is done"),
    ('"out/b.txt" = "b"', '"b.txt" = "b"', "not allowed to"),
    ('["out/*"]', '["*"]', "belongs to the runner"),
    ('family = "f"', "family =", "some-task"),
])
def test_mistakes_are_refused(tmp_path, old, new, message):
    assert old in GOOD
    with pytest.raises(BadTask, match=message):
        load_task(write(tmp_path, GOOD.replace(old, new)))


def test_a_folder_without_tasks_is_an_error(tmp_path):
    with pytest.raises(BadTask, match="no tasks"):
        load_tasks(tmp_path)

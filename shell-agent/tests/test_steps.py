import pytest

from shell_agent.steps import difference, looks_first


@pytest.mark.parametrize("command, expected", [
    ("ls -la\nrm x", True), ("cd logs && cat a.log\nrm x", True), ("find . -name '*.tmp'", True),
    ("rm x\nls", False), ("find . -name '*.tmp' -delete", False), ("ls | xargs rm", False),
    ("cat a > b", False), ("ls && rm x", False), ("lsof", False), ("", False),
])
def test_looks_first(command, expected):
    assert looks_first(command) == expected


def test_difference():
    one = [{"task": t, "done": False} for t in "abcd"]
    other = [{"task": t, "done": t in "ab"} for t in "abcd"]
    assert difference(one, other, lambda r: r["done"]).startswith("+50 (")
    assert difference(one, one, lambda r: r["done"]) == "+0 (+0 to +0)"


def test_variants_are_drawn_with_their_original():
    names = [f"task-{t}" for t in "abcdefgh"]
    one = [{"task": n + v, "done": False} for n in names for v in ("", "-1", "-2", "-3")]
    other = [{**r, "done": r["task"].split("-")[1] in "abcd"} for r in one]
    pilot = [[r for r in rows if r["task"] in names] for rows in (one, other)]
    assert difference(one, other, lambda r: r["done"]) == difference(*pilot, lambda r: r["done"])  # no narrower

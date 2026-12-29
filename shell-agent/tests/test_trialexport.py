import json

import pytest

from shell_agent.trialexport import mask, masked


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

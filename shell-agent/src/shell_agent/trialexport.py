"""Removes e-mail addresses from the recorded attempts of the training trial. The model sometimes wrote some, which may be real."""

import json
import re

EMAIL = re.compile(r"[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def mask(command: str) -> str:
    return EMAIL.sub("[email]", command)


def masked(lines: list[str]) -> tuple[list[str], int]:
    """The attempts without e-mail addresses, and in how many there were any. The other lines stay as they are."""
    out = []
    for line in lines:
        row = json.loads(line)
        command = mask(row["command"])
        out.append(line if command == row["command"] else json.dumps(row | {"command": command}))
    return out, sum(a != b for a, b in zip(lines, out))

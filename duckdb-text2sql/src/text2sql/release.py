"""Release check: are the cards and Space files on the Hugging Face Hub the ones in this repository?

    uv run python -m text2sql.release

Read-only: fetches each file from huggingface.co and compares it with the local copy. Model and
Space files must match exactly. Dataset cards are templates filled with counts when the dataset is
built (text2sql.hub), so for those every template line without a placeholder must appear in the
Hub card, and the Hub card must have no unfilled placeholder left. Private repositories cannot be
read without a token and are reported as not checked. Exits with status 1 if anything differs.
"""

from __future__ import annotations

import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
HUB = "https://huggingface.co"
# the names text2sql.hub fills in; other {...} in the cards, such as {db_id} in a path, are literal text
PLACEHOLDER = re.compile(r"\{(?:(?:train|validation|test)_(?:total|verified)|stats_table|feature_table)\}")


@dataclass(frozen=True)
class Check:
    local: str  # path relative to the project
    repo: str  # e.g. "bhargavis/x", "datasets/bhargavis/x", "spaces/bhargavis/x"
    remote: str = "README.md"
    template: bool = False  # dataset card template filled at build time


CHECKS = [
    Check("model_cards/duckdb-text2sql-qwen3.5-0.8b-gguf.md", "bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf"),
    Check("model_cards/duckdb-text2sql-qwen3.5-0.8b-lora.md", "bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora"),
    Check("model_cards/duckdb-text2sql-qwen3.5-0.8b-grpo.md", "bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo"),
    Check("dataset_cards/spider-duckdb.md", "datasets/bhargavis/spider-duckdb", template=True),
    Check("dataset_cards/duckdb-text2sql-synth.md", "datasets/bhargavis/duckdb-text2sql-synth", template=True),
    *[Check(f"web/{f}", "spaces/bhargavis/duckdb-text2sql", f) for f in ("README.md", "index.html", "app.js", "lib.js", "resample.js", "retrieve.js")],
]


class Private(Exception):
    pass


def fetch(repo: str, path: str) -> str:
    url = f"{HUB}/{repo}/raw/main/{path}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "release-check"}), timeout=30) as r:
            return r.read().decode()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise Private(url) from e
        raise


def compare(check: Check, local: str, remote: str) -> list[str]:
    """Problems found; empty when the Hub copy is what it should be."""
    if not check.template:
        if local == remote:
            return []
        diff = next((i for i, (a, b) in enumerate(zip(local.splitlines(), remote.splitlines())) if a != b),
                    min(len(local.splitlines()), len(remote.splitlines())))
        return [f"differs from the local file, first at line {diff + 1}"]
    problems = [f"unfilled placeholder {p}" for p in sorted(set(PLACEHOLDER.findall(remote)))]
    remote_lines = set(remote.splitlines())
    missing = [ln for ln in local.splitlines() if ln.strip() and not PLACEHOLDER.search(ln) and ln not in remote_lines]
    if missing:
        problems.append(f"{len(missing)} template lines not on the Hub, first: {missing[0][:80]!r}")
    return problems


def run(checks: list[Check] = CHECKS, get: Callable[[str, str], str] = fetch, root: Path = ROOT) -> tuple[list[str], bool]:
    lines, ok = [], True
    for c in checks:
        where = f"{c.repo}/{c.remote}"
        try:
            problems = compare(c, (root / c.local).read_text(), get(c.repo, c.remote))
        except Private:
            lines.append(f"not checked  {where} (private)")
            continue
        except Exception as e:  # network errors, missing files
            problems = [f"could not fetch: {e}"]
        ok &= not problems
        lines.append(("ok           " if not problems else "DIFFERS      ") + where + "".join(f"\n    {p}" for p in problems))
    return lines, ok


if __name__ == "__main__":
    out, all_ok = run()
    print("\n".join(out))
    sys.exit(0 if all_ok else 1)

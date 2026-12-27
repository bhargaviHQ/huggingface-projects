"""Fail if any file git tracks contains an email address, a path into a home directory, or an
access token. Runs in CI for every project in this repository.

    python3 scripts/check_privacy.py          # check the repository
    python3 scripts/check_privacy.py --test   # check the patterns themselves
    python3 scripts/check_privacy.py FILE ... # check these files, tracked or not, before publishing them

Only the standard library, so it runs without installing anything. Files that contain the marker
"privacy-check: examples" are skipped; they hold fake examples on purpose (tests of checks like this).
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = "privacy-check: " + "examples"  # split so this file is not skipped by its own marker

PATTERNS = {
    "email address": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b"),
    "home directory path": re.compile(r"/(?:Users|home)/(?!runner\b)[A-Za-z0-9._-]+/"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "GitHub token": re.compile(r"\b(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{20,}"),
    "OpenAI-style key": re.compile(r"\bsk-[A-Za-z0-9]{32,}"),
}
ALLOWED_EMAILS = re.compile(r"noreply|example\.(com|org)$|^git@github\.com$")
SKIP_SUFFIXES = {".parquet", ".duckdb", ".png", ".jpg", ".gguf", ".lock", ".zip"}


def find_problems(text: str) -> list[str]:
    found = []
    for kind, pattern in PATTERNS.items():
        for m in pattern.finditer(text):
            if kind == "email address" and ALLOWED_EMAILS.search(m.group()):
                continue
            found.append(f"{kind}: {m.group()}")
    return found


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         cwd=ROOT, capture_output=True, check=True).stdout
    return [ROOT / p for p in out.decode().split("\0") if p and Path(p).suffix not in SKIP_SUFFIXES]


def check(paths: list[Path]) -> list[str]:
    problems = []
    for path in paths:
        if not path.is_file():
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        if MARKER in text:
            continue
        problems += [f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}: {p}" for p in find_problems(text)]
    return problems


def self_test() -> None:
    fake_user = "jane" + ".doe"
    assert find_problems(f"contact {fake_user}@gmail.com") == [f"email address: {fake_user}@gmail.com"]
    assert find_problems("see /Users/jane/models") == ["home directory path: /Users/jane/"]
    assert find_problems("hf_" + "a" * 34)[0].startswith("Hugging Face token")
    assert find_problems("ghp_" + "b" * 36)[0].startswith("GitHub token")
    assert find_problems("1+x@users.noreply.github.com, git@github.com:org/repo, ~/models") == []
    with tempfile.TemporaryDirectory() as folder:  # a file outside the repository
        path = Path(folder) / "samples.jsonl"
        path.write_text(f"{fake_user}@gmail.com")
        assert check([path]) == [f"{path}: email address: {fake_user}@gmail.com"]
    assert find_problems("npm/@wllama/wllama@4.0.0, duckdb-wasm@1.33.1-dev57.0, /home/runner/work") == []


if __name__ == "__main__":
    if "--test" in sys.argv:
        self_test()
        print("patterns ok")
        sys.exit(0)
    paths = [Path(a).resolve() for a in sys.argv[1:]] or tracked_files()
    if missing := [str(p) for p in paths if sys.argv[1:] and not p.is_file()]:
        sys.exit(f"not a file: {', '.join(missing)}")
    found = check(paths)
    print("\n".join(found) if found else f"no personal data or tokens in {len(paths)} files")
    sys.exit(1 if found else 0)

"""Nothing personal or secret in the files git tracks: no email addresses, no paths into someone's
home directory, no access tokens. Runs in CI, so a slip fails the build before it is merged.

The fake addresses and paths below are test inputs (privacy-check: examples), so the repository-wide
check in scripts/check_privacy.py skips this file."""

import re
import subprocess
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]

PATTERNS = {
    "email address": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b"),
    "home directory path": re.compile(r"/(?:Users|home)/(?!runner\b)[A-Za-z0-9._-]+/"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "GitHub token": re.compile(r"\b(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{20,}"),
    "OpenAI-style key": re.compile(r"\bsk-[A-Za-z0-9]{32,}"),
}
# addresses that are fine to publish
ALLOWED_EMAILS = re.compile(r"noreply|example\.(com|org)$|^git@github\.com$")
# binary or generated files that are not text
SKIP_SUFFIXES = {".parquet", ".duckdb", ".png", ".jpg", ".gguf", ".lock"}


def tracked_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                             cwd=PROJECT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [PROJECT / p for p in out.decode().split("\0") if p and Path(p).suffix not in SKIP_SUFFIXES]


def find_problems(text: str) -> list[str]:
    found = []
    for kind, pattern in PATTERNS.items():
        for m in pattern.finditer(text):
            if kind == "email address" and (ALLOWED_EMAILS.search(m.group()) or "/" in m.group()):
                continue
            found.append(f"{kind}: {m.group()}")
    return found


def test_patterns_catch_what_they_should():
    assert find_problems("contact jane.doe@gmail.com") == ["email address: jane.doe@gmail.com"]
    assert find_problems("see /Users/jane/models/x.gguf") == ["home directory path: /Users/jane/"]
    assert find_problems("HF_TOKEN=hf_" + "a" * 34)[0].startswith("Hugging Face token")
    assert find_problems("ghp_" + "b" * 36)[0].startswith("GitHub token")
    assert find_problems("Co-authored: 1+x@users.noreply.github.com, git@github.com:org/repo") == []
    assert find_problems("~/models and /home/runner/work are fine") == []
    assert find_problems("npm/@wllama/wllama@4.0.0 and duckdb-wasm@1.33.1-dev57.0") == []


def test_no_personal_data_or_secrets_in_tracked_files():
    problems = []
    for path in tracked_files():
        if path.resolve() == Path(__file__).resolve() or not path.is_file():
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        problems += [f"{path.relative_to(PROJECT)}: {p}" for p in find_problems(text)]
    assert not problems, "\n".join(problems)


def test_version_is_consistent():
    """pyproject, the package and the newest released changelog entry (not Unreleased) name the same version."""
    import tomllib

    import text2sql

    version = tomllib.loads((PROJECT / "pyproject.toml").read_text())["project"]["version"]
    newest = re.search(r"^## (\d\S*)", (PROJECT / "CHANGELOG.md").read_text(), re.M).group(1)
    assert version == text2sql.__version__ == newest

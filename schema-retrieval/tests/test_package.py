import tomllib
from pathlib import Path

import schema_retrieval


def test_version_matches_pyproject():
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert pyproject["project"]["version"] == schema_retrieval.__version__

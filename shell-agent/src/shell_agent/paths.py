"""Where the tasks, the Dockerfile and the results are: in the repository, or in an installed package."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
INSTALLED = (PACKAGE / "data").is_dir()  # the build puts the files there, see pyproject.toml
DATA = PACKAGE / "data" if INSTALLED else PACKAGE.parents[1]
RESULTS = (Path.cwd() if INSTALLED else DATA) / "results"

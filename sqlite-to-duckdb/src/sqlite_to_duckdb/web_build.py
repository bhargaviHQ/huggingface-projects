"""Files the static Space needs besides space/ itself: this project's Python code and where to get sqlglot.

    python -m sqlite_to_duckdb.web_build            # writes space/data/

The page runs the same Python as the tests, in the visitor's browser with Pyodide. python.zip holds only
the modules the page imports; manifest.json pins the sqlglot wheel to the version in uv.lock.
"""

from __future__ import annotations

import base64
import json
import sys
import tomllib
import zipfile
from pathlib import Path

import text2sql

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "space" / "data"
MODULES = {
    Path(text2sql.__file__).parent: ["__init__", "aliases", "compare", "schemas", "spider"],
    Path(__file__).parent: ["__init__", "convert", "demo", "verify"],
}


def sqlglot_wheel(lock: Path = ROOT / "uv.lock") -> dict[str, str]:
    """URL of the pure Python wheel in uv.lock, and its hash in the form fetch() checks."""
    packages = tomllib.loads(lock.read_text())["package"]
    wheels = next(p["wheels"] for p in packages if p["name"] == "sqlglot")
    wheel = next(w for w in wheels if w["url"].endswith("-py3-none-any.whl"))
    digest = bytes.fromhex(wheel["hash"].removeprefix("sha256:"))
    return {"url": wheel["url"], "integrity": "sha256-" + base64.b64encode(digest).decode()}


def build(out: Path = OUT) -> list[str]:
    """Write python.zip and manifest.json; returns the names in the zip."""
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out / "python.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for folder, names in MODULES.items():
            for name in names:
                z.write(folder / f"{name}.py", f"{folder.name}/{name}.py")
        files = z.namelist()
    (out / "manifest.json").write_text(json.dumps({"sqlglot": sqlglot_wheel()}, indent=1) + "\n")
    return files


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    print(f"wrote {target}/manifest.json and python.zip with {len(build(target))} modules")

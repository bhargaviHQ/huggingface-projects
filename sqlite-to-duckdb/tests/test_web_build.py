import json
import subprocess
import sys
import zipfile

from sqlite_to_duckdb import web_build


def test_the_zip_runs_without_the_installed_packages(tmp_path):
    files = web_build.build(tmp_path)
    assert "sqlite_to_duckdb/demo.py" in files and "text2sql/spider.py" in files
    with zipfile.ZipFile(tmp_path / "python.zip") as z:
        z.extractall(tmp_path / "py")
    # the zip's modules come first on the path; a module missing from it would be found elsewhere, so check
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from sqlite_to_duckdb import demo; "
            "mods = [m for n, m in sys.modules.items() if n.split('.')[0] in ('text2sql', 'sqlite_to_duckdb')]; "
            "assert all(m.__file__.startswith(sys.argv[1]) for m in mods), mods; "
            "assert 'pyarrow' not in sys.modules; "
            "print(demo.answer('SELECT 1').duckdb_sql)")
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "py")], capture_output=True, text=True)
    assert out.stdout.strip() == "SELECT 1", out.stderr


def test_the_manifest_pins_sqlglot(tmp_path):
    import sqlglot

    web_build.build(tmp_path)
    wheel = json.loads((tmp_path / "manifest.json").read_text())["sqlglot"]
    assert f"sqlglot-{sqlglot.__version__}-" in wheel["url"] and wheel["integrity"].startswith("sha256-")

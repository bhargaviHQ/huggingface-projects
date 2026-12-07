import json

import duckdb
import pytest

from text2sql import web_demo
from text2sql.schemas import build_all


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("web")
    return out, web_demo.build(out)


def test_manifest_matches_written_file(built):
    out, manifest = built
    assert json.loads((out / "manifest.json").read_text()) == manifest
    assert set(manifest["databases"]) == {"ecommerce", "flights", "hr", "web"}
    assert manifest["model_url"].endswith(".gguf")


def test_tables_rebuild_from_schema_and_parquet(built, tmp_path):
    """What the page does in the browser gives back the original data."""
    out, manifest = built
    originals = build_all(tmp_path / "orig")
    for name, db in manifest["databases"].items():
        with duckdb.connect() as con:
            con.execute(db["schema"])
            for t in db["tables"]:
                con.execute(f"INSERT INTO {t['name']} SELECT * FROM read_parquet('{out / t['file']}')")
            con.execute(f"ATTACH '{originals[name]}' AS orig (READ_ONLY)")
            for t in db["tables"]:
                n = con.execute(f"SELECT count(*) FROM {t['name']}").fetchone()[0]
                diff = con.execute(f"SELECT count(*) FROM (SELECT * FROM {t['name']} EXCEPT ALL "
                                   f"SELECT * FROM orig.{t['name']})").fetchone()[0]
                assert n > 0 and diff == 0
                assert n == con.execute(f"SELECT count(*) FROM orig.{t['name']}").fetchone()[0]


def test_prompt_is_the_training_prompt(built, tok):
    from text2sql import sft

    _, manifest = built
    for db in manifest["databases"].values():
        q = db["examples"][0]
        assert db["prompt_head"] + q + db["prompt_tail"] == sft.prompt_text(tok, db["schema"], q)


def test_prompt_template_is_the_training_prompt(built, tok):
    from text2sql import sft

    _, manifest = built
    p = manifest["prompt"]
    schema = "CREATE TABLE sales(region VARCHAR, amount DOUBLE);"
    q = "Total amount per region?"
    assert p["before_schema"] + schema + p["before_question"] + q + p["after_question"] == sft.prompt_text(tok, schema, q)
    for db in manifest["databases"].values():
        assert p["before_schema"] + db["schema"] + p["before_question"] == db["prompt_head"]
        assert p["after_question"] == db["prompt_tail"]

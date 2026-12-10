import importlib.util
import json

import pytest

from schema_retrieval import train
from schema_retrieval.embed import MODELS


def _write(path, n):
    rows = [{"id": f"q{i}", "anchor": f"question {i}", "positive": f"t{i}: a", "negative": f"u{i}: b"} for i in range(n)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_load_rows_is_seeded_and_drops_ids(tmp_path):
    _write(tmp_path / "t.jsonl", 20)
    a = train.load_rows(tmp_path / "t.jsonl")
    assert a == train.load_rows(tmp_path / "t.jsonl") and len(a) == 20
    assert set(a[0]) == {"anchor", "positive", "negative"}
    assert [r["anchor"] for r in a] != [f"question {i}" for i in range(20)]  # shuffled
    assert train.load_rows(tmp_path / "t.jsonl", max_rows=5) == a[:5]


def _cached(model):
    """The embed group is installed and the model is already downloaded (CI has neither)."""
    if importlib.util.find_spec("sentence_transformers") is None:
        return False
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(model.repo, "config.json", revision=model.revision), str)


@pytest.mark.skipif(not _cached(MODELS["bge-small"]), reason="needs the embed group and bge-small in the local cache")
def test_train_two_steps_and_load(tmp_path, concert_ddl):
    from schema_retrieval.embed import EmbeddingRetriever
    from schema_retrieval.schema import Schema

    _write(tmp_path / "t.jsonl", 16)
    info = train.train(train.load_rows(tmp_path / "t.jsonl"), "bge-small", tmp_path / "m", batch_size=8)
    assert info["steps"] == 2 and info["rows"] == 16
    assert json.loads((tmp_path / "m" / "training_info.json").read_text()) == info
    r = EmbeddingRetriever("tuned", path=str(tmp_path / "m"))
    assert r.query_prefix == MODELS["bge-small"].query_prefix  # saved with the model
    assert sorted(r.rank_tables("How many singers?", Schema.from_ddl(concert_ddl))) == [
        "concert", "singer", "singer_in_concert", "stadium"]

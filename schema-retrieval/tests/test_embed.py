import pytest

from schema_retrieval import embed, evaluate
from schema_retrieval.embed import EmbeddingRetriever, column_text, table_text, words
from schema_retrieval.lexical import tokenize
from schema_retrieval.schema import Schema


@pytest.fixture
def schema(concert_ddl):
    return Schema.from_ddl(concert_ddl)


class BagOfWords:
    """Stand-in for a model: one dimension per stemmed word, so similarity is word overlap."""

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        rows = []
        for text in texts:
            idx = [self.vocab.setdefault(w, len(self.vocab)) for w in tokenize(text)]
            rows.append(idx)
        return [[float(sum(i == d for i in idx)) for d in range(256)] for idx in rows]


def test_texts(schema):
    assert words("Song_release_year") == "song release year"
    assert table_text(schema, "singer_in_concert") == "singer in concert: concert id, singer id"
    assert column_text(schema, "singer", "Song_Name") == "singer song name"


def test_ranks_with_any_encoder(schema):
    r = EmbeddingRetriever("fake", encoder=BagOfWords())
    assert r.rank_tables("What is the capacity of each stadium?", schema)[0] == "stadium"
    cols = r.rank_columns("What is the capacity of each stadium?", schema)
    assert cols[0] == "stadium.capacity" and sorted(cols) == sorted(schema.columns())


def test_schema_and_question_are_encoded_once(schema):
    enc = BagOfWords()
    r = EmbeddingRetriever("fake", encoder=enc, query_prefix="query: ")
    for _ in range(2):
        r.rank_tables("How many singers?", schema)
        r.rank_columns("How many singers?", schema)
    assert len(enc.calls) == 2  # schema texts, then the question
    assert enc.calls[1] == ["query: How many singers?"]


def test_models_are_pinned_and_registered():
    for name, model in embed.MODELS.items():
        assert len(model.revision) == 40 and name in evaluate.RETRIEVERS
    with pytest.raises(ValueError):
        EmbeddingRetriever("no-such-model")

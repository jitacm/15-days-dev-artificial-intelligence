import pytest
from src.similarity import search, matrix
from src.data_loader import load

df, pairs = load()
q = df.loc[1].title + " " + df.loc[1].description


def test_rank():
    assert search(df, q).index[0] == 1


def test_threshold():
    assert search(df, "unknownword", 0.1).empty


def test_self():
    assert 1 not in search(df, q, exclude=1).index


def test_empty():
    with pytest.raises(ValueError):
        search(df, "")


def test_shape():
    assert matrix(df, [q, q]).shape == (2, len(df))


def test_split():
    assert not set(pairs.issue_a) & set(pairs.issue_b)
 def test_unknown_exclude():
    assert not search(df, q, exclude=9999).empty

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


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf"), float("-inf")])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="Threshold must be a finite number between 0 and 1"):
        search(df, q, threshold)


@pytest.mark.parametrize("threshold", [0, 0.2, 1])
def test_valid_threshold_boundaries(threshold):
    search(df, q, threshold)

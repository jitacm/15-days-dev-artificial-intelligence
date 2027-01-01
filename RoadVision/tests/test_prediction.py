import numpy as np
import pytest

from src.data_loader import LABELS, encode
from src.cnn_model import build
from src.prediction import scores


def test_mapping():
    assert LABELS["14"] == "Stop"


def test_output():
    result = scores(build(), np.zeros((32, 32, 3), dtype="uint8"))
    assert result.shape == (12,) and np.isclose(sum(result), 1)


def test_encoding():
    assert [encode(k) for k in LABELS] == list(range(12))


class FakeTensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def numpy(self):
        return self.values


class FakeModel:
    def __init__(self, values):
        self.values = values

    def __call__(self, inputs, training=False):
        return FakeTensor(self.values)


def test_invalid_output_shape():
    model = FakeModel([[0.5, 0.5]])

    with pytest.raises(ValueError, match="all 12 traffic sign classes"):
        scores(model, np.zeros((32, 32, 3), dtype="uint8"))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_scores(value):
    output = np.zeros((1, 12), dtype="float32")
    output[0, 0] = value
    model = FakeModel(output)

    with pytest.raises(ValueError, match="non-finite"):
        scores(model, np.zeros((32, 32, 3), dtype="uint8"))

import pytest
import numpy as np
import pandas as pd
from src.anomaly_detector import fit
from src.prediction import score, inspect
from src.data_loader import load, FEATURES, FLAGS
from src.evaluation import failure_modes

df = load().head(120).copy()
df.loc[0, FEATURES[0]] = np.nan
model = fit(df)


def test_impute():
    assert np.isfinite(score(model, df).score.iloc[0])


def test_model():
    assert model[-1].n_features_in_ == 5


def test_shape():
    assert score(model, df).flag.shape == (120,)


def test_value():
    assert score(model, df).score.std() > 0


def test_input():
    with pytest.raises(ValueError):
        inspect(model, [1, 2, 3, 4, np.inf])


@pytest.fixture
def modes():
    # Rows: caught TWF, missed TWF and OSF together, missed OSF, benign alert.
    out = pd.DataFrame(0, index=range(4), columns=FLAGS)
    out.loc[[0, 1], "TWF"] = 1
    out.loc[[1, 2], "OSF"] = 1
    out["flag"] = [True, False, False, True]
    return failure_modes(out)


def test_mode_counts(modes):
    assert modes.loc["TWF", ["Failures", "Alerted", "Missed"]].tolist() == [2, 1, 1]
    assert modes.loc["TWF", "Recall"] == 0.5


def test_mode_overlap(modes):
    assert modes.loc["OSF", ["Failures", "Alerted", "Missed"]].tolist() == [2, 0, 2]
    assert modes.loc["OSF", "Recall"] == 0


def test_mode_without_failures(modes):
    assert modes.loc["HDF", "Failures"] == 0
    assert np.isnan(modes.loc["HDF", "Recall"])


def test_mode_order(modes):
    assert list(modes.index) == ["TWF", "HDF", "PWF", "OSF", "RNF"]

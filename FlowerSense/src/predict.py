"""Predict a single example with a fitted model."""

import pandas as pd

from .load_data import FEATURES


def predict(model, values, feature_names=FEATURES):
    """Attach training column names to one row of measurements (cm).

    Parameters
    ----------
    model : fitted scikit-learn estimator
        Estimator exposing a ``predict`` method.
    values : sequence of float
        Single specimen measurements in centimetres, ordered to match
        ``feature_names``.
    feature_names : sequence of str, optional
        Ordered feature column names expected by ``model``. Defaults to
        :data:`src.load_data.FEATURES`.

    Returns
    -------
    str
        Predicted species label.
    """
    columns = list(feature_names)
    row = list(values)
    if len(row) != len(columns):
        raise ValueError(
            f"Expected {len(columns)} measurements ({columns}), got {len(row)}."
        )
    sample = pd.DataFrame([row], columns=columns)
    return model.predict(sample)[0]

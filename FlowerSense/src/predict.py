
"""Predict a single example with a fitted model."""

import math

import pandas as pd

from .load_data import FEATURES


def predict(model, values):
    """Validate measurements and predict one flower species."""
    if len(values) != len(FEATURES):
        raise ValueError(
            f"Expected {len(FEATURES)} measurements, got {len(values)}."
        )

    try:
        measurements = [float(value) for value in values]
    except (TypeError, ValueError):
        raise ValueError("All measurements must be numeric.") from None

    if not all(math.isfinite(value) for value in measurements):
        raise ValueError("Measurements must be finite numbers.")

    if not all(value > 0 for value in measurements):
        raise ValueError("All measurements must be greater than zero.")

    sample = pd.DataFrame([measurements], columns=FEATURES)
    return model.predict(sample)[0]


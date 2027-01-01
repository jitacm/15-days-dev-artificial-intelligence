"""Infer and validate scores from a local training run."""

import numpy as np

from .data_loader import MODEL, NAMES
from .preprocessing import normalize


def restore():
    from tensorflow.keras.models import load_model

    return load_model(MODEL, compile=False, safe_mode=True)


def scores(model, x):
    output = model(normalize(x[None]), training=False).numpy()

    if output.shape != (1, len(NAMES)):
        raise ValueError("Model must return scores for all 12 traffic sign classes.")

    result = output[0]

    if not np.isfinite(result).all():
        raise ValueError("Model returned non-finite prediction scores.")

    return result

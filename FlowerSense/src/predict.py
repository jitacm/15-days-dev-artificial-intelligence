"""Load a trusted local trained model and make validated predictions."""
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from .load_data import FEATURES
from .train import MODEL_PATH


def load_model(path=MODEL_PATH):
    # joblib uses pickle; never load an untrusted artifact.
    if not path.exists():
        raise FileNotFoundError("Model not found. Run python -m src.train first.")
    metadata = json.loads(path.with_name("metadata.json").read_text())
    if metadata["versions"]["scikit-learn"] != sklearn.__version__:
        raise ValueError("Model scikit-learn version differs. Run python -m src.train to retrain locally.")
    model = joblib.load(path)
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError("Model feature schema does not match FlowerSense.")
    return model


def sample_frame(values):
    arr = np.asarray(values, dtype=float)
    if arr.shape != (len(FEATURES),) or not np.isfinite(arr).all() or (arr <= 0).any():
        raise ValueError("Provide exactly four finite, positive measurements in centimetres.")
    return pd.DataFrame([arr], columns=FEATURES)


def predict(model, values):
    return model.predict(sample_frame(values))[0]


def predict_details(model, values):
    sample = sample_frame(values)
    probabilities = model.predict_proba(sample)[0]
    return {"species": str(model.predict(sample)[0]),
            "probabilities": {str(label): float(value) for label, value in zip(model.classes_, probabilities)}}

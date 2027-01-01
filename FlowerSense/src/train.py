
"""Model training, evaluation and persistence."""

from pathlib import Path

import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "flower_model.pkl"


def split_data(features, target):
    return train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )


def make_model():
    return KNeighborsClassifier(n_neighbors=5)


def evaluate(model, features, target):
    return accuracy_score(target, model.predict(features))


def get_confusion_matrix(model, features, target):
    predictions = model.predict(features)
    return confusion_matrix(
        target,
        predictions,
        labels=model.classes_,
    )


def get_classification_report(model, features, target):
    predictions = model.predict(features)
    return classification_report(
        target,
        predictions,
        labels=model.classes_,
        target_names=model.classes_,
        zero_division=0,
    )


def save_model(model):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved at: {MODEL_PATH}")


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Train the model first."
        )

    return joblib.load(MODEL_PATH)

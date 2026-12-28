"""Train a house price prediction model."""

import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

from src.load_data import load_data


def split_data():
    """Load and split dataset."""

    df = load_data()

    X = df.drop("price", axis=1)
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_train, y_test


def make_model():
    """Create preprocessing and regression pipeline."""

    df = load_data()
    X = df.drop("price", axis=1)

    categorical_columns = X.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    numerical_columns = X.select_dtypes(
        exclude=["object", "str"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            ),
            (
                "numerical",
                "passthrough",
                numerical_columns
            )
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression())
        ]
    )

    return model


from sklearn.metrics import mean_absolute_error, r2_score


def evaluate(model, X_test, y_test):
    """Evaluate model performance."""

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\nModel Evaluation")
    print("------------------------------")
    print("Mean Absolute Error:", round(mae, 2))
    print("R2 Score:", round(r2, 4))

    return mae, r2


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split_data()

    model = make_model()

    model.fit(X_train, y_train)

    print("PricePredict | Model Training")
    print("--------------------------------")
    print("Training completed successfully!")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    evaluate(model, X_test, y_test)

        # Save trained model
    MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "house_price_model.pkl"

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved successfully!")

"""Main entry point for PricePredict."""

from src.train import split_data, make_model, evaluate
import joblib
from pathlib import Path


def main():
    print("PricePredict | House Price Prediction")
    print("--------------------------------------")

    X_train, X_test, y_train, y_test = split_data()

    model = make_model()

    print("\nTraining model...")
    model.fit(X_train, y_train)

    evaluate(model, X_test, y_test)

    model_path = (
        Path(__file__).resolve().parent
        / "models"
        / "house_price_model.pkl"
    )

    joblib.dump(model, model_path)

    print("\nModel saved successfully!")
    print("Project completed successfully!")


if __name__ == "__main__":
    main()

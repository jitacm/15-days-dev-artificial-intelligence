

"""Predict house prices using user input."""

import joblib
import pandas as pd
from pathlib import Path


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "house_price_model.pkl"
)


def predict_price():
    """Predict house price from user input."""

    model = joblib.load(MODEL_PATH)

    print("PricePredict | House Price Prediction")
    print("--------------------------------------")

    area = int(input("Enter area: "))
    bedrooms = int(input("Enter bedrooms: "))
    bathrooms = int(input("Enter bathrooms: "))
    stories = int(input("Enter stories: "))
    parking = int(input("Enter parking spaces: "))

    mainroad = input("Main road (yes/no): ").lower()
    guestroom = input("Guest room (yes/no): ").lower()
    basement = input("Basement (yes/no): ").lower()
    hotwaterheating = input("Hot water heating (yes/no): ").lower()
    airconditioning = input("Air conditioning (yes/no): ").lower()
    prefarea = input("Preferred area (yes/no): ").lower()

    furnishingstatus = input(
        "Furnishing status (furnished/semi-furnished/unfurnished): "
    ).lower()

    house = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "parking": parking,
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus
    }])

    prediction = model.predict(house)

    print("\nPredicted House Price:", round(prediction[0], 2))


if __name__ == "__main__":
    predict_price()

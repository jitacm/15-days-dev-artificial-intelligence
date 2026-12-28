
"""Load and inspect the house price dataset."""

import pandas as pd
from pathlib import Path


# Dataset file location
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "dataset.csv"


def load_data():
    """Load dataset from CSV file."""
    df = pd.read_csv(DATA_PATH)
    return df


if __name__ == "__main__":
    df = load_data()

    print("PricePredict | Dataset Information")
    print("----------------------------------")

    print("Dataset Shape:", df.shape)

    print("\nFirst 5 Rows:")
    print(df.head())

    print("\nColumn Information:")
    print(df.info())

    print("\nMissing Values:")
    print(df.isnull().sum())

    
    print("\nStatistical Summary:")
    print(df.describe())

    print("\nFurnishing Status Count:")
    print(df["furnishingstatus"].value_counts())

    print("\nParking Count:")
    print(df["parking"].value_counts())

    print("\nPrice Statistics:")
    print("Minimum Price:", df["price"].min())
    print("Maximum Price:", df["price"].max())
    print("Average Price:", df["price"].mean())

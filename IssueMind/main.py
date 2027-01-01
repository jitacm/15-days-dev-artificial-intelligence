"""Evaluate the offline baseline."""

from src.data_loader import load
from src.evaluation import evaluate

if __name__ == "__main__":
    records = load()
    if not records:
        raise ValueError("Loaded dataset is empty.")
    print(evaluate(records[-2:])
    

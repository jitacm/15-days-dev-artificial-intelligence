"""Evaluate the offline baseline."""

from src.data_loader import load
from src.evaluation import evaluate

if __name__ == "__main__":
    print(evaluate(*load())[:2])

"""Reproducible linear regression baseline."""
from math import sqrt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


def split_data(features, target):
    """Reserve one fifth of the rows before fitting anything."""
    return train_test_split(
        features, target, test_size=0.2, random_state=42
    )


def make_model():
    """Return an unfitted estimator."""
    return LinearRegression()


def evaluate(model, features, target):
    """Measure mean absolute error on unseen rows."""
    return mean_absolute_error(target, model.predict(features))


def evaluate_rmse(model, features, target):
    """Measure root mean squared error on unseen rows."""
    return sqrt(mean_squared_error(target, model.predict(features)))

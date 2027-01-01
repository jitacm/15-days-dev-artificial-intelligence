"""Fitted transformations: scale numeric data and encode categorical predictors."""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from .load_data import NUMERIC,CATEGORICAL

def make_preprocessor(numeric=None,categorical=None,scale=True):
    numeric=NUMERIC if numeric is None else numeric
    categorical=CATEGORICAL if categorical is None else categorical
    return ColumnTransformer([
        ("num",StandardScaler() if scale else "passthrough",numeric),
        ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),categorical)
    ],remainder="drop",verbose_feature_names_out=False)

"""Load trusted persisted pipelines and predict source-unit price."""
from collections.abc import Mapping
import numpy as np
import pandas as pd
import joblib
from .load_data import FEATURES,NUMERIC,CATEGORIES,MODELS

def make_sample(values):
    if isinstance(values,Mapping):
        if set(values)!=set(FEATURES): raise ValueError("Supply all 12 named features")
        row={k:values[k] for k in FEATURES}
    else:
        if len(values)!=len(FEATURES): raise ValueError("Supply all 12 features in documented order")
        row=dict(zip(FEATURES,values))
    for key in NUMERIC:
        v=float(row[key])
        if not np.isfinite(v) or v<0 or (key!="parking" and v==0) or (key!="area" and int(v)!=v):
            raise ValueError(f"Invalid {key}")
        row[key]=v
    for key,options in CATEGORIES.items():
        v=str(row[key]).strip().lower()
        if v not in options: raise ValueError(f"{key} must be one of {options}")
        row[key]=v
    return pd.DataFrame([row],columns=FEATURES)

def restore(path=MODELS/"best_regressor.joblib"):
    return joblib.load(path)

def predict(model,values):
    return float(model.predict(make_sample(values))[0])

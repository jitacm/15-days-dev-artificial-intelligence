"""Validated, immutable data contract; hold identical feature rows together."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/raw/dataset.csv"
MODELS=ROOT/"models"
REPORTS=ROOT/"reports"
PROCESSED=ROOT/"data/processed"
TARGET="price"
NUMERIC=["area","bedrooms","bathrooms","stories","parking"]
BINARY=["mainroad","guestroom","basement","hotwaterheating","airconditioning","prefarea"]
CATEGORICAL=BINARY+["furnishingstatus"]
FEATURES=NUMERIC+CATEGORICAL
CATEGORIES={**{col:["no","yes"] for col in BINARY},"furnishingstatus":["unfurnished","semi-furnished","furnished"]}
SEED=42

def load_data(path=DATA):
    frame=pd.read_csv(path)
    missing=set(FEATURES+[TARGET])-set(frame)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty: raise ValueError("Dataset is empty")
    frame=frame[[TARGET]+FEATURES].copy()
    if frame.isna().any().any(): raise ValueError("Dataset contains missing cells")
    for col in NUMERIC+[TARGET]:
        frame[col]=pd.to_numeric(frame[col],errors="raise")
        if not np.isfinite(frame[col]).all(): raise ValueError(f"Non-finite {col}")
        if (frame[col]<0).any() or (col!="parking" and (frame[col]==0).any()):
            raise ValueError(f"Invalid nonpositive {col}")
        if col in NUMERIC[1:] and (frame[col]%1!=0).any(): raise ValueError(f"Noninteger {col}")
    for col,values in CATEGORIES.items():
        frame[col]=frame[col].astype(str).str.strip().str.lower()
        if not set(frame[col]).issubset(values): raise ValueError(f"Invalid categories in {col}")
    return frame

def select_data(frame):
    return frame[FEATURES],frame[TARGET]

def feature_groups(X):
    # Identical 12-variable predictor vectors share a group, irrespective of price.
    return pd.util.hash_pandas_object(X[FEATURES],index=False).astype(str).to_numpy()

def split_data(features,target):
    groups=feature_groups(features)
    i=np.arange(len(features))
    dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=SEED).split(i,groups=groups))
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=SEED).split(dev,groups=groups[dev]))
    splits={"train":np.sort(dev[tr]),"validation":np.sort(dev[va]),"test":np.sort(test)}
    assert sum(map(len,splits.values()))==len(features)
    assert len(set(np.concatenate(list(splits.values()))))==len(features)
    group_sets=[set(groups[idx]) for idx in splits.values()]
    assert not any(a&b for i,a in enumerate(group_sets) for b in group_sets[i+1:])
    return splits

def fingerprint(path=DATA):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def make_manifest(X,y,splits):
    manifest=pd.DataFrame({"row_id":np.arange(len(X)),"feature_group":feature_groups(X),"price":y.to_numpy()})
    manifest["split"]=""
    for label,idx in splits.items(): manifest.loc[idx,"split"]=label
    return manifest

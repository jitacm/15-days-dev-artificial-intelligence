import numpy as np
import pandas as pd
import pytest
from src.load_data import *
from src.preprocessing import make_preprocessor

def test_dataset():
    f=load_data()
    assert f.shape==(545,13) and not f.isna().any().any()
    X,y=select_data(f)
    assert list(X)==FEATURES and TARGET not in X and len(y)==545

def test_group_splits_are_disjoint_and_deterministic():
    X,y=select_data(load_data())
    a=split_data(X,y); b=split_data(X,y)
    groups=feature_groups(X)
    for k in a: np.testing.assert_array_equal(a[k],b[k])
    assert sum(map(len,a.values()))==len(X)
    assert len(set(np.concatenate(list(a.values()))))==len(X)
    masks=[set(groups[i]) for i in a.values()]
    assert not any(x&y for i,x in enumerate(masks) for y in masks[i+1:])
    assert [len(a[k]) for k in ("train","validation","test")]==[325,112,108]

def test_split_manifest():
    X,y=select_data(load_data())
    s=split_data(X,y); m=make_manifest(X,y,s)
    assert m.row_id.is_unique and m.groupby("feature_group").split.nunique().max()==1
    saved=pd.read_csv(PROCESSED/"split_manifest.csv",dtype={"feature_group":str})
    assert m.split.tolist()==saved.split.tolist()
    assert m.feature_group.tolist()==saved.feature_group.tolist()

def test_fit_scaler_only_on_train():
    X,y=select_data(load_data())
    s=split_data(X,y)
    p=make_preprocessor().fit(X.iloc[s["train"]])
    np.testing.assert_allclose(p.named_transformers_["num"].mean_,X.iloc[s["train"]][NUMERIC].mean().to_numpy())
    assert p.transform(X.iloc[s["test"]]).shape[0]==len(s["test"])

def test_validation_rejects_invalid_file(tmp_path):
    f=load_data().drop(columns="price")
    p=tmp_path/"missing.csv"; f.to_csv(p,index=False)
    with pytest.raises(ValueError,match="Missing columns"): load_data(p)

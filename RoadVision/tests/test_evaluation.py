import numpy as np
import pytest
from src.data_loader import CLASSES, NAMES, FILE, validate, load_full, REPORTS
from src.evaluation import metrics, details, aligned_proba
from train import triangle
import json
import pandas as pd

def test_perfect_multiclass():
    y=np.tile(CLASSES,2)
    p=np.eye(len(CLASSES))[y]
    d=details(y,p)
    assert d["metrics"]["accuracy"]==1
    assert d["metrics"]["roc_auc_macro_ovr"]==1
    assert d["metrics"]["macro_f1"]==1
    assert np.array_equal(d["cm"],np.eye(len(CLASSES),dtype=int)*2)
    assert np.allclose(np.asarray(d["cm_normalized"]).sum(axis=1),1)

def test_confusion_axes():
    y=CLASSES
    p=np.eye(len(CLASSES))[(y+1)%len(CLASSES)]
    d=details(y,p)
    assert d["cm"][0][1]==1
    assert d["metrics"]["accuracy"]==0

def test_alignment():
    class ReverseClassifier:
        classes_=CLASSES[::-1]
        def predict_proba(self,x):
            p=np.zeros((len(x),len(CLASSES)))
            p[:,0]=1
            return p
    assert aligned_proba(ReverseClassifier(),[0]).argmax()==11

def test_split_leakage_rejected():
    x=np.zeros((36,32,32,3),np.uint8)
    y=np.tile(CLASSES,3)
    s=np.repeat([0,1,2],12)
    g=np.array([f"g{i}" for i in range(len(y))])
    names=np.array([f"image{i}" for i in range(len(y))])
    validate(x,y,s,g,names)
    g[12]=g[0]
    with pytest.raises(ValueError,match="leakage"):
        validate(x,y,s,g,names)

def test_cyclic_learning_rate():
    assert triangle(0)==triangle(8)
    assert triangle(0)<triangle(2)<triangle(4)
    assert triangle(4)>triangle(6)>triangle(8)

def test_real_dataset_if_available():
    if not FILE.exists(): pytest.skip("Official data not bundled; run prepare_data.py")
    x,y,s,g,ids=load_full()
    assert tuple(np.bincount(s))==(13740,3390,5610)

def test_report_and_predictions():
    path=REPORTS/"run_summary.json"
    if not path.exists(): pytest.skip("Run training first")
    d=json.loads(path.read_text())
    best=max(d["models"],key=lambda k:d["models"][k]["validation"]["macro_f1"])
    assert best==d["best_model"]
    for k,model in d["models"].items():
        f=pd.read_csv(REPORTS/f"{k}_test_predictions.csv",float_precision="round_trip")
        p=f[[f"prob_gtsrb_{i}" for i in d["class_ids"]]].to_numpy()
        assert np.allclose(p.sum(axis=1),1) and np.isfinite(p).all()
        assert len(f)==d["split_counts"]["Official test"]
        assert np.array_equal(p.argmax(1),f.predicted_index)
        measured=metrics(f.actual_index.to_numpy(),p)
        for key in ("accuracy","macro_f1","roc_auc_macro_ovr"):
            assert np.isclose(measured[key],model["test"][key],atol=1e-10)

import numpy as np
import pandas as pd
import pytest
import json
from src.load_data import *
from src.predict import restore,make_sample,predict
from src.evaluation import *
from src.cyclic_model import triangle,CyclicSGDRegressor

def test_perfect_regression():
    y=np.array([1.,2.,3.]); d=regression_metrics(y,y)
    assert d["mae"]==0 and d["rmse"]==0 and d["r2"]==1 and d["mape_percent"]==0

def test_price_band_boundaries():
    q=np.array([10,20])
    np.testing.assert_array_equal(price_bands([1,10,10.1,20,20.1],q),[0,0,1,1,2])

def test_perfect_classification():
    y=np.tile(np.arange(3),3)
    d=classification_details(y,np.eye(3)[y])
    assert d["metrics"]["accuracy"]==d["metrics"]["roc_auc_macro_ovr"]==1
    np.testing.assert_array_equal(d["cm"],np.eye(3)*3)

def test_cyclic_rate():
    assert triangle(0)==triangle(16)
    assert triangle(0)<triangle(4)<triangle(8)>triangle(12)>triangle(16)

def test_prediction_validation():
    row=load_data().iloc[0][FEATURES].to_dict()
    assert list(make_sample(row))==FEATURES
    row["parking"]=-1
    with pytest.raises(ValueError): make_sample(row)

def test_regressor_outputs_and_metrics():
    r=json.loads((REPORTS/"run_summary.json").read_text())
    X,y=select_data(load_data()); s=split_data(X,y)
    test=X.iloc[s["test"]]
    assert min(r["regression_models"],key=lambda k:r["regression_models"][k]["validation"]["mae"])==r["best_regressor"]
    for k,d in r["regression_models"].items():
        m=restore(MODELS/f"reg_{k}.joblib")
        p=m.predict(test)
        saved=pd.read_csv(REPORTS/f"reg_{k}_test_predictions.csv",float_precision="round_trip")
        np.testing.assert_array_equal(saved.row_id,s["test"])
        np.testing.assert_allclose(saved.predicted_price,p,rtol=1e-8)
        score=regression_metrics(y.iloc[s["test"]].to_numpy(),p)
        for metric in ("mae","rmse","r2"):
            assert np.isclose(score[metric],d["test"][metric],rtol=1e-8)
    best=restore()
    assert np.isclose(predict(best,test.iloc[0].to_dict()),best.predict(test.iloc[:1])[0])

def test_classifier_outputs_and_metrics():
    r=json.loads((REPORTS/"run_summary.json").read_text())
    X,y=select_data(load_data()); s=split_data(X,y)
    np.testing.assert_allclose(r["band_edges"],tier_edges(y.iloc[s["train"]]))
    target=price_bands(y.iloc[s["test"]],r["band_edges"])
    assert max(r["band_models"],key=lambda k:r["band_models"][k]["validation"]["macro_f1"])==r["best_band_classifier"]
    for k,d in r["band_models"].items():
        m=restore(MODELS/f"band_{k}.joblib")
        p=aligned_proba(m,X.iloc[s["test"]])
        saved=pd.read_csv(REPORTS/f"band_{k}_test_predictions.csv",float_precision="round_trip")
        np.testing.assert_allclose(saved[["prob_lower","prob_middle","prob_upper"]],p,rtol=1e-8)
        measured=classification_metrics(target,p)
        for metric in ("accuracy","macro_f1","roc_auc_macro_ovr"):
            assert np.isclose(measured[metric],d["test"][metric],atol=1e-9)

def test_cyclic_checkpoint_is_validation_selected():
    hist=pd.read_csv(REPORTS/"cyclic_sgd_history.csv")
    r=json.loads((REPORTS/"run_summary.json").read_text())
    assert hist.loc[hist.validation_mae.idxmin(),"epoch"]==r["cyclic_selected_epoch"]
    assert hist.learning_rate.nunique()>1

def test_original_data_matches_run():
    r=json.loads((REPORTS/"run_summary.json").read_text())
    assert fingerprint()==r["dataset_sha256"]

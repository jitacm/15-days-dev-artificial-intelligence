"""Fit candidates on training data, select on validation, then score held-out test."""
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor,DummyClassifier
from sklearn.linear_model import LinearRegression,Ridge,ElasticNet,LogisticRegression
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor,RandomForestClassifier,GradientBoostingClassifier
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from .load_data import (DATA,MODELS,REPORTS,PROCESSED,FEATURES,NUMERIC,CATEGORICAL,TARGET,
                        SEED,load_data,select_data,split_data,make_manifest,fingerprint)
from .preprocessing import make_preprocessor
from .cyclic_model import CyclicSGDRegressor
from .evaluation import (BANDS,regression_metrics,tier_edges,price_bands,aligned_proba,
                         classification_metrics,classification_details)

def save_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")

def scaled_target(reg):
    return TransformedTargetRegressor(regressor=reg,transformer=StandardScaler())

def pipe(reg,scale=True,numeric=None,categorical=None):
    return Pipeline([("preprocess",make_preprocessor(numeric,categorical,scale)),("model",reg)])

def candidates():
    return {
        "dummy_median":pipe(DummyRegressor(strategy="median"),False),
        "linear_5_features":pipe(LinearRegression(),numeric=NUMERIC,categorical=[]),
        "linear_all_features":pipe(LinearRegression()),
        "ridge":pipe(Ridge(alpha=3.0)),
        "elastic_net":pipe(scaled_target(ElasticNet(alpha=.015,l1_ratio=.35,max_iter=5000,random_state=SEED))),
        "random_forest":pipe(RandomForestRegressor(n_estimators=160,min_samples_leaf=3,max_features=.8,random_state=SEED,n_jobs=2),False),
        "gradient_boosting":pipe(GradientBoostingRegressor(n_estimators=150,max_depth=2,learning_rate=.04,loss="huber",random_state=SEED),False),
        "svr_rbf":pipe(scaled_target(SVR(C=4.0,epsilon=.12,gamma="scale"))),
        "mlp":pipe(scaled_target(MLPRegressor(hidden_layer_sizes=(48,24),alpha=.005,learning_rate_init=.001,max_iter=800,tol=.0001,random_state=SEED))),
    }

def band_candidates():
    return {
        "dummy_prior":pipe(DummyClassifier(strategy="prior"),False),
        "logistic_regression":pipe(LogisticRegression(C=1.0,max_iter=1000,random_state=SEED)),
        "random_forest":pipe(RandomForestClassifier(n_estimators=160,min_samples_leaf=4,class_weight="balanced",random_state=SEED,n_jobs=2),False),
        "gradient_boosting":pipe(GradientBoostingClassifier(n_estimators=100,max_depth=2,learning_rate=.05,random_state=SEED),False),
    }

def train(epochs=96, output=REPORTS, model_dir=MODELS, processed=PROCESSED, data_path=DATA, progress=None):
    output,model_dir,processed=map(Path,(output,model_dir,processed))
    for folder in (output,model_dir,processed): folder.mkdir(parents=True,exist_ok=True)
    frame=load_data(data_path)
    X,y=select_data(frame)
    splits=split_data(X,y)
    manifest=make_manifest(X,y,splits)
    manifest.to_csv(processed/"split_manifest.csv",index=False)
    manifest.to_csv(output/"split_manifest.csv",index=False)
    xx={k:X.iloc[idx] for k,idx in splits.items()}
    yy={k:y.iloc[idx].to_numpy(float) for k,idx in splits.items()}
    for k,idx in splits.items():
        partition=frame.iloc[idx].copy()
        partition.insert(0,"row_id",idx)
        partition.to_csv(processed/f"{k}.csv",index=False)
    # Training-target quantiles, derived without viewing the validation/test targets.
    edges=tier_edges(yy["train"])
    band_y={k:price_bands(v,edges) for k,v in yy.items()}
    if any(set(v)!={0,1,2} for v in band_y.values()): raise ValueError("Every split must contain all bands for AUC")
    models=candidates()
    reg_summary,cls_summary={},{}
    with threadpool_limits(limits=2):
        for k,model in models.items():
            t=time.perf_counter()
            model.fit(xx["train"],yy["train"])
            reg_summary[k]={sp:regression_metrics(yy[sp],model.predict(xx[sp])) for sp in ("train","validation")}
            reg_summary[k]["fit_seconds"]=round(time.perf_counter()-t,4)
            reg_summary[k]["estimator"]=str(model.named_steps["model"])
            print(k,"validation MAE",round(reg_summary[k]["validation"]["mae"],2),flush=True)
        # Pass transformed validation data explicitly; neither its features nor target fit the preprocessing.
        t=time.perf_counter()
        pre=make_preprocessor().fit(xx["train"])
        cyc=CyclicSGDRegressor(epochs=epochs,seed=SEED).fit(pre.transform(xx["train"]),yy["train"],
                       X_val=pre.transform(xx["validation"]),y_val=yy["validation"])
        models["cyclic_sgd"]=Pipeline([("preprocess",pre),("model",cyc)])
        reg_summary["cyclic_sgd"]={sp:regression_metrics(yy[sp],models["cyclic_sgd"].predict(xx[sp])) for sp in ("train","validation")}
        reg_summary["cyclic_sgd"].update(fit_seconds=round(time.perf_counter()-t,4),selected_epoch=cyc.selected_epoch_,estimator=str(cyc))
        pd.DataFrame(cyc.history_).to_csv(output/"cyclic_sgd_history.csv",index=False)
        print("cyclic_sgd validation MAE",round(reg_summary["cyclic_sgd"]["validation"]["mae"],2),flush=True)
        classifiers=band_candidates()
        for k,model in classifiers.items():
            t=time.perf_counter()
            model.fit(xx["train"],band_y["train"])
            cls_summary[k]={sp:classification_metrics(band_y[sp],aligned_proba(model,xx[sp])) for sp in ("train","validation")}
            cls_summary[k]["fit_seconds"]=round(time.perf_counter()-t,4)
            cls_summary[k]["estimator"]=str(model.named_steps["model"])
            print(k,"band validation F1",round(cls_summary[k]["validation"]["macro_f1"],4),flush=True)
        # Both choices frozen before accessing test model predictions.
        best=min(models,key=lambda k:reg_summary[k]["validation"]["mae"])
        best_band=max(classifiers,key=lambda k:cls_summary[k]["validation"]["macro_f1"])
        if progress: progress(.65)
        importance=permutation_importance(models[best],xx["validation"],yy["validation"],scoring="neg_mean_absolute_error",
                                         n_repeats=20,random_state=SEED,n_jobs=2)
        pd.DataFrame({"feature":FEATURES,"mae_increase_mean":importance.importances_mean,"mae_increase_std":importance.importances_std}).sort_values("mae_increase_mean",ascending=False).to_csv(output/"validation_permutation_importance.csv",index=False)
        for k,model in models.items():
            p=model.predict(xx["test"])
            reg_summary[k]["test"]=regression_metrics(yy["test"],p)
            res=pd.DataFrame({"row_id":splits["test"],"actual_price":yy["test"],"predicted_price":p,
                              "residual_actual_minus_predicted":yy["test"]-p,"absolute_error":np.abs(yy["test"]-p),
                              "absolute_percentage_error":100*np.abs((yy["test"]-p)/yy["test"])})
            res.to_csv(output/f"reg_{k}_test_predictions.csv",index=False)
            joblib.dump(model,model_dir/f"reg_{k}.joblib",compress=3)
        joblib.dump(models[best],model_dir/"best_regressor.joblib",compress=3)
        for k,model in classifiers.items():
            p=aligned_proba(model,xx["test"])
            d=classification_details(band_y["test"],p)
            cls_summary[k]["test"]=d["metrics"]
            save_json(output/f"band_{k}_evaluation.json",d)
            pd.DataFrame(d["per_class"]).to_csv(output/f"band_{k}_class_report.csv",index=False)
            pd.DataFrame(d["cm"],index=BANDS,columns=BANDS).rename_axis("actual").to_csv(output/f"band_{k}_confusion_matrix.csv")
            pd.DataFrame({"row_id":splits["test"],"actual_price":yy["test"],
                          "actual_band":[BANDS[i] for i in band_y["test"]],"predicted_band":[BANDS[i] for i in p.argmax(1)],
                          "prob_lower":p[:,0],"prob_middle":p[:,1],"prob_upper":p[:,2]}).to_csv(output/f"band_{k}_test_predictions.csv",index=False)
            joblib.dump(model,model_dir/f"band_{k}.joblib",compress=3)
        joblib.dump(classifiers[best_band],model_dir/"best_band_classifier.joblib",compress=3)
    metadata={"dataset":"User-supplied Housing Prices Dataset CSV","dataset_sha256":fingerprint(data_path),"rows":len(frame),
              "features":FEATURES,"target":TARGET,"seed":SEED,"split_counts":{k:len(v) for k,v in splits.items()},
              "split_group_counts":{k:int(manifest.iloc[v].feature_group.nunique()) for k,v in splits.items()},
              "split_method":"GroupShuffleSplit: hold out 20% of unique predictor groups, then 25% of remaining groups for validation",
              "duplicates_full_rows":int(frame.duplicated().sum()),"duplicates_features":int(X.duplicated().sum()),"missing_cells":int(frame.isna().sum().sum()),
              "regression_selection":"minimum validation MAE","classification_selection":"maximum validation macro F1",
              "best_regressor":best,"best_band_classifier":best_band,"band_edges":edges.tolist(),"band_names":BANDS,
              "band_definition":"Lower <= train q1; q1 < Middle <= train q2; Upper > train q2; source units, not external market labels",
              "band_counts":{k:dict(zip(BANDS,map(int,np.bincount(v,minlength=3)))) for k,v in band_y.items()},
              "cyclic_epochs":epochs,"cyclic_selected_epoch":cyc.selected_epoch_,
              "versions":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"scikit_learn":sklearn.__version__},
              "regression_models":reg_summary,"band_models":cls_summary}
    save_json(output/"run_summary.json",metadata)
    for name,summary in (("regression",reg_summary),("classification",cls_summary)):
        pd.DataFrame([{"model":k,"split":sp,**d[sp],"fit_seconds":d["fit_seconds"]} for k,d in summary.items() for sp in ("train","validation","test")]).to_csv(output/f"{name}_comparison.csv",index=False)
    best_predictions=pd.read_csv(output/f"reg_{best}_test_predictions.csv",float_precision="round_trip")
    # Real test-row feature values are joined by row ID for transparent error analysis.
    joined=X.iloc[best_predictions.row_id.to_numpy()].reset_index(drop=True)
    pd.concat([best_predictions,joined],axis=1).sort_values("absolute_error",ascending=False).to_csv(output/"best_regression_error_analysis.csv",index=False)
    from .reporting import create_report
    create_report(frame,splits,metadata,output)
    print("Best regression:",best,reg_summary[best]["test"],flush=True)
    print("Best price-band classifier:",best_band,cls_summary[best_band]["test"],flush=True)
    if progress: progress(1.)
    return metadata

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs",type=int,default=96)
    args=p.parse_args()
    train(epochs=args.epochs)

if __name__=="__main__": main()

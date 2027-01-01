"""Reproducible training: train only, choose on validation, then evaluate test."""
import argparse
import json
import time
import platform
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, log_loss
from threadpoolctl import threadpool_limits
from src.data_loader import DATA, FILE, MODELS, REPORTS, CLASSES, IDS, NAMES, SEED, SPLITS, load_full, fingerprint
from src.features import SignFeatures
from src.evaluation import aligned_proba, metrics, details

def save_json(path,obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False),encoding="utf-8")

def epoch_stats(epoch, model, xt, yt, xv, yv, lr=None):
    row = {"epoch":epoch, "learning_rate":lr}
    for name, xx, yy in (("train",xt,yt),("validation",xv,yv)):
        p = aligned_proba(model,xx)
        row[f"{name}_accuracy"] = float(accuracy_score(yy,p.argmax(1)))
        row[f"{name}_macro_f1"] = float(f1_score(yy,p.argmax(1),average="macro",zero_division=0))
        row[f"{name}_loss"] = float(log_loss(yy,p,labels=CLASSES))
    return row

def triangle(epoch, half_cycle=4, low=.0005, high=.005):
    """Triangular cyclical rate across epochs (one cycle = 2*half_cycle)."""
    phase = (epoch % (2*half_cycle))/half_cycle
    return low + (high-low)*(1-abs(phase-1))

def train(epochs=24, trees=100, output=REPORTS, model_dir=MODELS, progress=None):
    if epochs < 1 or trees < 1:
        raise ValueError("epochs and trees must be positive")
    output, model_dir = Path(output),Path(model_dir)
    output.mkdir(parents=True,exist_ok=True)
    model_dir.mkdir(parents=True,exist_ok=True)
    x,y,s,g,ids = load_full()
    tr,va,te = (s==i for i in range(3))
    print("Extracting image features...",flush=True)
    transformer = SignFeatures().fit(x[tr])
    # Do not extract or examine held-out test features until model selection is frozen.
    a,b = transformer.transform(x[tr]), transformer.transform(x[va])
    yt,yv = y[tr],y[va]
    scaler = StandardScaler().fit(a)
    at,bt = scaler.transform(a),scaler.transform(b)
    models = {
        "dummy":(DummyClassifier(strategy="prior"),False),
        "logistic_regression":(LogisticRegression(C=2,max_iter=300,random_state=SEED),True),
        "extra_trees":(ExtraTreesClassifier(n_estimators=trees,max_depth=24,min_samples_leaf=2,max_features="sqrt",class_weight="balanced",random_state=SEED,n_jobs=4),False),
        "cyclic_sgd":(SGDClassifier(loss="log_loss",learning_rate="constant",eta0=.0005,alpha=.0001,random_state=SEED),True),
        "mlp":(MLPClassifier(hidden_layer_sizes=(128,64),activation="relu",solver="adam",alpha=.0005,batch_size=128,learning_rate_init=.001,random_state=SEED),True),
    }
    fitted, histories, summaries = {}, {}, {}
    rng = np.random.default_rng(SEED)
    with threadpool_limits(limits=4):
        for k,(est,scaled) in models.items():
            start=time.perf_counter()
            print(f"Training {k}...",flush=True)
            xt,xv = (at,bt) if scaled else (a,b)
            history=[]
            if k in ("cyclic_sgd","mlp"):
                best=-1
                best_est=None
                import copy
                for e in range(epochs):
                    rate=triangle(e) if k=="cyclic_sgd" else None
                    if rate is not None:
                        est.set_params(eta0=rate)
                    order=rng.permutation(len(yt))
                    est.partial_fit(xt[order],yt[order],classes=CLASSES)
                    row=epoch_stats(e+1,est,xt,yt,xv,yv,rate)
                    history.append(row)
                    if row["validation_macro_f1"]>best:
                        best=row["validation_macro_f1"]
                        best_est=copy.deepcopy(est)
                    if (e+1)%4==0 or e+1==epochs:
                        print(f"  epoch {e+1}/{epochs}: validation F1 {row['validation_macro_f1']:.4f}",flush=True)
                est=best_est
            else:
                est.fit(xt,yt)
            pipe=Pipeline([("features",transformer),("scaler",scaler if scaled else "passthrough"),("classifier",est)])
            fitted[k]=pipe
            histories[k]=history
            train_score=metrics(yt,aligned_proba(est,xt))
            validation_score=metrics(yv,aligned_proba(est,xv))
            summaries[k]={"train":train_score,"validation":validation_score,"fit_seconds":round(time.perf_counter()-start,2),
                          "parameters":est.get_params(deep=False),
                          "selected_epoch":max(history,key=lambda r:r["validation_macro_f1"])["epoch"] if history else None}
            print(f"  validation macro F1 {validation_score['macro_f1']:.4f}",flush=True)
            if progress:
                progress(len(fitted)/(len(models)+1))
        # Selection and iterative checkpoint decisions use validation only.
        best=max(fitted,key=lambda k:summaries[k]["validation"]["macro_f1"])
        print(f"Selected {best} on validation; evaluating official test.",flush=True)
        c=transformer.transform(x[te])
        for k,pipe in fitted.items():
            est=pipe.named_steps["classifier"]
            Xtest=scaler.transform(c) if models[k][1] else c
            p=aligned_proba(est,Xtest)
            d=details(y[te],p)
            summaries[k]["test"]=d["metrics"]
            save_json(output/f"{k}_evaluation.json",d)
            pd.DataFrame(d["per_class"]).to_csv(output/f"{k}_classification_report.csv",index=False)
            pd.DataFrame(d["cm"],index=NAMES,columns=NAMES).rename_axis("actual").to_csv(output/f"{k}_confusion_matrix.csv")
            pred=pd.DataFrame({"image_id":ids[te],"actual_index":y[te],"predicted_index":p.argmax(1),
                               "actual_class":[NAMES[i] for i in y[te]],"predicted_class":[NAMES[i] for i in p.argmax(1)],
                               "correct":y[te]==p.argmax(1),"confidence":p.max(1)})
            for j,orig in enumerate(IDS):
                pred[f"prob_gtsrb_{orig}"]=p[:,j]
            pred.to_csv(output/f"{k}_test_predictions.csv",index=False)
            joblib.dump(pipe,model_dir/f"{k}.joblib",compress=3)
            print(f"  {k}: test accuracy {d['metrics']['accuracy']:.4f}, AUC {d['metrics']['roc_auc_macro_ovr']:.4f}",flush=True)
        joblib.dump(fitted[best],model_dir/"best_model.joblib",compress=3)
    metadata={"dataset":"GTSRB official archives, 12 selected classes","dataset_sha256":fingerprint(),
              "seed":SEED,"class_ids":IDS,"class_names":NAMES,"split_counts":dict(zip(SPLITS,map(int,np.bincount(s)))),
              "split_group_counts":{name:int(len(set(g[s==i]))) for i,name in enumerate(SPLITS)},
              "test_group_note":"Official test group metadata unavailable; group counts are unique test images, not tracks.",
              "selection_metric":"validation macro F1; test not used for model or checkpoint selection",
              "best_model":best,"epochs":epochs,"trees":trees,"feature_count":int(a.shape[1]),
              "versions":{"python":platform.python_version(),"numpy":np.__version__,"scikit_learn":sklearn.__version__,"pandas":pd.__version__},
              "models":summaries}
    save_json(output/"run_summary.json",metadata)
    save_json(output/"history.json",histories)
    pd.DataFrame([{"model":k,"split":sp,**d[sp],"fit_seconds":d["fit_seconds"]} for k,d in summaries.items() for sp in ("train","validation","test")]).to_csv(output/"model_comparison.csv",index=False)
    pd.DataFrame({"image_id":ids,"group":g,"class_index":y,"gtsrb_id":[IDS[i] for i in y],"class_name":[NAMES[i] for i in y],"split":[SPLITS[i] for i in s]}).to_csv(output/"split_manifest.csv",index=False)
    from src.reporting import create_report
    create_report(x,y,s,ids,metadata,histories,output)
    if progress: progress(1.0)
    return metadata

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs",type=int,default=24)
    p.add_argument("--trees",type=int,default=100)
    args=p.parse_args()
    train(args.epochs,args.trees)

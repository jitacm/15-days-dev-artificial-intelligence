"""Train, persist and serve the calibrated original crop-label classifier."""
from datetime import datetime, timezone
from pathlib import Path
import math
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, log_loss,
    confusion_matrix, classification_report, top_k_accuracy_score)
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from .utils import finite
from .data_sources import original_frame, FEATURES, DATA_SHA256, PUBLIC_SHA256
SEED = 42

def feature_frame(x, engineered=False):
    x = x.loc[:,FEATURES].astype(float).copy()
    if engineered:
        # +1 avoids division by zero, in the original unspecified nutrient scale.
        x['N_P_ratio'] = x.N/(x.P+1)
        x['K_P_ratio'] = x.K/(x.P+1)
        x['N_K_ratio'] = x.N/(x.K+1)
        x['NPK_total'] = x.N+x.P+x.K
    return x

def candidate_models():
    models = {
      'dummy':DummyClassifier(strategy='most_frequent'),
      'decision_tree':DecisionTreeClassifier(random_state=SEED),
      'random_forest':RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
      'extra_trees':ExtraTreesClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
      'knn':make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=5)),
      'svm':make_pipeline(StandardScaler(),SVC(C=10,probability=True,random_state=SEED))
    }
    return models


PARAM_GRIDS={
 'decision_tree':{'max_depth':[None,8,14],'min_samples_leaf':[1,2,4]},
 'random_forest':{'n_estimators':[100,200],'max_depth':[None,12],'min_samples_leaf':[1,2]},
 'extra_trees':{'n_estimators':[100,200],'max_depth':[None,12],'min_samples_leaf':[1,2]},
 'knn':{'kneighborsclassifier__n_neighbors':[3,5,9,15], 'kneighborsclassifier__weights':['uniform','distance']},
 'svm':{'svc__C':[1,10,30], 'svc__gamma':['scale',.1]}
}


def evaluate_model(model, x, target, detailed=False):
    probs=model.predict_proba(x); pred=model.classes_[np.argmax(probs,axis=1)]
    onehot=(np.asarray(target)[:,None]==model.classes_[None,:]).astype(float)
    result={'accuracy':accuracy_score(target,pred),'balanced_accuracy':balanced_accuracy_score(target,pred),
            'macro_f1':f1_score(target,pred,average='macro',zero_division=0),
            'top_3_accuracy':top_k_accuracy_score(target,probs,k=3,labels=model.classes_),
            'log_loss':log_loss(target,probs,labels=model.classes_),
            'multiclass_brier':np.mean(np.sum((probs-onehot)**2,axis=1))}
    if detailed:
        result.update({'labels':model.classes_.tolist(),
                       'class_report':classification_report(target,pred,labels=model.classes_,output_dict=True,zero_division=0),
                       'confusion_matrix':confusion_matrix(target,pred,labels=model.classes_).tolist(),
                       'errors':[{'actual':str(t),'predicted':str(p),'row_index':int(i)}
                                 for i,t,p in zip(x.index,target,pred) if t!=p]})
    return result


def validate_measurements(values):
    if not isinstance(values,dict) or set(values)!=set(FEATURES):
        raise ValueError(f'measurements must contain exactly {FEATURES}')
    bounds={'N':(0,None),'P':(0,None),'K':(0,None),'temperature':(-90,65),
            'humidity':(0,100),'ph':(0,14),'rainfall':(0,None)}
    return pd.DataFrame([{c:finite(values[c],c,*bounds[c]) for c in FEATURES}],columns=FEATURES)

def model_prob(b,x):
    return b['model'].predict_proba(feature_frame(x,b['engineered']))

def input_novelty(b,x):
    outside=[{'feature':f,'value':float(x.iloc[0][f]),'train_min':lo,'train_max':hi}
             for f,(lo,hi) in b['ranges'].items() if not lo<=x.iloc[0][f]<=hi]
    dist=float(b['nearest'].kneighbors(b['ood_scaler'].transform(x),n_neighbors=1)[0][0,0])
    return {'flagged':bool(outside or dist>b['ood_limit']),'outside_training_range':outside,
            'nearest_training_distance':dist,'threshold':b['ood_limit']}

def shap_explanation(b, x, crop):
    idx=list(b['model'].classes_).index(crop)
    ref=b['background'].to_numpy(dtype=float); sample=x.to_numpy(dtype=float)[0]
    p=len(FEATURES); full=(1<<p)-1
    blocks=[]
    for mask in range(1<<p):
        a=ref.copy()
        for j in range(p):
            if mask & (1<<j): a[:,j]=sample[j]
        blocks.append(a)
    pred=model_prob(b,pd.DataFrame(np.concatenate(blocks),columns=FEATURES))[:,idx]
    v=pred.reshape(1<<p,len(ref)).mean(axis=1)
    scores=[]
    for j,f in enumerate(FEATURES):
        phi=0.
        for mask in range(1<<p):
            if mask & (1<<j): continue
            s=mask.bit_count()
            w=math.factorial(s)*math.factorial(p-s-1)/math.factorial(p)
            phi+=w*(v[mask|(1<<j)]-v[mask])
        scores.append({'feature':f,'input':float(sample[j]),'shap_probability_delta':float(phi)})
    residual=float(v[full]-v[0]-sum(i['shap_probability_delta'] for i in scores))
    assert abs(residual)<1e-8
    return {'method':'exact interventional Shapley, original features','crop':crop,
            'background_size':len(ref),'background_probability':float(v[0]),'prediction_probability':float(v[full]),
            'attributions':sorted(scores,key=lambda r:abs(r['shap_probability_delta']),reverse=True),
            'additivity_residual':residual}

def recommend(values,b,top_k=3,explain=True):
    try:
        x=validate_measurements(values)
        if isinstance(top_k,bool) or not isinstance(top_k,int) or not 1<=top_k<=len(b['model'].classes_):
            raise ValueError('top_k must be an integer between 1 and class count')
    except ValueError as exc:
        return {'status':'invalid_input','message':str(exc)}
    probs=model_prob(b,x)[0]
    order=np.argsort(-probs,kind='stable')[:top_k]
    novelty=input_novelty(b,x)
    top=[{'rank':rank+1,'crop':str(b['model'].classes_[i]),'label_probability':float(probs[i])}
         for rank,i in enumerate(order)]
    uncertain=bool(top[0]['label_probability']<b['confidence_threshold'])
    abstain=novelty['flagged'] or uncertain
    result={'status':'review_required' if abstain else 'ok',
            'model':b['model_name'],'model_version':b['version'],
            'measurements':x.iloc[0].to_dict(),'ranked_dataset_labels':top,
            'recommended_dataset_label':None if abstain else top[0]['crop'],
            'uncertainty':{'low_probability':uncertain,'threshold':b['confidence_threshold'],
                           'out_of_distribution':novelty},
            'interpretation':'Probabilities describe supplied dataset labels, not field suitability.'}
    if explain:
        result['explanation']=shap_explanation(b,x,top[0]['crop'])
    return result


def train_crop(mode="quick", run_xgboost=False, confidence_threshold=0.60):
    """Quick: previous selected RF configuration; full: repeat training-only CV and tuning."""
    if mode not in ("quick", "full"):
        raise ValueError("mode must be quick or full")
    confidence_threshold = finite(confidence_threshold, "confidence_threshold", 0, 1)
    frame = original_frame()
    X, y = frame[FEATURES], frame["label"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = candidate_models()
    bench, tuning = [], []
    optional_xgb = {"status": "disabled"}
    if mode == "full":
        scoring = {"accuracy":"accuracy", "macro_f1":"f1_macro"}
        for name, model in candidates.items():
            for engineered in ([False] if name == "dummy" else [False, True]):
                scores = cross_validate(model, feature_frame(Xtr, engineered), ytr, cv=cv, scoring=scoring, error_score="raise")
                bench.append({"model":name,"engineered":engineered,**{
                    f"{k}_{s}":float(getattr(scores["test_"+k],s)()) for k in scoring for s in ("mean","std")}})
        bench.sort(key=lambda r:r["macro_f1_mean"],reverse=True)
        families = list(dict.fromkeys(r["model"] for r in bench if r["model"] != "dummy"))[:2]
        searches = []
        for name in families:
            for engineered in (False, True):
                search = GridSearchCV(clone(candidates[name]),PARAM_GRIDS[name],scoring="f1_macro",cv=cv,
                                      refit=True,n_jobs=1,error_score="raise")
                search.fit(feature_frame(Xtr, engineered),ytr)
                searches.append((name,engineered,search))
                tuning.append({"model":name,"engineered":engineered,"macro_f1":float(search.best_score_),"params":search.best_params_})
        name, engineered, search = max(searches,key=lambda v:v[2].best_score_)
        base_model, params = search.best_estimator_, search.best_params_
    else:
        name, engineered = "random_forest", True
        params = {"max_depth":12,"min_samples_leaf":1,"n_estimators":100}
        base_model = RandomForestClassifier(**params,random_state=SEED,n_jobs=1).fit(feature_frame(Xtr,engineered),ytr)
    if run_xgboost:
        try:
            import xgboost
            from sklearn.preprocessing import LabelEncoder
            enc=LabelEncoder().fit(ytr)
            xgb=xgboost.XGBClassifier(n_estimators=150,max_depth=4,learning_rate=.1,random_state=SEED,n_jobs=1,eval_metric="mlogloss")
            scores=cross_validate(xgb,feature_frame(Xtr),enc.transform(ytr),cv=cv,
                                  scoring={"accuracy":"accuracy","macro_f1":"f1_macro"},error_score="raise")
            optional_xgb={"status":"compared_only","accuracy_mean":float(scores["test_accuracy"].mean()),
                          "macro_f1_mean":float(scores["test_macro_f1"].mean())}
        except ImportError:
            optional_xgb={"status":"not_installed"}
    calibrated=CalibratedClassifierCV(clone(base_model),method="sigmoid",cv=cv)
    calibrated.fit(feature_frame(Xtr,engineered),ytr)
    holdout_x=feature_frame(Xte,engineered)
    baseline=DecisionTreeClassifier(random_state=SEED).fit(Xtr,ytr)
    reference=RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=1).fit(Xtr,ytr)
    metrics={"legacy_tree":evaluate_model(baseline,Xte,yte),
             "reference_raw_forest":evaluate_model(reference,Xte,yte),
             "selected_uncalibrated":evaluate_model(base_model,holdout_x,yte),
             "selected_calibrated":evaluate_model(calibrated,holdout_x,yte,True)}
    scaler=RobustScaler().fit(Xtr); scaled=scaler.transform(Xtr)
    nearest=NearestNeighbors(n_neighbors=2).fit(scaled)
    limit=float(np.quantile(nearest.kneighbors(scaled)[0][:,1],.99))
    report={"mode":mode,"model":name,"params":params,"engineered":engineered,"train_rows":len(Xtr),
            "holdout_rows":len(Xte),"training_cv":bench,"tuning":tuning,"optional_xgboost":optional_xgb,
            "metrics":metrics,"scope":"Reused augmented-data holdout, retrospective label agreement only."}
    bundle={"version":"3.0.0","dataset_sha256":DATA_SHA256,"public_sha256":PUBLIC_SHA256,
            "sklearn_version":sklearn.__version__,"features":FEATURES,"engineered":engineered,
            "model_name":name,"params":params,"model":calibrated,"ood_scaler":scaler,"nearest":nearest,
            "ood_limit":limit,"ranges":{f:(float(Xtr[f].min()),float(Xtr[f].max())) for f in FEATURES},
            "background":Xtr.sample(min(24,len(Xtr)),random_state=SEED).reset_index(drop=True),
            "confidence_threshold":confidence_threshold,"metrics":metrics,
            "training_created_utc":datetime.now(timezone.utc).isoformat()}
    return bundle,report

def save_bundle(bundle,path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    joblib.dump(bundle,tmp,compress=3)
    tmp.replace(path)
    return path

def load_bundle(path):
    """Load only a locally generated trusted joblib file (joblib executes serialized code)."""
    bundle=joblib.load(path)
    if bundle.get("version")!="3.0.0" or bundle.get("features")!=FEATURES or bundle.get("dataset_sha256")!=DATA_SHA256 or bundle.get("public_sha256")!=PUBLIC_SHA256:
        raise ValueError("Artifact version, feature schema or dataset identity mismatch; retrain.")
    if bundle.get("sklearn_version")!=sklearn.__version__:
        raise ValueError("scikit-learn version mismatch; retrain.")
    return bundle

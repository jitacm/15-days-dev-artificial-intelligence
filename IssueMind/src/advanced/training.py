"""Repository-disjoint development, validation and untouched holdout evaluation."""
from pathlib import Path
import platform
import numpy as np
import sklearn
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_recall_fscore_support, confusion_matrix, average_precision_score,
                             accuracy_score, f1_score, classification_report)
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from .data import DEFAULT_DATA, ROOT, load_training, fingerprint
from .retrieval import RetrievalIndex, score_methods, FEATURES, body_text, word_tokens, category_features, category_probabilities

SEED=42
SCHEMA="2.0"
ARTIFACT=ROOT/"models/issuemind.joblib"
METRICS=ROOT/"reports/model_metrics.json"

def split_repositories(f):
    repositories=np.array(sorted(f.repository.unique()))
    if len(repositories)<5: raise ValueError("Use at least 5 repositories for repository-disjoint evaluation")
    repositories=np.random.default_rng(SEED).permutation(repositories)
    dev=max(1,round(len(repositories)*.2)); hold=max(1,round(len(repositories)*.2))
    return {"train":sorted(repositories[dev+hold:].tolist()),"validation":sorted(repositories[:dev].tolist()),"test":sorted(repositories[dev:dev+hold].tolist())}

def make_fold(f,pairs,repos):
    part=f[f.repository.isin(repos)]
    query_ids=[i for i in pairs.issue_a.unique() if i in part.index]
    q=part.loc[query_ids]
    if q.empty or len(part)<2: raise ValueError("Each split must have queries and candidate records")
    matrices=[]; labels=[]; candidates=[]
    # Mirror deployment: every other available issue can be a candidate, including
    # other directed queries. Exclude the current issue before fitting vocabulary.
    for r in q.itertuples():
        pool=part.drop(r.issue_id)
        idx=RetrievalIndex(pool)
        matrices.append(idx.feature_matrix(r.title,r.description))
        labels.append(((pool.duplicate_group==r.duplicate_group)&(pool.repository==r.repository)&bool(r.duplicate_group)).to_numpy(dtype=int))
        candidates.append(pool.index.to_list())
    x=np.stack(matrices); y=np.stack(labels)
    if np.unique(y).size<2: raise ValueError("Each split needs positive and negative candidate pairs")
    directed=pairs[pairs.issue_a.isin(query_ids)]
    rows=q.index.get_indexer(directed.issue_a)
    positions=[{item:i for i,item in enumerate(ids)} for ids in candidates]
    cols=np.asarray([positions[row][b] for row,b in zip(rows,directed.issue_b)])
    return {"x":x,"y":y,"q":q,"part":part,"candidate_ids":candidates,"directed":(rows,cols,directed.is_duplicate.to_numpy())}

def ranking(scores,truth,k=5):
    hits=[]; reciprocal=[]; ap=[]; success=[]; ndcg=[]
    for s,y in zip(scores,truth):
        if not y.sum(): continue
        ranks=np.argsort(-s,kind="stable")
        rel=y[ranks]; top=rel[:k]
        positives=np.flatnonzero(rel)
        hits.append(float(top.sum()/y.sum()))
        reciprocal.append(float(1/(positives[0]+1)))
        ap.append(float(np.mean(np.arange(1,len(positives)+1)/(positives+1))))
        success.append(float(top.any()))
        discount=1/np.log2(np.arange(2,len(top)+2))
        ndcg.append(float(np.dot(top,discount)/discount[:min(int(y.sum()),len(top))].sum()))
    if not hits: raise ValueError("No queries with relevant candidates")
    return {"queries_with_relevant":len(hits),"recall_at_5":float(np.mean(hits)),"mrr":float(np.mean(reciprocal)),
            "map":float(np.mean(ap)),"hit_at_5":float(np.mean(success)),"ndcg_at_5":float(np.mean(ndcg))}

def pair_metrics(scores,truth,threshold):
    y=np.asarray(truth).ravel(); s=np.asarray(scores).ravel(); pred=s>=threshold
    p,r,f,_=precision_recall_fscore_support(y,pred,average="binary",zero_division=0)
    return {"threshold":float(threshold),"precision":float(p),"recall":float(r),"f1":float(f),
            "average_precision":float(average_precision_score(y,s)),"confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist(),
            "pairs":int(len(y)),"positives":int(y.sum())}

def select_threshold(scores,y):
    # Selection on development validation only, including every candidate, not balanced curated pairs.
    values=np.unique(np.r_[np.linspace(.01,1,100),scores.ravel()])
    values=values[(values>0)&(values<=1)]
    # exact sorted scores, cumulative counts: efficient even for many candidates
    s=scores.ravel(); t=y.ravel(); order=np.argsort(-s,kind="stable"); s=s[order]; t=t[order]
    tp=np.cumsum(t); count=np.searchsorted(-s,-values,side="right")
    p=np.divide(tp[np.maximum(count-1,0)],count,out=np.zeros(len(values)),where=count>0)
    r=np.where(count>0,tp[np.maximum(count-1,0)]/max(1,t.sum()),0)
    f=np.divide(2*p*r,p+r,out=np.zeros_like(p),where=(p+r)>0)
    # Higher cutoff wins ties.
    selected=values[np.lexsort((values,p,f))[-1]]
    return float(selected)

def fold_scores(fold,model,category_pair,category_ranker):
    shape=fold["y"].shape
    return {k:v.reshape(shape) for k,v in score_methods(fold["x"].reshape(-1,len(FEATURES)),model,category_pair.reshape(-1,2),category_ranker).items()}

def fold_category_features(fold,predictions):
    return np.stack([category_features(predictions.loc[[qid]].to_numpy(),predictions.loc[ids].to_numpy())[0] for qid,ids in zip(fold["q"].index,fold["candidate_ids"])])

def category_predictions(model,part,classes):
    import pandas as pd
    return pd.DataFrame(category_probabilities(model,[body_text(r) for r in part.itertuples()],classes),index=part.index,columns=classes)

def triage_model(train):
    features=FeatureUnion([
        ("word",TfidfVectorizer(tokenizer=word_tokens,token_pattern=None,lowercase=False,ngram_range=(1,2),sublinear_tf=True)),
        ("char",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True)),
    ])
    model=make_pipeline(features,LogisticRegression(max_iter=1500,class_weight="balanced",random_state=SEED))
    model.fit([body_text(r) for r in train.itertuples()],train.category)
    return model

def train(data_dir=DEFAULT_DATA):
    frame,pairs=load_training(data_dir)
    split=split_repositories(frame)
    folds={k:make_fold(frame,pairs,v) for k,v in split.items()}
    tr,va,te=[folds[x] for x in ("train","validation","test")]
    ranker=LogisticRegression(max_iter=1500,class_weight="balanced",random_state=SEED)
    ranker.fit(tr["x"].reshape(-1,len(FEATURES)),tr["y"].ravel())
    # Cross-fit text-only category probabilities: each training repository is unseen by the
    # category estimator that supplies its pair features. Validation/test use train-only model.
    import pandas as pd
    category=triage_model(tr["part"])
    classes=list(category.classes_)
    cross=[]
    for repo in split["train"]:
        other=tr["part"][tr["part"].repository!=repo]
        if other.category.nunique()<2: raise ValueError("Cross-fitting needs at least two categories per training fold")
        pred=category_predictions(triage_model(other),tr["part"][tr["part"].repository==repo],classes)
        cross.append(pred)
    tr_cat=fold_category_features(tr,pd.concat(cross,axis=0))
    va_cat=fold_category_features(va,category_predictions(category,va["part"],classes))
    te_cat=fold_category_features(te,category_predictions(category,te["part"],classes))
    category_ranker=LogisticRegression(max_iter=1500,class_weight="balanced",random_state=SEED)
    category_ranker.fit(np.column_stack([tr["x"].reshape(-1,len(FEATURES)),tr_cat.reshape(-1,2)]),tr["y"].ravel())
    val_scores=fold_scores(va,ranker,va_cat,category_ranker)
    val_rank={k:ranking(v,va["y"]) for k,v in val_scores.items()}
    # Model selection on validation rank (Recall@5 primary, MRR secondary).
    selected=max(val_rank,key=lambda k:(val_rank[k]["recall_at_5"],val_rank[k]["mrr"],val_rank[k]["map"]))
    thresholds={k:select_threshold(v,va["y"]) for k,v in val_scores.items()}
    test_scores=fold_scores(te,ranker,te_cat,category_ranker)
    reports={}
    for k,v in test_scores.items():
        i,j,y=te["directed"]
        same_repo=np.stack([te["part"].loc[ids].repository.eq(repo).to_numpy() for ids,repo in zip(te["candidate_ids"],te["q"].repository)])
        within_scores=np.where(same_repo,v,-np.inf)
        reports[k]={"ranking":ranking(v,te["y"]),
                    "same_repository_ranking":ranking(within_scores,te["y"]),
                    "all_candidate_pairs":pair_metrics(v,te["y"],thresholds[k]),
                    "original_directed_pairs":pair_metrics(v[i,j],y,thresholds[k])}
    true=te["part"].category
    pred=category.predict([body_text(r) for r in te["part"].itertuples()])
    baseline={}
    # Original baseline evaluated on the full original directed query split for historical comparability only.
    from ..data_loader import load
    from ..evaluation import evaluate
    try:
        old,oldpairs=load(Path(data_dir))
        result,cm,_=evaluate(old,oldpairs)
        baseline={"metrics":{k:float(v) for k,v in result.items()},"confusion_matrix":cm.tolist(),"scope":"Original full-pool evaluation; not comparable to repository holdout."}
    except (ValueError,KeyError,TypeError): baseline={"status":"not_applicable"}
    report={"schema_version":SCHEMA,"seed":SEED,"data_hashes":fingerprint(data_dir),
            "records":len(frame),"directed_pairs":len(pairs),"split_repositories":split,
            "fold_sizes":{k:{"queries":len(v["q"]),"candidates_per_query":v["y"].shape[1],"all_candidate_pairs":int(v["y"].size),"positives":int(v["y"].sum())} for k,v in folds.items()},
            "evaluation_protocol":"Every other issue in split is an eligible candidate; query excluded before fitting corpus vocabulary. Repository sets disjoint; all candidate labels from reviewed groups.",
            "validation_ranking":val_rank,"validation_thresholds":thresholds,"selected_method":selected,
            "test":reports,"original_baseline":baseline,
            "triage":{"accuracy":float(accuracy_score(true,pred)),"macro_f1":float(f1_score(true,pred,average="macro",zero_division=0)),
                      "report":classification_report(true,pred,output_dict=True,zero_division=0)},
            "limitations":["Synthetic repeated templates in provided dataset; repository holdout does not remove all template overlap.",
                           "Group labels assumed complete within each repository. Real exports need independently reviewed duplicate and category annotations.",
                           "Threshold and score are dataset-specific and not calibrated duplicate probabilities.",
                           "No production error rate or automatic closure claim; model not evaluated on unseen real reports."]}
    bundle={"schema_version":SCHEMA,"sklearn_version":sklearn.__version__,"ranker":ranker,"category":category,"category_ranker":category_ranker,
            "method":selected,"threshold":thresholds[selected],"thresholds":thresholds,"fingerprint":fingerprint(data_dir),
            "data_scope":"original synthetic benchmark" if Path(data_dir).resolve()==DEFAULT_DATA.resolve() else "user-supplied annotated data; verify provenance"}
    return bundle,report

def save_bundle(bundle,path=ARTIFACT):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,p)
    return p

def load_bundle(path=ARTIFACT):
    # Only trusted local artifacts: joblib loads Python objects.
    b=joblib.load(path)
    if not isinstance(b,dict) or b.get("schema_version")!=SCHEMA or b.get("sklearn_version")!=sklearn.__version__ or not {"ranker","category","category_ranker","method","threshold","thresholds","fingerprint","data_scope"}<=set(b):
        raise ValueError("Incompatible model artifact. Retrain using the active Python environment.")
    return b

"""Probability-based multiclass evaluation. Matrix axes: actual × predicted."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, log_loss, roc_auc_score,
    roc_curve, auc, precision_recall_curve, average_precision_score, matthews_corrcoef)
from .data_loader import CLASSES, NAMES

def aligned_proba(model, x):
    raw = np.asarray(model.predict_proba(x), dtype=float)
    classes = np.asarray(model.classes_, dtype=int)
    if set(classes) != set(CLASSES):
        raise ValueError("Model class mapping differs from dataset")
    p = raw[:, np.argsort(classes)]
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid prediction probabilities")
    return p / p.sum(axis=1, keepdims=True)

def metrics(truth, p):
    truth = np.asarray(truth)
    p = np.asarray(p)
    if p.shape != (len(truth), len(CLASSES)):
        raise ValueError("Probability shape mismatch")
    pred = p.argmax(axis=1)
    onehot = (truth[:,None] == CLASSES).astype(int)
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(truth,pred)),
        "macro_precision": float(precision_score(truth,pred,average="macro",zero_division=0)),
        "macro_recall": float(recall_score(truth,pred,average="macro",zero_division=0)),
        "macro_f1": float(f1_score(truth,pred,average="macro",zero_division=0)),
        "weighted_f1": float(f1_score(truth,pred,average="weighted",zero_division=0)),
        "roc_auc_macro_ovr": float(roc_auc_score(truth,p,multi_class="ovr",average="macro",labels=CLASSES)),
        "roc_auc_weighted_ovr": float(roc_auc_score(truth,p,multi_class="ovr",average="weighted",labels=CLASSES)),
        "roc_auc_micro_ovr": float(roc_auc_score(onehot.ravel(),p.ravel())),
        "average_precision_macro": float(average_precision_score(onehot,p,average="macro")),
        "log_loss": float(log_loss(truth,p,labels=CLASSES)),
        "mcc": float(matthews_corrcoef(truth,pred)),
        "n": int(len(truth)),
    }

def details(truth, p):
    pred = p.argmax(axis=1)
    cm = confusion_matrix(truth, pred, labels=CLASSES)
    norm = np.divide(cm,cm.sum(axis=1,keepdims=True),out=np.zeros_like(cm,dtype=float),where=cm.sum(axis=1,keepdims=True)!=0)
    rows = classification_report(truth,pred,labels=CLASSES,target_names=NAMES,output_dict=True,zero_division=0)
    records = []
    curves = {}
    for i,name in enumerate(NAMES):
        actual = (truth==i).astype(int)
        fpr,tpr,_ = roc_curve(actual,p[:,i])
        precision,recall,_ = precision_recall_curve(actual,p[:,i])
        roc = float(auc(fpr,tpr))
        ap = float(average_precision_score(actual,p[:,i]))
        records.append({"class":name, **rows[name], "roc_auc_ovr":roc,"average_precision":ap})
        curves[name] = {"fpr":fpr.tolist(),"tpr":tpr.tolist(),"precision":precision.tolist(),"recall":recall.tolist(),"roc_auc":roc,"average_precision":ap}
    return {"metrics":metrics(truth,p),"cm":cm.tolist(),"cm_normalized":norm.tolist(),"classification_report":rows,"per_class":records,"curves":curves}

def evaluate(model,x,y,s):
    truth = y[s==2]
    return details(truth,aligned_proba(model,x[s==2]))

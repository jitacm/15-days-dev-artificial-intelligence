"""Continuous regression metrics and separate price-band classifier metrics."""
import numpy as np
from sklearn.metrics import (mean_absolute_error,mean_squared_error,median_absolute_error,r2_score,
    mean_absolute_percentage_error, explained_variance_score,accuracy_score,balanced_accuracy_score,
    f1_score,precision_score,recall_score,confusion_matrix, log_loss,classification_report,
    roc_auc_score,roc_curve,auc,precision_recall_curve,average_precision_score)

BANDS=["Lower","Middle","Upper"]

def regression_metrics(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if y.shape!=p.shape or y.ndim!=1 or not np.isfinite(p).all(): raise ValueError("Invalid regression predictions")
    error=p-y
    return {"n":len(y),"mae":float(mean_absolute_error(y,p)),
            "rmse":float(np.sqrt(mean_squared_error(y,p))),"mse":float(mean_squared_error(y,p)),
            "r2":float(r2_score(y,p)),"median_absolute_error":float(median_absolute_error(y,p)),
            "mape_percent":float(100*mean_absolute_percentage_error(y,p)),
            "explained_variance":float(explained_variance_score(y,p)),"mean_error":float(error.mean()),
            "within_10_percent":float((np.abs(error/y)<=.10).mean()),
            "within_20_percent":float((np.abs(error/y)<=.20).mean())}

def tier_edges(y_train):
    edges=np.quantile(np.asarray(y_train,float),[1/3,2/3])
    if edges[0]>=edges[1]: raise ValueError("Train quantile edges must differ")
    return edges

def price_bands(y,edges):
    # Lower: <= q1; middle: >q1 and <=q2; upper: >q2.
    return np.digitize(np.asarray(y,float),edges,right=True)

def aligned_proba(model,X):
    classes=np.asarray(model.classes_)
    if set(classes)!={0,1,2}: raise ValueError("Model must predict three price bands")
    p=np.asarray(model.predict_proba(X),float)[:,np.argsort(classes)]
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1): raise ValueError("Invalid probabilities")
    return p/p.sum(axis=1,keepdims=True)

def classification_metrics(y,p):
    y=np.asarray(y,int); p=np.asarray(p,float); pred=p.argmax(1)
    onehot=np.eye(3)[y]
    return {"n":len(y),"accuracy":float(accuracy_score(y,pred)),
            "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),
            "macro_precision":float(precision_score(y,pred,average="macro",zero_division=0)),
            "macro_recall":float(recall_score(y,pred,average="macro",zero_division=0)),
            "roc_auc_macro_ovr":float(roc_auc_score(y,p,multi_class="ovr",average="macro",labels=[0,1,2])),
            "roc_auc_weighted_ovr":float(roc_auc_score(y,p,multi_class="ovr",average="weighted",labels=[0,1,2])),
            "average_precision_macro":float(average_precision_score(onehot,p,average="macro")),
            "log_loss":float(log_loss(y,p,labels=[0,1,2]))}

def classification_details(y,p):
    pred=p.argmax(1)
    cm=confusion_matrix(y,pred,labels=[0,1,2])
    normalized=np.divide(cm,cm.sum(1,keepdims=True),where=cm.sum(1,keepdims=True)!=0,out=np.zeros_like(cm,dtype=float))
    report=classification_report(y,pred,labels=[0,1,2],target_names=BANDS,output_dict=True,zero_division=0)
    curves={}; per=[]
    for i,band in enumerate(BANDS):
        mask=(y==i).astype(int)
        fpr,tpr,_=roc_curve(mask,p[:,i])
        prec,rec,_=precision_recall_curve(mask,p[:,i])
        area=float(auc(fpr,tpr)); ap=float(average_precision_score(mask,p[:,i]))
        curves[band]={"fpr":fpr.tolist(),"tpr":tpr.tolist(),"precision":prec.tolist(),"recall":rec.tolist(),"roc_auc":area,"average_precision":ap}
        per.append({"band":band,**report[band],"roc_auc":area,"average_precision":ap})
    return {"metrics":classification_metrics(y,p),"cm":cm.tolist(),"normalized_cm":normalized.tolist(),"per_class":per,"curves":curves}

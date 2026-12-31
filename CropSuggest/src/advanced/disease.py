"""Experimental maize image model and optional locally provided image dataset."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from .utils import unavailable
from .data_sources import LEAF,SOURCES
from .farm_models import verified_csv
from .crop_model import SEED

def image_features(path):
    from PIL import Image, ImageOps
    with Image.open(path) as src:
        image=ImageOps.exif_transpose(src).convert('RGB').resize((64,64))
        a=np.asarray(image,dtype=float)/255.
    hist=np.concatenate([np.histogram(a[:,:,i],bins=16,range=(0,1))[0]/4096 for i in range(3)])
    tile=a.reshape(8,8,8,8,3).mean(axis=(1,3)).reshape(-1)
    gray=a.mean(axis=2)
    gx=np.diff(gray,axis=1); gy=np.diff(gray,axis=0)
    texture=np.array([np.abs(gx).mean(),np.abs(gy).mean(),gx.std(),gy.std()])
    return np.concatenate([hist,tile,texture])

def train_disease(path):
    if not path: return None,unavailable('Provide annotated plant disease images and manifest with image_path,label,plant_id.')
    f,meta=verified_csv(path)
    cols=['image_path','label','plant_id']
    if any(k not in f for k in cols):raise ValueError(f'Required columns: {cols}')
    if f[cols].isna().any().any() or len(f)<30 or f.plant_id.nunique()<5 or f.label.nunique()<2:
        raise ValueError('At least 30 labelled images, 5 distinct plants and 2 classes required.')
    parent=Path(path).resolve().parent
    paths=[str((parent/str(p)).resolve()) for p in f.image_path]
    if len(set(paths))!=len(paths):
        raise ValueError('Duplicate image file paths found.')
    hashes=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths]
    if len(set(hashes))!=len(hashes): raise ValueError('Duplicate image content found.')
    x=np.stack([image_features(p) for p in paths])
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(x,groups=f.plant_id))
    train_y=f.label.iloc[tr].astype(str); test_y=f.label.iloc[te].astype(str)
    if train_y.nunique()<2 or not set(test_y).issubset(set(train_y)):
        raise ValueError('Insufficient class coverage in plant-group holdout.')
    m=RandomForestClassifier(n_estimators=150,random_state=SEED,n_jobs=1)
    m.fit(x[tr],train_y); p=m.predict(x[te])
    return m,{'status':'trained','source':meta['source'],'accuracy':accuracy_score(test_y,p),
              'macro_f1':f1_score(test_y,p,average='macro',zero_division=0),
              'train_plants':f.plant_id.iloc[tr].nunique(),'test_plants':f.plant_id.iloc[te].nunique(),
              'note':'Held-out plants; near-duplicate photos and unrepresented conditions may still bias results.'}

def detect_disease(m,path):
    if m is None or not path: return unavailable('Train disease image model and supply an image path.')
    p=m.predict_proba(image_features(path).reshape(1,-1))[0]
    ranking=[{'label':str(m.classes_[i]),'model_score':float(p[i])} for i in np.argsort(-p)[:3]]
    return {'status':'experimental_review_required','candidate_labels':ranking,
            'note':'Uncalibrated image classifier. Refer to an agricultural expert; no treatment is prescribed.'}


def real_leaf_training(data=LEAF):
    if data.sha256.duplicated().any() or data.source_path.duplicated().any():raise ValueError('Duplicate source image')
    tr=data[data.split=='train']; te=data[data.split=='test']
    assert set(tr.sha256).isdisjoint(te.sha256) and set(tr.label)==set(te.label)
    x=np.vstack(tr.features.to_numpy()).astype(float); xt=np.vstack(te.features.to_numpy()).astype(float)
    assert x.shape[1]==xt.shape[1]==244 and np.isfinite(x).all() and np.isfinite(xt).all()
    m=RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=1,min_samples_leaf=1,class_weight='balanced')
    m.fit(x,tr.label); pred=m.predict(xt)
    return m,{'status':'trained_experimental','train_images':len(tr),'test_images':len(te),'labels':m.classes_.tolist(),
              'class_counts_train':tr.label.value_counts().to_dict(),'class_counts_test':te.label.value_counts().to_dict(),
              'accuracy':accuracy_score(te.label,pred),'macro_f1':f1_score(te.label,pred,average='macro',zero_division=0),
              'confusion_matrix':confusion_matrix(te.label,pred,labels=m.classes_).tolist(),
              'source':SOURCES['plantvillage'],'note':'Controlled images; no independent field test. Not a disease diagnosis.'}

def real_leaf_predict(m,features):
    v=np.asarray(features,dtype=float).reshape(1,-1)
    if v.shape[1]!=244 or not np.isfinite(v).all():return {'status':'invalid_input'}
    probs=m.predict_proba(v)[0]
    return {'status':'experimental_review_required','supported_scope':'maize only',
            'candidates':[{'label':str(m.classes_[i]),'uncalibrated_score':float(probs[i])} for i in np.argsort(-probs)[:3]],
            'note':'Model has no validated out-of-domain or field-disease detection; consult a crop specialist.'}

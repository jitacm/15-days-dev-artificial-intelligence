"""Optional user-supplied CSV models with grouped-farm holdout."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from sklearn.metrics import accuracy_score,f1_score,mean_absolute_error,mean_squared_error
from .utils import unavailable,read_json,finite
from .crop_model import validate_measurements,SEED
from .data_sources import FEATURES

def verified_csv(path):
    p=Path(path)
    meta=read_json(str(p)+'.metadata.json')
    if not isinstance(meta,dict) or not str(meta.get('source','')).strip() or meta.get('measurement_compatible') is not True:
        raise ValueError('CSV metadata must document source and affirm compatible measurements.')
    return pd.read_csv(p),meta

def grouped_data(path,target,categorical):
    f,meta=verified_csv(path)
    cols=FEATURES+categorical+['farm_id',target]
    if any(c not in f for c in cols): raise ValueError(f'Required columns: {cols}')
    f=f[cols].copy()
    if f.isna().any().any() or len(f)<30 or f.farm_id.nunique()<5:
        raise ValueError('Provide at least 30 complete measured records across at least 5 distinct farms.')
    for col in FEATURES:
        f[col]=pd.to_numeric(f[col],errors='raise')
    for values in f[FEATURES].to_dict('records'): validate_measurements(values)
    for col in categorical+['farm_id']:
        f[col]=f[col].astype(str).str.strip()
        if f[col].eq('').any(): raise ValueError(f'Empty {col}')
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(f,groups=f.farm_id))
    assert not set(f.iloc[tr].farm_id)&set(f.iloc[te].farm_id)
    pre=ColumnTransformer([('numeric',StandardScaler(),FEATURES),('categorical',OneHotEncoder(handle_unknown='ignore'),categorical)])
    return f,meta,tr,te,pre

def train_regional(path):
    if not path: return None, unavailable('Provide sourced regional CSV with farm_id, season, region, label and the 7 predictors.')
    cats=['region','season']
    f,meta,tr,te,pre=grouped_data(path,'label',cats)
    f['label']=f['label'].astype(str).str.strip()
    if f.label.eq('').any(): raise ValueError('Empty labels')
    train,test=f.iloc[tr],f.iloc[te]
    if train.label.nunique()<2 or not set(test.label).issubset(set(train.label)):
        raise ValueError('Grouped split has inadequate class coverage; collect more farms per crop.')
    m=make_pipeline(pre,RandomForestClassifier(n_estimators=120,random_state=SEED,n_jobs=1))
    m.fit(train[FEATURES+cats],train.label)
    pred=m.predict(test[FEATURES+cats])
    info={'status':'trained','source':meta['source'],'train_farms':train.farm_id.nunique(),'test_farms':test.farm_id.nunique(),
          'accuracy':accuracy_score(test.label,pred),'macro_f1':f1_score(test.label,pred,average='macro',zero_division=0)}
    return {'model':m,'contexts':set(zip(train.region,train.season)),'ranges':{k:(train[k].min(),train[k].max()) for k in FEATURES}},info

def regional_predict(model,values,region,season):
    if model is None: return unavailable('Regional model has not been trained on measured farm records.')
    if (region,season) not in model['contexts']:
        return {'status':'review_required','message':'Unseen region/season combination.'}
    x=validate_measurements(values)
    if any(not lo<=x.iloc[0][k]<=hi for k,(lo,hi) in model['ranges'].items()):
        return {'status':'review_required','message':'Measurements outside regional training range.'}
    x=x.assign(region=region,season=season)
    m=model['model']; p=m.predict_proba(x)[0]
    return {'status':'experimental','rankings':[{'crop':str(m.classes_[i]),'score':float(p[i])}
                                                  for i in np.argsort(-p)[:3]],
            'note':'Grouped-farm evaluated baseline, not calibrated or validated for actual suitability.'}

def train_yield(path):
    if not path:return None,unavailable('Provide sourced measured yields in kg/ha, farm_id, region, season, crop and predictors.')
    cats=['region','season','crop']
    f,meta,tr,te,pre=grouped_data(path,'yield_kg_per_ha',cats)
    f['yield_kg_per_ha']=pd.to_numeric(f['yield_kg_per_ha'],errors='raise')
    if not np.isfinite(f.yield_kg_per_ha).all() or (f.yield_kg_per_ha<0).any():
        raise ValueError('Yield must be finite and nonnegative kg/ha.')
    train,test=f.iloc[tr],f.iloc[te]
    model=make_pipeline(pre,RandomForestRegressor(n_estimators=120,random_state=SEED,n_jobs=1))
    model.fit(train[FEATURES+cats],train.yield_kg_per_ha)
    pred=model.predict(test[FEATURES+cats])
    abs_errors=np.abs(test.yield_kg_per_ha-pred)
    return {'model':model,'contexts':set(zip(train.region,train.season,train.crop)),
            'ranges':{k:(train[k].min(),train[k].max()) for k in FEATURES}},{
        'status':'trained','source':meta['source'],'train_farms':train.farm_id.nunique(),'test_farms':test.farm_id.nunique(),
        'MAE_kg_per_ha':mean_absolute_error(test.yield_kg_per_ha,pred),
        'RMSE_kg_per_ha':np.sqrt(mean_squared_error(test.yield_kg_per_ha,pred)),
        'holdout_error_p90_kg_per_ha':np.quantile(abs_errors,.9),
        'note':'Error quantile is descriptive, not a prediction interval.'}

def predict_yield(model,request):
    if model is None or not request: return unavailable('Train measured-yield model and supply measurements, region, season, crop.')
    cats=request['region'],request['season'],request['crop']
    if cats not in model['contexts']:
        return {'status':'review_required','message':'Unseen crop/region/season combination.'}
    x=validate_measurements(request['measurements'])
    if any(not lo<=x.iloc[0][k]<=hi for k,(lo,hi) in model['ranges'].items()):
        return {'status':'review_required','message':'Measurements outside yield training range.'}
    x=x.assign(region=cats[0],season=cats[1],crop=cats[2])
    return {'status':'experimental','yield_kg_per_ha':float(model['model'].predict(x)[0]),
            'note':'Model estimate only; use grouped holdout errors and independent validation.'}

def optional_fit(fn,path):
    try: return fn(path)
    except (ValueError,KeyError,FileNotFoundError,TypeError,ImportError,OSError,AttributeError,IndexError) as exc:
        return None,{'status':'invalid_data','message':str(exc)}


def market_forecast(path, request):
    """Chronological development/validation/test; do not select using test errors."""
    from .forecasting import one_step_forecast
    if not path or not request:
        return unavailable("Provide market price CSV and market/crop request (price INR/kg, dated observations).")
    f,meta=verified_csv(path)
    fields=["date","market","crop","price_inr_per_kg"]
    if any(c not in f for c in fields): raise ValueError(f"Required columns: {fields}")
    f=f[(f.market==request["market"])&(f.crop==request["crop"])].copy()
    f["date"]=pd.to_datetime(f["date"],format="%Y-%m-%d",errors="raise")
    f["price_inr_per_kg"]=pd.to_numeric(f["price_inr_per_kg"],errors="raise")
    f=f.sort_values("date")
    if len(f)<60 or f.date.duplicated().any() or not np.isfinite(f.price_inr_per_kg).all() or (f.price_inr_per_kg<0).any():
        raise ValueError("Provide at least 60 unique dated nonnegative prices for selected market/crop.")
    gaps=f.date.diff().dropna().dt.days.unique()
    if len(gaps)!=1 or gaps[0] not in (1,7):
        raise ValueError("Prices must use a regular observed daily or weekly cadence; no silent imputation.")
    cadence=int(gaps[0])
    series=pd.Series(f.price_inr_per_kg.to_numpy(),index=pd.PeriodIndex(f.date,freq="D" if cadence==1 else "W-SUN"))
    result=one_step_forecast(series,"INR/kg","daily" if cadence==1 else "weekly")
    if result["status"]=="historical_experiment":
        result.update({"status":"experimental","source":meta["source"],"market":request["market"],"crop":request["crop"],
                       "cadence_days":cadence,"last_observation":f.date.iloc[-1].date().isoformat(),
                       "forecast_date":(f.date.iloc[-1]+pd.Timedelta(days=cadence)).date().isoformat(),
                       "estimated_inr_per_kg":result["next_observed_period_estimate"],
                       "note":"Historical one-step estimate; not a real-time market quote or guarantee."})
    return result

"""National yield and observed mandi price forecasting."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
from .data_sources import YIELD, MARKET, SOURCES
from .utils import unavailable

def one_step_forecast(series,unit,frequency):
    s=series.sort_index().dropna().astype(float)
    if len(s)<24 or s.index.has_duplicates or not np.isfinite(s.to_numpy()).all() or (s<0).any():
        return unavailable('Need at least 24 unique finite nonnegative observations.')
    idx=s.index
    def interval(i,j):
        if isinstance(idx,pd.PeriodIndex):return float(idx[i].ordinal-idx[j].ordinal)
        return float(idx[i]-idx[j])
    rows=[]
    for i in range(3,len(s)):
        rows.append({'lag1':s.iloc[i-1],'lag2':s.iloc[i-2],'mean3':float(s.iloc[i-3:i].mean()),
                     'previous_gap':interval(i-1,i-2),'target':s.iloc[i]})
    f=pd.DataFrame(rows); cols=['lag1','lag2','mean3','previous_gap']
    dev=int(len(f)*.6); val=int(len(f)*.8)
    if dev<8 or val<=dev or val>=len(f):return unavailable('Insufficient chronological validation partitions.')
    fit=lambda x:make_pipeline(StandardScaler(),Ridge(alpha=3)).fit(x[cols],x.target)
    model=fit(f.iloc[:dev])
    valid=f.iloc[dev:val]; test=f.iloc[val:]
    val_scores={'persistence':float(mean_absolute_error(valid.target,valid.lag1)),
                'ridge_lags':float(mean_absolute_error(valid.target,np.maximum(0,model.predict(valid[cols]))))}
    chosen=min(val_scores,key=val_scores.get)
    model=fit(f.iloc[:val])
    pred=test.lag1.to_numpy() if chosen=='persistence' else np.maximum(0,model.predict(test[cols]))
    rmse=float(np.sqrt(mean_squared_error(test.target,pred)))
    mae=float(mean_absolute_error(test.target,pred))
    model=fit(f)
    x=pd.DataFrame([{'lag1':s.iloc[-1],'lag2':s.iloc[-2],'mean3':float(s.iloc[-3:].mean()),
                     'previous_gap':interval(len(s)-1,len(s)-2)}],columns=cols)
    point=float(s.iloc[-1] if chosen=='persistence' else max(0,model.predict(x)[0]))
    return {'status':'historical_experiment','frequency':frequency,'unit':unit,'observations':len(s),
            'first_observation':str(s.index[0]),'last_observation':str(s.index[-1]),'last_actual':float(s.iloc[-1]),
            'chosen':chosen,'validation_MAE':val_scores,
            'chronological_test':{'rows':len(test),'MAE':mae,'RMSE':rmse,'persistence_MAE':float(mean_absolute_error(test.target,test.lag1))},
            'next_observed_period_estimate':point,
            'note':'Retrospective one-step estimate from historical snapshot. Not an up-to-date quote or a farm-level forecast.'}

def nation_yield(crop):
    f=YIELD[YIELD.crop==crop]
    if f.empty:return unavailable('National history is available for rice, maize, banana and cotton.')
    r=one_step_forecast(f.set_index('year').yield_kg_per_ha,'kg/ha','annual')
    if r['status']=='historical_experiment':
        r.update({'country':'India','crop':crop,'source':f.source.iloc[0],'commodity_definition':f.commodity_definition.iloc[0],
                  'forecast_period':int(f.year.max())+1})
    return r

def mandi_forecast(selection,unit=None,data=MARKET):
    fields=['State','District','Market','Commodity','Variety','Grade']
    if not isinstance(selection,dict) or set(selection)!=set(fields):
        return unavailable('Supply all six market-series identifiers; do not pool different varieties or grades.')
    f=data.copy()
    for k in fields: f=f[f[k].astype(str).str.casefold()==str(selection[k]).casefold()]
    if f.empty:return unavailable('No matching historical series.')
    if unit not in (None,'INR/quintal','INR/kg'):return {'status':'invalid_input','message':'Unit must be verified INR/quintal, INR/kg or None.'}
    f['date']=pd.to_datetime(f.Arrival_Date,errors='raise')
    f['price']=pd.to_numeric(f.Modal_Price,errors='raise')
    if not np.isfinite(f.price).all() or (f.price<=0).any():return {'status':'invalid_data','message':'Source prices must be finite and positive'}
    # Collapse exact date records of a single series via median, then use observed weeks only.
    weekly=f.groupby(f.date.dt.to_period('W-SUN')).price.median().sort_index()
    if unit=='INR/quintal':weekly=weekly/100
    r=one_step_forecast(weekly,'INR/kg' if unit else 'source modal price units (denominator unverified)','observed-week median')
    r.update({'series':selection,'daily_records':len(f),'distinct_weeks':len(weekly),
              'latest_record_date':f.date.max().date().isoformat(),'source':SOURCES['mandi']['url'],
              'price_usable_for_profit':unit is not None and r['status']=='historical_experiment', 'forecast_date':None})
    return r

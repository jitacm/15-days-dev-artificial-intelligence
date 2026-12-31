"""Historical district observations and sourced season calendar."""
import re
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from .utils import unavailable
from .data_sources import DISTRICT,SOURCES

REGION_CROP_MAP={'RICE':'rice','MAIZE':'maize','CHICKPEA':'chickpea','PIGEONPEA':'pigeonpeas','COTTON':'cotton'}

def regional_history(region,rankings=None,data=DISTRICT):
    f=data[(data.state.str.casefold()==str(region['state']).casefold())&(data.district.str.casefold()==str(region['district']).casefold())].copy()
    if f.empty:return unavailable('District is outside this historical regional snapshot.')
    last=int(f.year.max())
    f=f[f.year>=last-2]
    area=f.groupby('crop').area_1000_ha.mean().mul(1000).sort_values(ascending=False)
    evidence=[{'source_crop':str(k),'mean_area_ha':float(v),'model_label':REGION_CROP_MAP.get(k)} for k,v in area.items() if v>0]
    lookup={e['model_label']:e['mean_area_ha'] for e in evidence if e['model_label']}
    joined=[{**r,'historical_mean_area_ha':lookup.get(r['crop'])} for r in (rankings or [])]
    return {'status':'historical_context','state':region['state'],'district':region['district'],
            'observed_years':[last-2,last],'area_rankings':evidence,'model_labels_with_separate_evidence':joined,
            'season':None,'source':SOURCES['district']['url'],'note':'Historical annual area for selected crops only; not a current crop suitability or market share measure.'}

STATE_SEASON_CALENDAR={
    'kharif':{'period':'June–October','labels':['rice','cotton','pigeonpeas','maize']},
    'rabi':{'period':'October–April','labels':['chickpea']},
    'summer':{'period':'February–June','labels':['watermelon','mungbean','maize']}
}

SEASON_CALENDAR_SOURCE='https://mahaagx.maharashtra.gov.in/stories/crop/'

def season_calendar(region,rankings=None):
    # State-level calendar explicitly documents only a subset of the original 22 labels.
    if str(region['state']).casefold()!='maharashtra':
        return unavailable('No state calendar configured for this state.',download=SOURCES['seasonal_apy']['url'])
    season=str(region['season']).strip().casefold()
    if season=='zaid':season='summer'
    if season not in STATE_SEASON_CALENDAR:return unavailable('Supported state calendar seasons: Kharif, Rabi and Summer (Zaid).')
    rule=STATE_SEASON_CALENDAR[season]
    labels=set(rule['labels'])
    return {'status':'state_calendar_context','state':'Maharashtra','season':season,'period':rule['period'],
            'matching_model_labels':rule['labels'],'source':SEASON_CALENDAR_SOURCE,
            'rankings_with_separate_season_evidence':[{**r,'listed_for_season':r['crop'] in labels} for r in (rankings or [])],
            'note':'State calendar lists typical crops; not an exhaustive suitability list or district-specific area measurement. Probabilities are not changed.',
            'district_season_csv_source':SOURCES['seasonal_apy']['url']}

def load_seasonal_apy(path,source,region,rankings=None):
    if not path and not source:
        return season_calendar(region,rankings)
    if not path or not source:return unavailable('Set both seasonal_apy_csv and seasonal_apy_source after downloading official district-season crop area records.',
                                                 download=SOURCES['seasonal_apy']['url'])
    f=pd.read_csv(path)
    norm=lambda s:re.sub(r'[^a-z0-9]+','_',str(s).strip().lower()).strip('_')
    f=f.rename(columns={c:norm(c) for c in f.columns})
    aliases={'state_name':'state','district_name':'district','crop_year':'year','area':'area_ha'}
    f=f.rename(columns={k:v for k,v in aliases.items() if k in f and v not in f})
    fields=['state','district','year','season','crop','area_ha']
    if any(k not in f for k in fields) or f[fields].isna().any().any():raise ValueError(f'Need complete columns: {fields}')
    f['area_ha']=pd.to_numeric(f.area_ha,errors='raise')
    f['year']=pd.to_numeric(f.year,errors='raise')
    if not np.isfinite(f.area_ha).all() or (f.area_ha<0).any() or not np.isfinite(f.year).all() or (f.year%1!=0).any():
        raise ValueError('Area must be nonnegative hectares and year an integer start-year.')
    for k in ['state','district','season','crop']:f[k]=f[k].astype(str).str.strip()
    f=f.drop_duplicates(subset=fields)
    if f.duplicated(['state','district','year','season','crop']).any():raise ValueError('Conflicting duplicate APY keys; aggregate from verified source before import.')
    for k in ['state','district','season']:f=f[f[k].str.casefold()==str(region[k]).casefold()]
    if f.empty:return unavailable('No matching state, district and season in official export.')
    latest=int(f.year.max())
    totals=f[f.year==latest].groupby('crop').area_ha.sum().sort_values(ascending=False)
    return {'status':'historical_context','source':source,'year':latest,'season':region['season'],
            'area_rankings':[{'crop':c,'area_ha':v} for c,v in totals.items() if v>0]}

def train_district_yield(data=DISTRICT):
    # Only crops with unambiguous kg/ha yield field; cotton excluded here due local lint/bale vs seed-cotton definitions.
    f=data[data.crop.isin(['RICE','MAIZE','CHICKPEA','PIGEONPEA'])].copy().sort_values(['district','crop','year'])
    f=f[(f.area_1000_ha>0)&np.isfinite(f.yield_kg_per_ha)&(f.yield_kg_per_ha>=0)]
    f['lag_yield']=f.groupby(['district','crop']).yield_kg_per_ha.shift(1)
    f['lag_year']=f.groupby(['district','crop']).year.shift(1)
    f=f[f.year-f.lag_year==1].dropna(subset=['lag_yield'])
    # Separate by year and report 2017 chronological holdout. Only previous-year yield and crop/district identities.
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    cols=['district','crop','lag_yield']; last=int(f.year.max())
    tr=f[f.year<last]; te=f[f.year==last]
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),['district','crop']),('num','passthrough',['lag_yield'])])
    model=make_pipeline(pre,RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=1,min_samples_leaf=3))
    model.fit(tr[cols],tr.yield_kg_per_ha)
    pred=model.predict(te[cols])
    report={'status':'historical_experiment','holdout_year':last,'train_rows':len(tr),'test_rows':len(te),
            'MAE_kg_per_ha':mean_absolute_error(te.yield_kg_per_ha,pred),'persistence_MAE_kg_per_ha':mean_absolute_error(te.yield_kg_per_ha,te.lag_yield),
            'source':SOURCES['district']['url'],'note':'District-level reported annual averages, not farm yields. Refit on all observations after reporting.'}
    model.fit(f[cols],f.yield_kg_per_ha)
    return model,report

def district_estimate(model,region,crop,data=DISTRICT):
    reverse={v:k for k,v in REGION_CROP_MAP.items() if k!='COTTON'}
    if crop not in reverse:return unavailable('District model supports rice, maize, chickpea and pigeonpeas.')
    f=data[(data.state.str.casefold()==str(region['state']).casefold())&(data.district.str.casefold()==str(region['district']).casefold())&(data.crop==reverse[crop])&(data.area_1000_ha>0)].sort_values('year')
    if len(f)<3:return unavailable('Insufficient district history for crop.')
    last=f.iloc[-1]
    x=pd.DataFrame([{'district':last.district,'crop':last.crop,'lag_yield':last.yield_kg_per_ha}])
    return {'status':'historical_experiment','district':last.district,'crop':crop,'last_observed_year':int(last.year),
            'estimated_year':int(last.year)+1,'yield_kg_per_ha':float(model.predict(x)[0]),'note':'Historical back-of-series estimate, not for a future farm.'}

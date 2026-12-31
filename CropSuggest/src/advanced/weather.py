"""Opt-in weather API and source-backed irrigation scenarios."""
import json
from urllib.request import urlopen
from urllib.parse import urlencode
from .utils import finite, unavailable
from .data_sources import SOURCES

def parse_weather(response):
    current=response['current']; daily=response['daily']
    today=str(current['time'])[:10]
    dates=daily['time']; rain=daily['precipitation_sum']
    if len(dates)!=len(rain): raise ValueError('Weather daily arrays are not aligned')
    history=[{'date':d,'rainfall_mm':v} for d,v in zip(dates,rain) if d<today]
    forecast=[{'date':d,'rainfall_mm':v} for d,v in zip(dates,rain) if d>=today]
    def sum_complete(rows):
        return sum(finite(r['rainfall_mm'],'rainfall',0) for r in rows) if len(rows)==7 and all(r['rainfall_mm'] is not None for r in rows) else None
    return {'status':'ok','source':'Open-Meteo','timezone':response.get('timezone'),
            'current':{'time':current['time'],'temperature_c':current.get('temperature_2m'),
                       'humidity_percent':current.get('relative_humidity_2m')},
            'previous_7_complete_days':history,'previous_7_day_rainfall_mm':sum_complete(history),
            'today_and_next_6_days':forecast,'forecast_7_day_rainfall_mm':sum_complete(forecast),
            'auto_applied_to_model':False,'note':'Verify measurement aggregation, units and rainfall period before using model inputs.'}

def get_weather(coords,live=False):
    if not live: return {'status':'disabled','enable':'CONFIG.run_live_weather','auto_applied_to_model':False}
    if not coords: return unavailable('Provide latitude and longitude.')
    try:
        params={'latitude':finite(coords['latitude'],'latitude',-90,90),
                'longitude':finite(coords['longitude'],'longitude',-180,180),
                'current':'temperature_2m,relative_humidity_2m','daily':'precipitation_sum',
                'past_days':7,'forecast_days':7,'timezone':'auto',
                'temperature_unit':'celsius','precipitation_unit':'mm'}
        with urlopen('https://api.open-meteo.com/v1/forecast?'+urlencode(params),timeout=15) as r:
            return parse_weather(json.load(r))
    except (OSError,KeyError,ValueError,TypeError) as exc:
        return {'status':'unavailable','message':str(exc),'auto_applied_to_model':False}


def irrigation_estimate(data):
    if not data:
        return unavailable('Provide daily ET0_mm, crop coefficient Kc and effective_rainfall_mm, application_efficiency (0–1), and area_hectares.',
                           units={'ET0_mm':'mm/day','effective_rainfall_mm':'mm/day','area_hectares':'ha'})
    et0=finite(data['ET0_mm'],'ET0_mm',0); kc=finite(data['Kc'],'Kc',0)
    rain=finite(data['effective_rainfall_mm'],'effective_rainfall_mm',0)
    eff=finite(data['application_efficiency'],'application_efficiency',1e-6,1)
    area=finite(data['area_hectares'],'area_hectares',0)
    if area<=0: raise ValueError('area must be positive')
    deficit=max(0,et0*kc-rain)
    return {'status':'estimate','crop_ET_mm_per_day':et0*kc,'net_deficit_mm_per_day':deficit,
            'gross_irrigation_mm_per_day':deficit/eff,'gross_litres_per_day':deficit/eff*area*10000,
            'note':'Simple daily water balance; excludes soil water storage, runoff details, growth changes and scheduling constraints. Use locally verified inputs.'}


KC_STAGE={
 'maize':{'initial':.40,'development':.80,'mid':1.15,'late':.70},
 'cotton':{'initial':.45,'development':.75,'mid':1.15,'late':.75},
 'lentil':{'initial':.45,'development':.75,'mid':1.10,'late':.50},
 'dry_bean':{'initial':.35,'development':.70,'mid':1.10,'late':.30}
}

def live_weather_snapshot(coords):
    from datetime import datetime,timezone
    params={'latitude':finite(coords['latitude'],'latitude',-90,90),'longitude':finite(coords['longitude'],'longitude',-180,180),
            'current':'temperature_2m,relative_humidity_2m','daily':'precipitation_sum,et0_fao_evapotranspiration',
            'past_days':7,'forecast_days':7,'timezone':'auto','temperature_unit':'celsius','precipitation_unit':'mm'}
    try:
        with urlopen('https://api.open-meteo.com/v1/forecast?'+urlencode(params),timeout=15) as r:data=json.load(r)
        return {'retrieved_utc':datetime.now(timezone.utc).isoformat(),'response':data}
    except (OSError,ValueError,KeyError) as e:return {'status':'unavailable','message':str(e)}

def water_forecast(snapshot,scenario):
    if 'response' not in snapshot:return unavailable('Weather response unavailable.')
    if not scenario:return unavailable('Provide crop, stage, area, efficiency and effective rain fraction.')
    crop,stage=scenario['crop'],scenario['stage']
    if crop not in KC_STAGE or stage not in KC_STAGE[crop]:
        return unavailable('Supported FAO coefficient categories: maize, cotton, lentil, dry_bean and stages initial/development/mid/late.')
    area=finite(scenario['area_hectares'],'area_hectares',1e-9); eff=finite(scenario['application_efficiency'],'efficiency',1e-9,1)
    fraction=finite(scenario['effective_rain_fraction'],'effective rain fraction',0,1)
    response=snapshot['response']; daily=response['daily']; current_date=str(response['current']['time'])[:10]
    if len(daily['time'])!=len(daily['precipitation_sum']) or len(daily['time'])!=len(daily['et0_fao_evapotranspiration']):
        raise ValueError('Weather arrays are not aligned')
    Kc=KC_STAGE[crop][stage]; days=[]
    for day,rain,et0 in zip(daily['time'],daily['precipitation_sum'],daily['et0_fao_evapotranspiration']):
        if day<current_date:continue
        if rain is None or et0 is None:
            days.append({'date':day,'status':'missing_weather'});continue
        rain=finite(rain,'rainfall',0); et0=finite(et0,'ET0',0)
        net=max(0,et0*Kc-rain*fraction)
        days.append({'date':day,'ET0_mm':et0,'rain_mm':rain,'crop_ET_mm':et0*Kc,'net_deficit_mm':net,
                     'gross_water_litres':net/eff*area*10000})
    return {'status':'scenario_estimate','weather_retrieved_utc':snapshot['retrieved_utc'],'scenario':scenario,'Kc':Kc,
            'source':SOURCES['water']['url'],'weather_source':SOURCES['weather']['url'],'days':days,
            'gross_total_litres':sum(i['gross_water_litres'] for i in days) if days and all('gross_water_litres' in i for i in days) else None,
            'note':'Historical snapshot if refresh_weather is false; validate local weather, soil water and irrigation assumptions.'}

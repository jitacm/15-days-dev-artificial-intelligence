"""Lab-advisory and crop-rotation context; never invent fertilizer rates."""
from .utils import finite, unavailable, read_json
from .data_sources import SOURCES

def load_guidelines(path):
    g=read_json(path)
    if g is not None and (not isinstance(g,dict) or not str(g.get('source','')).strip()):
        raise ValueError('Guidelines require a nonempty verified source')
    return g

def same(a,b):
    return str(a).strip().casefold()==str(b).strip().casefold()

def regional_rotation(recommendation,request,guidelines):
    if not guidelines: return unavailable('Provide trusted region/season/rotation guidelines; dataset contains no such fields.')
    region,season,previous=(request.get(k) for k in ('region','season','previous_crop'))
    regional=[r for r in guidelines.get('season_region',[]) if same(r['region'],region) and same(r['season'],season)]
    rotations=[r for r in guidelines.get('rotation',[]) if previous and same(r['region'],region) and same(r['previous_crop'],previous)]
    allowed_region={str(c).casefold() for r in regional for c in r['crops']}
    allowed_rotation={str(c).casefold() for r in rotations for c in r['next_crops']}
    rankings=[{**r,'season_region_match':r['crop'].casefold() in allowed_region if regional else None,
               'rotation_match':r['crop'].casefold() in allowed_rotation if rotations else None}
              for r in recommendation.get('ranked_dataset_labels',[])]
    matched=[r['crop'] for r in rankings if r['season_region_match'] is True and
             (not previous or r['rotation_match'] is True)]
    return {'status':'ok' if regional and (not previous or rotations) else 'partial',
            'source':guidelines['source'],'ranked_context':rankings,'context_matches':matched,
            'rotation_status':'ok' if rotations else 'previous_crop_or_rule_missing',
            'candidate_for_expert_review':matched[0] if matched and recommendation['status']=='ok' else None}

def soil_health(soil,crop,region,guidelines):
    if not soil or not crop or not guidelines:
        return unavailable('Provide lab soil_test with unit,N,P,K,ph; crop, region and sourced soil guidelines.')
    matching=[r for r in guidelines.get('soil',[]) if same(r['crop'],crop) and same(r['region'],region) and same(r['unit'],soil.get('unit'))]
    if len(matching)!=1:
        return unavailable('Exactly one matching crop/region/lab-unit rule is required.')
    rule=matching[0]; checks={}
    for f in ['N','P','K','ph']:
        v=finite(soil.get(f),f,0,14 if f=='ph' else None)
        lo,hi=rule['ranges'][f]; lo=finite(lo,f+' min',0,14 if f=='ph' else None); hi=finite(hi,f+' max',lo,14 if f=='ph' else None)
        checks[f]={'value':v,'guideline_range':[lo,hi],'status':'low' if v<lo else 'high' if v>hi else 'within_guideline'}
    return {'status':'ok','source':guidelines['source'],'crop':crop,'soil_unit':soil['unit'],
            'checks':checks,'fertilizer_guidance':rule.get('fertilizer_guidance'),
            'note':'Guideline comparison only. Verify with a local agronomist before applying fertilizer.'}


SHC_PARAMETERS={'N','P','K','S','Zn','Fe','Cu','Mn','B','ph','EC','OC'}

def read_shc(card):
    if not card:return unavailable('Supply actual Soil Health Card JSON, including lab source, crop, measurements and advisory.')
    if not str(card.get('source','')).strip() or not str(card.get('crop','')).strip():raise ValueError('Card source and crop are required')
    raw=card.get('measurements',{})
    if not raw or not set(raw)<=SHC_PARAMETERS:raise ValueError('Supply at least one recognized Soil Health Card parameter')
    measured={}
    for name,entry in raw.items():
        v=finite(entry['value'],name,0,14 if name=='ph' else None)
        if not str(entry.get('unit','')).strip() or not str(entry.get('status','')).strip():raise ValueError('Each reading needs lab unit and lab-reported status')
        measured[name]={'value':v,'unit':entry['unit'],'lab_status':entry['status']}
    advice=[]
    for row in card.get('fertilizer_advisory',[]):
        if not str(row.get('product','')).strip() or not str(row.get('unit','')).strip():raise ValueError('Advisory requires product and unit')
        advice.append({'product':row['product'],'amount':finite(row['amount'],'amount',0),'unit':row['unit']})
    return {'status':'lab_advisory_transcription','source':card['source'],'crop':card['crop'],'measurements':measured,
            'missing_parameters':sorted(SHC_PARAMETERS-set(measured)),'fertilizer_advisory':advice,
            'note':'Lab-supplied values and doses only; confirm card applies to this field and crop.'}

def rotation_review(previous,rankings):
    cereal={'rice','maize'}; legumes={'chickpea','pigeonpeas','lentil','mungbean','blackgram','mothbeans','kidneybeans'}
    if not previous:return unavailable('Provide previous crop.')
    previous=str(previous).casefold(); candidates=[]
    for item in rankings:
        c=item['crop']
        flag='diversification_candidate' if (previous in cereal and c in legumes) or (previous in legumes and c in cereal) else ('same_crop_review' if c==previous else 'needs_local_review')
        candidates.append({'crop':c,'rotation_flag':flag})
    return {'status':'general_context','previous_crop':previous,'candidates':candidates,'source':SOURCES['rotation']['url'],
            'note':'Diversification can help soil and pest management; rotations depend on crop-specific hosts, season and local conditions. Not a prescribed sequence.'}


def profitability(request):
    if not request:return unavailable('Supply area_hectares, cost_inr_total, and explicit low/base/high yield kg/ha and price INR/kg scenarios.')
    area=finite(request['area_hectares'],'area_hectares',0); cost=finite(request['cost_inr_total'],'cost_inr_total',0)
    if area<=0:raise ValueError('Area must be positive')
    yields=[finite(request['yield_kg_per_ha'][k],k+' yield',0) for k in ('low','base','high')]
    prices=[finite(request['price_inr_per_kg'][k],k+' price',0) for k in ('low','base','high')]
    if yields!=sorted(yields) or prices!=sorted(prices):raise ValueError('Scenario values must be ordered low, base, high')
    scenarios={}
    for k,yld,price in zip(('low','base','high'),yields,prices):
        rev=area*yld*price
        scenarios[k]={'yield_kg_per_ha':yld,'price_inr_per_kg':price,'production_kg':area*yld,'revenue_inr':rev,'net_inr':rev-cost,
                      'break_even_price_inr_per_kg':cost/(area*yld) if yld>0 else None}
    return {'status':'scenario_calculation','cost_inr_total':cost,'area_hectares':area,'scenarios':scenarios,
            'note':'User-provided scenarios, not model confidence bounds. Missing taxes, losses or transport must be included in costs.'}

"""Combine independent modules into one JSON response without a UI or server."""
from pathlib import Path
from .crop_model import train_crop, recommend, save_bundle, load_bundle
from .data_sources import ROOT, SOURCES, WEATHER, LEAF, MANIFEST
from .regional import regional_history, load_seasonal_apy, train_district_yield, district_estimate
from .forecasting import nation_yield, mandi_forecast
from .weather import parse_weather, live_weather_snapshot, water_forecast, irrigation_estimate
from .agronomy import (read_shc, rotation_review, profitability, load_guidelines, regional_rotation, soil_health)
from .disease import real_leaf_training, real_leaf_predict, image_features, train_disease, detect_disease
from .farm_models import optional_fit, train_regional, regional_predict, train_yield, predict_yield, market_forecast
from .assistant import sourced_assistant
from .utils import protected, unavailable, finite

DEFAULT_ARTIFACT = ROOT / "models" / "crop_suggest_complete.joblib"
DEFAULT_REQUEST = ROOT / "examples" / "request.json"
DEFAULT_METRICS = ROOT / "reports" / "advanced_metrics.json"

def train_all(mode="quick", run_xgboost=False, confidence_threshold=0.60):
    """Train core and bundled historical models once; do not train at module import."""
    bundle, crop_report = train_crop(mode, run_xgboost, confidence_threshold)
    district_model, district_report = train_district_yield()
    leaf_model, leaf_report = real_leaf_training()
    bundle.update({"district_model":district_model, "district_report":district_report,
                   "leaf_model":leaf_model, "leaf_report":leaf_report})
    report={"schema_version":"3.0", "crop_model":crop_report, "district_model":district_report,
            "disease_model":leaf_report, "data_manifest":MANIFEST}
    return bundle, report

def _resolve_optional_paths(request, base):
    """Interpret request paths relative to the JSON file, not the process's current directory."""
    request=dict(request)
    data=request.get("data") or {}
    if not isinstance(data,dict): raise ValueError("data must be an object")
    def absolute(value):
        if value is None: return None
        if not isinstance(value,str) or not value.strip(): raise ValueError("Optional file path must be a nonempty string or null")
        p=Path(value).expanduser()
        return str((base/p).resolve()) if not p.is_absolute() else str(p.resolve())
    request["data"]={k:absolute(v) for k,v in data.items()}
    for k in ("seasonal_apy_csv","image_path"):
        request[k]=absolute(request.get(k))
    return request

def run_prediction(bundle, request, base_dir=None):
    """Return JSON-ready values. Invalid optional modules do not suppress valid core output."""
    if not isinstance(request,dict): raise ValueError("request must be a JSON object")
    if base_dir is not None: request=_resolve_optional_paths(request,Path(base_dir))
    data=request.get("data") or {}
    if not isinstance(data,dict): raise ValueError("data must be an object")
    if not isinstance(request.get("explain",True),bool): raise ValueError("explain must be boolean")
    if not isinstance(request.get("refresh_weather",False),bool): raise ValueError("refresh_weather must be boolean")
    prediction=recommend(request.get("measurements"),bundle,request.get("top_k",3),request.get("explain",True))
    if prediction["status"]=="invalid_input":
        return {"schema_version":"3.0","status":"invalid_input","crop_prediction":prediction}
    rankings=prediction.get("ranked_dataset_labels",[])
    region=request.get("region")
    if region is not None and not isinstance(region,dict): raise ValueError("region must contain state, district and season")
    region=region or {}
    full_region=", ".join(str(region[k]) for k in ("district","state") if region.get(k))
    season=region.get("season")
    crop=request.get("yield_crop")
    region_result=protected(regional_history,region,rankings) if region else unavailable("Provide state and district.")
    seasonal=protected(load_seasonal_apy,request.get("seasonal_apy_csv"),request.get("seasonal_apy_source"),region,rankings) if region else unavailable("Provide state, district and season.")
    national=protected(nation_yield,crop) if crop else unavailable("Provide yield_crop.")
    district=protected(district_estimate,bundle["district_model"],region,crop) if region and crop else unavailable("Provide region and yield_crop.")
    market=protected(mandi_forecast,request.get("mandi"),request.get("price_unit")) if request.get("mandi") else unavailable("Provide all six identifiers for the historical price series.")
    # Never silently reuse Nagpur demo weather for a different location.
    coords=request.get("coords")
    if request.get("refresh_weather",False):
        snapshot=protected(live_weather_snapshot,coords) if coords else unavailable("Provide latitude/longitude.")
        weather_mode="live_request"
    elif not coords:
        snapshot=unavailable("Provide explicit coordinates or use the demo coordinates.")
        weather_mode="disabled"
    elif isinstance(coords,dict) and coords.get("latitude")==21.1458 and coords.get("longitude")==79.0882:
        snapshot=WEATHER
        weather_mode="recorded_demo_snapshot"
    else:
        snapshot=unavailable("Recorded snapshot only covers the example Nagpur coordinates. Enable refresh_weather for a different location.")
        weather_mode="disabled"
    weather=protected(parse_weather,snapshot["response"]) if "response" in snapshot else snapshot
    irrigation=protected(water_forecast,snapshot,request.get("irrigation_scenario"))
    manual=protected(irrigation_estimate,request.get("manual_irrigation"))
    card=protected(read_shc,request.get("soil_health_card"))
    guidelines=protected(load_guidelines,data.get("guidelines_json"))
    if isinstance(guidelines,dict) and guidelines.get("status")=="invalid_data":
        context=soil=guidelines
    else:
        context=protected(regional_rotation,prediction,{"region":full_region,"season":season,"previous_crop":request.get("previous_crop")},guidelines)
        soil=protected(soil_health,request.get("soil_test"),prediction.get("recommended_dataset_label"),full_region,guidelines)
    # Optional data models train only when the requesting local user supplies a file.
    regional_model,regional_report=optional_fit(train_regional,data.get("regional_csv"))
    farm_yield_model,farm_yield_report=optional_fit(train_yield,data.get("yield_csv"))
    extra_disease,extra_disease_report=optional_fit(train_disease,data.get("disease_manifest_csv"))
    farm_region_result=protected(regional_predict,regional_model,request.get("measurements"),full_region,season)
    farm_yield_result=protected(predict_yield,farm_yield_model,request.get("farm_yield_request"))
    farm_market=protected(market_forecast,data.get("market_csv"),request.get("farm_market_request"))
    image_path=request.get("image_path")
    sample=LEAF[LEAF.split=="test"].iloc[0]
    leaf_example=real_leaf_predict(bundle["leaf_model"],sample.features)
    leaf_example.update({"source_path":sample.source_path,"recorded_label":sample.label,"demonstration":"published test feature vector"})
    if not image_path:
        image_result={"status":"not_requested"}
    elif str(request.get("image_crop","")).casefold()=="maize":
        image_result=protected(lambda p:real_leaf_predict(bundle["leaf_model"],image_features(p)),image_path)
    else:
        image_result=unavailable("Confirm image_crop is maize to use the bundled maize-only experimental model.")
    additional_image=protected(detect_disease,extra_disease,image_path) if image_path and extra_disease is not None else unavailable("Supply optional annotated image manifest and image path.")
    return {
        "schema_version":"3.0","status":prediction["status"],"crop_prediction":prediction,
        "regional_history":region_result,"seasonal_context":seasonal,
        "national_yield":national,"district_yield":district,
        "district_model_evaluation":bundle["district_report"],"historical_mandi_price":market,
        "plant_disease":{"evaluation":bundle["leaf_report"],"example":leaf_example,"your_image":image_result,
                         "custom_training":extra_disease_report,"custom_prediction":additional_image},
        "weather":{"mode":weather_mode,"retrieved_utc":snapshot.get("retrieved_utc"),"data":weather},
        "weather_and_irrigation":irrigation,"manual_irrigation":manual,
        "soil_health_card":card,"soil_guideline_comparison":soil,"region_rotation_guidelines":context,
        "rotation":protected(rotation_review,request.get("previous_crop"),rankings),
        "profitability":protected(profitability,request.get("cost_scenarios")),
        "assistant":protected(sourced_assistant,request.get("faq"),data.get("knowledge_json")),
        "optional_farm_models":{"regional_training":regional_report,"regional_prediction":farm_region_result,
                                "yield_training":farm_yield_report,"yield_prediction":farm_yield_result,"market_prediction":farm_market},
        "model_scope":"Experimental decision support. Historical observations, label scores and scenarios are independent; not current farm prescriptions.",
        "sources":SOURCES
    }

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.advanced.data_sources import ROOT, original_frame, YIELD, DISTRICT, MARKET, LEAF, WEATHER, MANIFEST
from src.advanced.crop_model import recommend, save_bundle, load_bundle, model_prob, validate_measurements, train_crop
from src.advanced.forecasting import nation_yield, mandi_forecast
from src.advanced.regional import load_seasonal_apy, regional_history
from src.advanced.weather import water_forecast, parse_weather
from src.advanced.agronomy import read_shc, profitability
from src.advanced.assistant import sourced_assistant
from src.advanced.farm_models import train_regional, train_yield, regional_predict, predict_yield, market_forecast
from src.advanced.disease import train_disease, detect_disease, image_features
from src.advanced.service import train_all, run_prediction, DEFAULT_REQUEST
from src.advanced.utils import read_object, json_text

class AdvancedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle,cls.report=train_all()
        cls.request=read_object(DEFAULT_REQUEST)
        cls.sample=cls.request["measurements"]
    def test_data_integrity(self):
        self.assertEqual(len(original_frame()),2200)
        self.assertEqual([len(x) for x in (YIELD,DISTRICT,MARKET,LEAF)],[256,1632,1244,136])
        self.assertEqual(LEAF.sha256.nunique(),136)
    def test_core_prediction_and_shap(self):
        result=recommend(self.sample,self.bundle)
        self.assertEqual(len(result["ranked_dataset_labels"]),3)
        self.assertAlmostEqual(sum(v["label_probability"] for v in recommend(self.sample,self.bundle,22,False)["ranked_dataset_labels"]),1)
        self.assertAlmostEqual(result["explanation"]["additivity_residual"],0,places=8)
        self.assertAlmostEqual(result["explanation"]["prediction_probability"],result["ranked_dataset_labels"][0]["label_probability"])
    def test_invalid_and_novel_input(self):
        for vals in [{},{**self.sample,"humidity":101},{**self.sample,"ph":float("nan")},{**self.sample,"N":True}]:
            self.assertEqual(recommend(vals,self.bundle,explain=False)["status"],"invalid_input")
        self.assertEqual(recommend({**self.sample,"N":1_000_000},self.bundle,explain=False)["status"],"review_required")
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=save_bundle(self.bundle,Path(d)/"model.joblib")
            model=load_bundle(p)
            np.testing.assert_allclose(model_prob(self.bundle,validate_measurements(self.sample)),model_prob(model,validate_measurements(self.sample)))
    def test_chronological_forecasts(self):
        self.assertEqual(nation_yield("maize")["forecast_period"],2025)
        v=mandi_forecast(self.request["mandi"])
        self.assertEqual(v["status"],"historical_experiment")
        self.assertFalse(v["price_usable_for_profit"])
        self.assertGreater(v["chronological_test"]["rows"],0)
        self.assertEqual(mandi_forecast({**self.request["mandi"],"Market":"unknown"})["status"],"requires_data")
        self.assertEqual(mandi_forecast(self.request["mandi"],"guess")["status"],"invalid_input")
    def test_regional_context(self):
        self.assertIsNone(regional_history(self.request["region"])["season"])
        self.assertEqual(load_seasonal_apy(None,None,{"state":"Maharashtra","season":"Rabi"})["matching_model_labels"],["chickpea"])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"apy.csv"
            pd.DataFrame([{"State_Name":"TEST","District_Name":"TEST","Crop_Year":2000,"Season":"TEST","Crop":"TEST","Area":10}]).to_csv(p,index=False)
            result=load_seasonal_apy(p,"TEST FIXTURE ONLY",{"state":"TEST","district":"TEST","season":"TEST"})
            self.assertEqual(result["area_rankings"][0]["area_ha"],10)
    def test_disease_bundle(self):
        self.assertEqual(self.report["disease_model"]["train_images"],96)
        self.assertEqual(self.report["disease_model"]["test_images"],40)
        self.assertGreater(self.report["disease_model"]["accuracy"],.5)
    def test_weather_and_soil(self):
        self.assertFalse(parse_weather(WEATHER["response"])["auto_applied_to_model"])
        self.assertEqual(len(water_forecast(WEATHER,self.request["irrigation_scenario"])["days"]),7)
        self.assertEqual(read_shc(None)["status"],"requires_data")
        fixture={"source":"TEST ONLY","crop":"test","measurements":{"ph":{"value":6.5,"unit":"pH","status":"reported"}}}
        self.assertEqual(read_shc(fixture)["measurements"]["ph"]["lab_status"],"reported")
    def test_scenarios_and_faq(self):
        result=profitability({"area_hectares":1,"cost_inr_total":100,
            "yield_kg_per_ha":{"low":8,"base":10,"high":12},"price_inr_per_kg":{"low":8,"base":10,"high":12}})
        self.assertEqual(result["scenarios"]["base"]["net_inr"],0)
        for lang,q in [("hi","मिट्टी कार्ड"),("mr","माती आरोग्य"),("en","soil health")]:
            self.assertEqual(sourced_assistant({"language":lang,"question":q})["status"],"retrieved")
    def test_optional_training_fixtures(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            def csv_path(frame,name):
                p=d/name;frame.to_csv(p,index=False)
                Path(str(p)+".metadata.json").write_text(json.dumps({"source":"SYNTHETIC TEST ONLY","measurement_compatible":True}))
                return p
            rows=[{**self.sample,"N":40+i+j,"region":"TEST","season":"TEST","farm_id":str(i),
                   "label":("a","b")[j%2],"crop":"TEST","yield_kg_per_ha":100+i+j}
                  for i in range(10) for j in range(4)]
            f=pd.DataFrame(rows)
            rmod,rinfo=train_regional(csv_path(f,"region.csv")); self.assertEqual(rinfo["status"],"trained")
            self.assertEqual(regional_predict(rmod,self.sample,"unknown","TEST")["status"],"review_required")
            ymod,yinfo=train_yield(csv_path(f,"yield.csv")); self.assertEqual(yinfo["status"],"trained")
            self.assertEqual(yinfo["train_farms"]+yinfo["test_farms"],10)
            p=csv_path(pd.DataFrame({"date":pd.date_range("2025-01-01",periods=70).strftime("%Y-%m-%d"),
                 "market":"TEST","crop":"TEST","price_inr_per_kg":np.arange(70)+10}),"price.csv")
            forecast=market_forecast(p,{"market":"TEST","crop":"TEST"})
            self.assertEqual(forecast["forecast_date"],"2025-03-12")
            self.assertGreater(forecast["chronological_test"]["rows"],0)
            from PIL import Image
            rng=np.random.default_rng(42); image_rows=[]
            for i in range(10):
                for j in range(3):
                    a=rng.integers(0,256,size=(24,24,3),dtype=np.uint8)
                    im=d/f"test_{i}_{j}.png";Image.fromarray(a).save(im)
                    image_rows.append({"image_path":im.name,"label":("mock_a","mock_b")[j%2],"plant_id":str(i)})
            m,info=train_disease(csv_path(pd.DataFrame(image_rows),"images.csv"))
            self.assertEqual(info["status"],"trained")
            self.assertEqual(detect_disease(m,d/"test_0_0.png")["status"],"experimental_review_required")
    def test_request_isolation(self):
        request={**self.request,"explain":False,"coords":{"latitude":0,"longitude":0},"soil_health_card":"bad"}
        r=run_prediction(self.bundle,request)
        self.assertEqual(r["weather"]["mode"],"disabled")
        self.assertEqual(r["soil_health_card"]["status"],"invalid_data")
        self.assertEqual(r["crop_prediction"]["status"],"ok")
        json.loads(json_text(r))
    def test_cli_json_file_and_missing_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);p=save_bundle(self.bundle,d/"model.joblib")
            request={**self.request,"explain":False};input_file=d/"request.json";input_file.write_text(json.dumps(request))
            result_file=d/"result.json"
            cmd=[sys.executable,str(ROOT/"main.py"),"--input",str(input_file),"--artifact",str(p),"--output",str(result_file)]
            proc=subprocess.run(cmd,cwd=d,capture_output=True,text=True,check=True)
            self.assertEqual(json.loads(proc.stdout),json.loads(result_file.read_text()))
            missing=subprocess.run([sys.executable,str(ROOT/"main.py"),"--input",str(input_file),"--artifact",str(d/"missing")],cwd=d,capture_output=True,text=True)
            self.assertEqual(missing.returncode,2)
            self.assertEqual(json.loads(missing.stdout)["status"],"model_missing")
    def test_strict_json(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.json"
            for text in ('{"N":NaN}','{"N":1,"N":2}','[]'):
                p.write_text(text)
                with self.assertRaises(ValueError):read_object(p)

if __name__=="__main__": unittest.main()

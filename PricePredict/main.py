"""Print actual measured results or interactively predict a new property."""
import argparse
import json
from src.load_data import REPORTS,MODELS,NUMERIC,CATEGORIES,FEATURES
from src.predict import restore,predict

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict",action="store_true",help="Prompt for property features")
    args=parser.parse_args()
    path=REPORTS/"run_summary.json"
    if not path.exists(): raise SystemExit("Run python train.py first.")
    run=json.loads(path.read_text())
    best=run["best_regressor"]; cls=run["best_band_classifier"]
    print("PricePredict | Housing-price estimate in source units")
    print("Splits:",run["split_counts"],"| Selected regressor:",best)
    for k,d in run["regression_models"].items():
        m=d["test"]
        print(f"{k:24} MAE={m['mae']:12,.0f} RMSE={m['rmse']:12,.0f} R²={m['r2']:.4f}")
    c=run["band_models"][cls]["test"]
    print(f"Selected band classifier: {cls}, test accuracy={c['accuracy']:.2%}, macro AUC={c['roc_auc_macro_ovr']:.4f}")
    if args.predict:
        row={}
        for k in NUMERIC: row[k]=input(k+" (source units for area): ")
        for k,options in CATEGORIES.items(): row[k]=input(f"{k} ({'/'.join(options)}): ")
        print(f"Estimated recorded price: {predict(restore(),row):,.0f} source units")
        print("Educational estimate only; not a property valuation.")
if __name__=="__main__":
    try: main()
    except (ValueError,OSError,EOFError,KeyboardInterrupt) as e: raise SystemExit(f"Cannot continue: {e or 'input cancelled'}")

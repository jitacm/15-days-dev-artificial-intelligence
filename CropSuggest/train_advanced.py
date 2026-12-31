"""Train the advanced JSON model bundle, saving only trusted local artifacts."""
import argparse
from src.advanced.service import train_all, DEFAULT_ARTIFACT, DEFAULT_METRICS
from src.advanced.crop_model import save_bundle
from src.advanced.utils import emit, write_json

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["quick","full"],default="quick",
                        help="quick uses the notebook-selected configuration; full repeats CV/tuning")
    parser.add_argument("--xgboost",action="store_true",help="optional XGBoost comparison only")
    parser.add_argument("--artifact",default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--metrics",default=str(DEFAULT_METRICS))
    args=parser.parse_args(argv)
    bundle,report=train_all(args.mode,args.xgboost)
    artifact=save_bundle(bundle,args.artifact)
    write_json(args.metrics,report)
    emit({"status":"trained","artifact":str(artifact),"metrics":args.metrics,"mode":args.mode,
          "crop_accuracy":report["crop_model"]["metrics"]["selected_calibrated"]["accuracy"],
          "disease_accuracy":report["disease_model"]["accuracy"],
          "scope":"Retrospective/experimental, not field validation."})
    return 0

if __name__=="__main__":
    raise SystemExit(main())

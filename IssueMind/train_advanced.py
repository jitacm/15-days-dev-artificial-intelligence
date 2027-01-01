"""Train and evaluate IssueMind offline; output JSON."""
import argparse
from src.advanced.training import train,save_bundle,ARTIFACT,METRICS
from src.advanced.data import DEFAULT_DATA,write_json,emit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",default=str(DEFAULT_DATA))
    p.add_argument("--artifact",default=str(ARTIFACT))
    p.add_argument("--metrics",default=str(METRICS))
    args=p.parse_args()
    try:
        b,r=train(args.data_dir)
        save_bundle(b,args.artifact);write_json(args.metrics,r)
        emit({"status":"trained","artifact":args.artifact,"metrics":args.metrics,"selected_method":b["method"],
              "test_ranking":r["test"][b["method"]]["ranking"],"test_pair_metrics":r["test"][b["method"]]["all_candidate_pairs"],
              "triage_accuracy":r["triage"]["accuracy"],"limitations":r["limitations"]})
        return 0
    except (ValueError,KeyError,TypeError,OSError) as e:
        emit({"status":"error","message":str(e)});return 2

if __name__=="__main__": raise SystemExit(main())

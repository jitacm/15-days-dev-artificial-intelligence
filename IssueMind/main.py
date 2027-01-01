"""IssueMind JSON-only duplicate review and triage."""
import argparse
from pathlib import Path
import pickle
from src.advanced.data import DEFAULT_DATA,ROOT,read_json,write_json,emit,load_corpus
from src.advanced.training import ARTIFACT,train,save_bundle,load_bundle
from src.advanced.service import Analyzer

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",default=str(ROOT/"examples/request.json"))
    p.add_argument("--output")
    p.add_argument("--corpus",default=str(DEFAULT_DATA/"issues.csv"))
    p.add_argument("--artifact",default=str(ARTIFACT))
    p.add_argument("--train-if-missing",action="store_true")
    p.add_argument("--semantic-model",help="Optional trusted local SentenceTransformer checkpoint directory")
    args=p.parse_args()
    try:
        if not Path(args.artifact).is_file():
            if not args.train_if_missing: raise ValueError("Model missing. Run python train_advanced.py or use --train-if-missing.")
            bundle,_=train();save_bundle(bundle,args.artifact)
        else:bundle=load_bundle(args.artifact)
        result=Analyzer(bundle,load_corpus(args.corpus),args.semantic_model).run(read_json(args.input))
        if args.output:write_json(args.output,result)
        emit(result)
        return 2 if result["status"] in ("invalid_input","partial_error") else 0
    except (ValueError,TypeError,KeyError,OSError,EOFError,pickle.UnpicklingError) as exc:
        result={"status":"error","message":str(exc)}
        if args.output:
            try:write_json(args.output,result)
            except OSError:pass
        emit(result);return 2
if __name__=="__main__":raise SystemExit(main())

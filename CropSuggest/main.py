"""CropSuggest JSON-only prediction entry point. No user interface or interactive prompts."""
import argparse
from pathlib import Path
from src.advanced.service import DEFAULT_ARTIFACT, DEFAULT_REQUEST, run_prediction, train_all
from src.advanced.crop_model import load_bundle, save_bundle
from src.advanced.utils import read_object, write_json, emit

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",default=str(DEFAULT_REQUEST),help="JSON request path")
    parser.add_argument("--artifact",default=str(DEFAULT_ARTIFACT),help="trusted local trained joblib bundle")
    parser.add_argument("--output",help="optional JSON output path; stdout always contains JSON")
    parser.add_argument("--train-if-missing",action="store_true",help="train quick model once if artifact does not exist")
    args=parser.parse_args(argv)
    try:
        path=Path(args.input).resolve()
        request=read_object(path)
        artifact=Path(args.artifact)
        if not artifact.is_file():
            if not args.train_if_missing:
                result={"status":"model_missing","message":"Run python train_advanced.py first, or add --train-if-missing."}
                if args.output:write_json(args.output,result)
                emit(result)
                return 2
            bundle,_=train_all()
            save_bundle(bundle,artifact)
        else:
            bundle=load_bundle(artifact)
        result=run_prediction(bundle,request,path.parent)
        if args.output:write_json(args.output,result)
        emit(result)
        return 2 if result.get("status")=="invalid_input" else 0
    except (ValueError,KeyError,TypeError,OSError,EOFError) as exc:
        result={"status":"error","message":str(exc)}
        # Stdout remains JSON even when the requested output cannot be written.
        if args.output:
            try:write_json(args.output,result)
            except OSError:pass
        emit(result)
        return 2

if __name__=="__main__":
    raise SystemExit(main())

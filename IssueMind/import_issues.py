"""Convert an authorized local GitHub issue-export JSON file to IssueMind corpus JSON."""
import argparse
from src.advanced.data import read_json,write_json,emit,import_github
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True);p.add_argument("--output",required=True)
    p.add_argument("--repository",help="owner/repo when omitted in export")
    a=p.parse_args()
    try:
        rows=import_github(read_json(a.input),a.repository)
        write_json(a.output,rows)
        emit({"status":"imported","records":len(rows),"output":a.output,"note":"No automatic duplicate or category labels; use human-reviewed annotations for training."})
        return 0
    except (ValueError,TypeError,KeyError,OSError) as exc:
        emit({"status":"error","message":str(exc)});return 2
if __name__=="__main__":raise SystemExit(main())

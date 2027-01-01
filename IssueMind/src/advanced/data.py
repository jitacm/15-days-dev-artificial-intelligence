"""Strict local dataset loading and import of user-provided issue exports."""
from pathlib import Path
import hashlib
import json
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data/raw"
COLS = ["issue_id", "repository", "title", "description", "category", "status", "created_at", "duplicate_group"]

def read_json(path):
    def bad(v): raise ValueError("Nonfinite JSON constant: " + v)
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=bad)

def write_json(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def emit(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))

def frame_from_records(records):
    if not isinstance(records, list) or not records:
        raise ValueError("Issue corpus must be a non-empty array of records")
    if not all(isinstance(r, dict) for r in records): raise ValueError("Each record must be an object")
    f = pd.DataFrame(records).fillna("")
    for c in COLS:
        if c not in f:
            if c in ("issue_id", "repository", "title"): raise ValueError("Required issue column: " + c)
            f[c] = ""
    f = f[COLS].copy()
    for c in COLS: f[c] = f[c].map(lambda x: str(x).strip())
    if f.issue_id.eq("").any() or not f.issue_id.is_unique: raise ValueError("Issue IDs must be nonempty and unique")
    if f.repository.eq("").any() or not (f.title + " " + f.description).str.contains(r"\w",regex=True).all():
        raise ValueError("Each issue needs a repository and visible text")
    f["status"] = f.status.str.casefold().replace("", "unknown")
    if not f.status.isin(["open","closed","unknown"]).all(): raise ValueError("Status must be open, closed or unknown")
    return f.set_index("issue_id", drop=False)

def load_corpus(path=DEFAULT_DATA/"issues.csv"):
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return frame_from_records(pd.read_csv(p, dtype=str, keep_default_na=False).to_dict("records"))
    if p.suffix.lower() == ".json":
        return frame_from_records(read_json(p))
    raise ValueError("Corpus must be CSV or JSON")

def load_training(data_dir=DEFAULT_DATA):
    p=Path(data_dir); f=load_corpus(p/"issues.csv")
    pairs=pd.read_csv(p/"duplicate_pairs.csv",dtype=str,keep_default_na=False)
    if set(pairs.columns)!={"issue_a","issue_b","is_duplicate"} or pairs.empty:
        raise ValueError("Expected issue_a, issue_b, is_duplicate")
    if not pairs.is_duplicate.isin(["0","1"]).all() or pairs.duplicated(["issue_a","issue_b"]).any():
        raise ValueError("Pairs must have unique directed IDs and binary labels")
    if (set(pairs.issue_a)|set(pairs.issue_b))-set(f.index) or set(pairs.issue_a)&set(pairs.issue_b):
        raise ValueError("Unknown IDs or overlapping directed query/candidate sets")
    pairs["is_duplicate"]=pairs.is_duplicate.astype(int)
    for row in pairs.itertuples():
        a,b=f.loc[row.issue_a],f.loc[row.issue_b]
        if a.repository!=b.repository:
            raise ValueError("Training protocol requires within-repository annotations")
        expected=int(bool(a.duplicate_group) and a.duplicate_group==b.duplicate_group)
        if row.is_duplicate!=expected:
            raise ValueError("Pair/group disagreement; group labels must be complete for annotated evaluation")
    if f[f.duplicate_group!=""].groupby("duplicate_group").repository.nunique().max()>1:
        raise ValueError("Duplicate group IDs must be repository-specific")
    if f.category.eq("").any(): raise ValueError("Training category labels required")
    return f,pairs

def fingerprint(data_dir=DEFAULT_DATA):
    p=Path(data_dir)
    return {k:hashlib.sha256((p/k).read_bytes()).hexdigest() for k in ["issues.csv","duplicate_pairs.csv"]}

def import_github(records, repository=None):
    """Map a locally exported GitHub REST or gh issue list; no network, no inferred labels."""
    if not isinstance(records,list): raise ValueError("GitHub export must be an array")
    rows=[]
    for r in records:
        if not isinstance(r,dict): raise ValueError("Each GitHub issue must be an object")
        if "pull_request" in r: continue
        repo=repository
        if not repo and isinstance(r.get("repository_url"),str):
            m=re.search(r"/repos/([^/]+/[^/]+)/?$",r["repository_url"])
            if m: repo=m.group(1)
        if not repo and isinstance(r.get("url"),str):
            m=re.search(r"github\.com/([^/]+/[^/]+)/issues/\d+/?$",r["url"])
            if m: repo=m.group(1)
        n=r.get("number")
        if not repo or not isinstance(n,int) or isinstance(n,bool) or n<1 or not isinstance(r.get("title"),str):
            raise ValueError("Each issue needs an integer number, title and repository (or --repository)")
        rows.append({"issue_id":f"{repo}#{n}","repository":repo,"title":r["title"],
                     "description":r.get("body") or "", "status":str(r.get("state","")).lower(),
                     "created_at":r.get("created_at") or r.get("createdAt") or "",
                     "category":"","duplicate_group":""})
    return frame_from_records(rows).reset_index(drop=True).to_dict("records")

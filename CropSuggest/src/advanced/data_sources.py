"""Load exact bundled observations and verify their manifest. No network at import."""
from pathlib import Path
import hashlib
import json
import pandas as pd
from ..load_data import DATA, FEATURES, TARGET, load_data
ROOT = Path(__file__).resolve().parents[2]
PUBLIC_ROOT = ROOT / "data" / "public"
MANIFEST = json.loads((PUBLIC_ROOT / "manifest.json").read_text(encoding="utf-8"))
DATA_SHA256 = MANIFEST["original_dataset_sha256"]
PUBLIC_SHA256 = MANIFEST["public_snapshot_sha256"]

def checked_json(name):
    path = PUBLIC_ROOT / name
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != MANIFEST["public_files"][name]:
        raise ValueError(f"Public data checksum mismatch: {name}")
    return json.loads(content)

def original_frame():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Original dataset checksum mismatch")
    f = load_data()
    if len(f) != 2200 or f[FEATURES + [TARGET]].isna().any().any() or f.duplicated().any():
        raise ValueError("Original dataset integrity check failed")
    return f

YIELD = pd.DataFrame(checked_json("national_yield.json"))
DISTRICT = pd.DataFrame(checked_json("district.json"))
MARKET = pd.DataFrame(checked_json("markets.json"))
LEAF = pd.DataFrame(checked_json("disease.json"))
WEATHER = checked_json("weather.json")
SOURCES = checked_json("sources.json")

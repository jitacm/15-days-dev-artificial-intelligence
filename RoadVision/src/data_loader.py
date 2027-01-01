"""Data contract and leakage checks for the 12-class GTSRB experiment."""
from pathlib import Path
import json
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LABELS = json.loads((DATA / "class_names.json").read_text())
NAMES = list(LABELS.values())
IDS = list(LABELS)
CLASSES = np.arange(len(NAMES))
FILE = DATA / "frames.npz"
MODELS = ROOT / "models"
MODEL = MODELS / "best_model.joblib"
REPORTS = ROOT / "reports"
SPLITS = ["Train", "Validation", "Official test"]
SEED = 42

def encode(label):
    return IDS.index(str(int(label)))

def validate(x, y, split, group, image_id):
    n = len(y)
    if x.shape != (n, 32, 32, 3) or x.dtype != np.uint8:
        raise ValueError("Invalid RGB image tensor")
    if any(a.shape != (n,) for a in (y, split, group, image_id)):
        raise ValueError("Cache metadata length mismatch")
    if not np.issubdtype(y.dtype, np.integer) or not np.issubdtype(split.dtype, np.integer):
        raise ValueError("Target and split arrays must be integer")
    if set(np.unique(split)) != {0, 1, 2} or any(set(y[split == i]) != set(CLASSES) for i in range(3)):
        raise ValueError("Every split must contain all 12 classes")
    if len(set(image_id)) != n:
        raise ValueError("Duplicate image IDs")
    groups = [set(group[split == i]) for i in range(3)]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i+1, 3)):
        raise ValueError("Data leakage: a group occurs in multiple splits")

def load_full(path=FILE):
    if not Path(path).is_file():
        raise FileNotFoundError("Run python prepare_data.py to generate data/frames.npz")
    with np.load(path, allow_pickle=False) as a:
        if not {"x","y","split","group","image_id"}.issubset(a.files):
            raise ValueError("Old data cache: please regenerate with python prepare_data.py")
        values = tuple(a[k] for k in ("x","y","split","group","image_id"))
    validate(*values)
    return values

def load(path=FILE):
    return load_full(path)[:3]

def fingerprint(path=FILE):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

"""Download official images; keep physical training-sign tracks together."""
from zipfile import ZipFile
from urllib.request import urlretrieve
from io import BytesIO
from pathlib import Path
import csv
import random
import numpy as np
from src.data_loader import DATA, LABELS, FILE, SEED, encode, validate, fingerprint
from src.preprocessing import read, resize

URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"

def archive(part):
    path = DATA / "raw" / f"GTSRB_Final_{part}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        print(f"Downloading {path.name}", flush=True)
        urlretrieve(URL + path.name, tmp)
        with ZipFile(tmp) as z:
            if z.testzip():
                raise ValueError(f"Corrupt archive: {tmp}")
        tmp.replace(path)
    return ZipFile(path)

def prepare():
    rng = random.Random(SEED)
    frames = []
    def add(z, path, label, split, group, image_id):
        frames.append((resize(read(BytesIO(z.read(path)))), encode(label), split, group, image_id))
    with archive("Training_Images") as z:
        for label in LABELS:
            paths = sorted(p for p in z.namelist() if p.lower().endswith(".ppm") and Path(p).parent.name == label.zfill(5))
            groups = sorted({Path(p).stem.split("_")[0] for p in paths})
            if len(groups) < 2:
                raise ValueError(f"Not enough independent training groups for class {label}")
            rng.shuffle(groups)
            valid = set(groups[:max(1, min(len(groups)-1, round(len(groups)*0.2)))])
            for p in paths:
                track = Path(p).stem.split("_")[0]
                add(z, p, label, int(track in valid), f"train:{label}:{track}", f"train:{label}:{Path(p).name}")
            print(f"Class {label}: {len(paths)} training-source frames", flush=True)
    with archive("Test_GT") as z:
        name = next(p for p in z.namelist() if p.lower().endswith(".csv"))
        rows = csv.DictReader(z.read(name).decode("utf-8-sig").splitlines(), delimiter=";")
        labels = {row["Filename"]: str(int(row["ClassId"])) for row in rows}
    with archive("Test_Images") as z:
        for p in sorted(z.namelist()):
            if p.lower().endswith(".ppm"):
                name = Path(p).name
                label = labels[name]
                if label in LABELS:
                    add(z, p, label, 2, f"official-test:{name}", f"test:{name}")
    x,y,s,g,i = map(np.asarray, zip(*frames))
    validate(x,y,s,g,i)
    np.savez_compressed(FILE,x=x,y=y,split=s,group=g,image_id=i)
    print("Split counts:", np.bincount(s), "SHA256:", fingerprint(), flush=True)
    return FILE

if __name__ == "__main__":
    prepare()

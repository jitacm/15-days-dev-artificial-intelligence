import json
import numpy as np
import pandas as pd
import pytest
from src.data_loader import FILE, REPORTS, MODELS, IDS, load_full
from src.prediction import restore
from src.evaluation import aligned_proba

def test_shipped_pipelines_reproduce_real_predictions():
    if not FILE.exists() or not (REPORTS/"run_summary.json").exists():
        pytest.skip("Official cache and trained artifacts required")
    x,y,s,g,ids=load_full()
    chosen=np.flatnonzero(s==2)[::100]
    summary=json.loads((REPORTS/"run_summary.json").read_text())
    for k in summary["models"]:
        clf=restore(MODELS/f"{k}.joblib")
        proba=aligned_proba(clf,x[chosen])
        saved=pd.read_csv(REPORTS/f"{k}_test_predictions.csv",float_precision="round_trip").set_index("image_id").loc[ids[chosen],[f"prob_gtsrb_{i}" for i in IDS]].to_numpy()
        np.testing.assert_allclose(proba,saved,atol=1e-5,rtol=1e-5)

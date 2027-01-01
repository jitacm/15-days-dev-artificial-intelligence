import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from src.data_loader import LABELS, CLASSES, MODEL, encode
from src.features import SignFeatures
from src.prediction import scores, restore

def test_mapping():
    assert LABELS["14"]=="Stop"
    assert [encode(k) for k in LABELS]==list(CLASSES)

def test_feature_batch_is_deterministic():
    rng=np.random.default_rng(42)
    a=rng.integers(0,256,(3,32,32,3),dtype=np.uint8)
    f=SignFeatures().fit(a)
    assert f.transform(a).shape==(3,516)
    np.testing.assert_allclose(f.transform(a)[0],f.transform(a[:1])[0],atol=1e-6)

def test_output():
    x=np.zeros((12,32,32,3),dtype=np.uint8)
    pipe=Pipeline([("features",SignFeatures()),("classifier",DummyClassifier(strategy="prior"))]).fit(x,CLASSES)
    p=scores(pipe,x[0])
    assert p.shape==(12,) and np.isclose(p.sum(),1)

def test_shipped_model():
    if MODEL.exists():
        p=scores(restore(),np.zeros((32,32,3),dtype=np.uint8))
        assert p.shape==(12,) and np.isclose(p.sum(),1) and np.isfinite(p).all()

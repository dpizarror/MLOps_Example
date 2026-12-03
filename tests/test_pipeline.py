import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from train import passes_quality_gate

ROOT = Path(__file__).resolve().parent.parent


# --- Test 1: la configuración es válida ---
def test_config_has_required_keys():
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert config["data"]["target"] == "renewed"
    assert 0 < config["data"]["test_size"] < 1
    assert 0 < config["evaluation"]["minimum_roc_auc"] <= 1


# --- Test 2: el quality gate decide bien ---
def test_quality_gate_accepts_and_rejects():
    assert passes_quality_gate(0.75, 0.70) is True
    assert passes_quality_gate(0.70, 0.70) is True    # borde: igual pasa
    assert passes_quality_gate(0.6735, 0.70) is False  # tu caso real


# --- Test 3: un modelo entrena y predice con datos sintéticos ---
def test_model_trains_on_synthetic_data():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    y = (X["a"] + rng.normal(scale=0.5, size=200) > 0).astype(int)

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    proba = model.predict_proba(X)[:, 1]

    assert proba.shape == (200,)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert roc_auc_score(y, proba) > 0.9  # datos fáciles, debe aprender
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.features import FEATURE_COLS, extract_terrain_features

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def predict_rf_risk(
    z: np.ndarray,
    slope_deg: np.ndarray,
    hill: np.ndarray,
    acc: np.ndarray,
    sinks: np.ndarray,
    cell_m: float,
    fallback_score: np.ndarray,
    fallback_risk: np.ndarray,
    model_dir: Path = MODEL_DIR,
) -> dict:
    """Run Random Forest risk classification & score regression with deterministic fallback."""
    clf_path = model_dir / "rf_risk_clf.joblib"
    reg_path = model_dir / "rf_score_reg.joblib"
    metrics_path = model_dir / "rf_metrics.json"

    if not (clf_path.exists() and reg_path.exists()):
        return {
            "used_rf": False,
            "risk": fallback_risk,
            "score": fallback_score,
            "high_prob": np.where(fallback_risk == "High", 1.0, 0.0),
            "importances": {},
            "metrics": {},
        }

    clf = joblib.load(clf_path)
    reg = joblib.load(reg_path)
    X = extract_terrain_features(z, slope_deg, hill, acc, sinks, cell_m)

    pred_risk = np.asarray(clf.predict(X), dtype=str).reshape(z.shape)
    pred_score = np.clip(np.asarray(reg.predict(X), dtype=float) / 100.0, 0.0, 1.0).reshape(z.shape)

    classes = list(clf.classes_)
    proba = clf.predict_proba(X)
    high_idx = classes.index("High") if "High" in classes else None
    high_prob = proba[:, high_idx].reshape(z.shape) if high_idx is not None else np.zeros(z.shape)

    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    importances = dict(zip(FEATURE_COLS, clf.feature_importances_))

    return {
        "used_rf": True,
        "risk": pred_risk,
        "score": pred_score,
        "high_prob": high_prob,
        "importances": importances,
        "metrics": metrics,
    }
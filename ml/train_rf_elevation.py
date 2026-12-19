import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import train_test_split

from ml.features import FEATURE_COLS, extract_terrain_features


def _make_synthetic_dem(rng: np.random.Generator, n: int = 31) -> np.ndarray:
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    base = rng.uniform(50, 900)
    z = base + rng.uniform(-60, 60) * X + rng.uniform(-60, 60) * Y
    for _ in range(rng.integers(1, 4)):
        cx, cy = rng.uniform(-0.8, 0.8, size=2)
        amp = rng.uniform(-120, 150)
        rad = rng.uniform(0.05, 0.25)
        z += amp * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / rad)
    river_phase = rng.uniform(0, np.pi)
    z -= rng.uniform(10, 40) * np.exp(-((Y - 0.3 * np.sin(2.5 * X + river_phase)) ** 2) / 0.03)
    z += rng.normal(0, rng.uniform(0.3, 2.0), z.shape)
    return z


def _d8_acc_and_sinks(z: np.ndarray, cell_m: float):
    rows, cols = z.shape
    acc = np.ones_like(z, dtype=float)
    sinks = np.zeros(z.shape, dtype=bool)
    for idx in np.argsort(-z, axis=None):
        r, c = divmod(int(idx), cols)
        best, br, bc = 0.0, -1, -1
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols:
                    dist = cell_m * (1.4142 if dr and dc else 1.0)
                    drop = (z[r, c] - z[rr, cc]) / dist
                    if drop > best:
                        best, br, bc = drop, rr, cc
        if br < 0:
            if 0 < r < rows - 1 and 0 < c < cols - 1:
                sinks[r, c] = True
        else:
            acc[br, bc] += acc[r, c]
    return acc, sinks


def generate_training_table(n_grids: int = 80, n: int = 25, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dfs = []
    y_scores = []
    y_classes = []

    for _ in range(n_grids):
        cell_m = float(rng.choice([90.0, 150.0, 250.0, 320.0]))
        z = _make_synthetic_dem(rng, n=n)
        gy, gx = np.gradient(z, cell_m)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        aspect = np.arctan2(-gx, -gy)
        hill = np.clip(np.cos(np.radians(45)) * np.cos(np.radians(slope)) + np.sin(np.radians(45)) * np.sin(np.radians(slope)) * np.cos(np.radians(315) - aspect), 0, 1)
        acc, sinks = _d8_acc_and_sinks(z, cell_m)

        feat = extract_terrain_features(z, slope, hill, acc, sinks, cell_m)
        rank = z.ravel().argsort().argsort() / max(z.size - 1, 1)
        lowness = 1.0 - rank
        flatness = np.clip(1.0 - slope.ravel() / 6.0, 0.0, 1.0)
        acc_n = np.log(np.maximum(acc.ravel(), 1.0)) / max(np.log(acc.max()), 1e-9)
        score = np.clip((0.45 * lowness + 0.25 * flatness + 0.30 * acc_n) * 100.0, 0.0, 100.0)
        risk = np.where(sinks.ravel() | (score >= 65.0), "High", np.where(score >= 50.0, "Medium", "Low"))

        dfs.append(feat)
        y_scores.append(score)
        y_classes.append(risk)

    X = pd.concat(dfs, ignore_index=True)
    return X, np.concatenate(y_scores), np.concatenate(y_classes)


def main():
    parser = argparse.ArgumentParser(description="Train Random Forest models for Feature 2.")
    parser.add_argument("--csv", type=str, default=None, help="Optional labeled CSV with FEATURE_COLS + risk_label + score")
    parser.add_argument("--out-dir", type=str, default="models", help="Output directory for artifacts")
    parser.add_argument("--n-estimators", type=int, default=200)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.csv:
        df = pd.read_csv(args.csv)
        X = df[FEATURE_COLS]
        y_cls = df["risk_label"].astype(str)
        y_reg = df["score"].astype(float) if "score" in df.columns else y_cls.map({"Low": 25.0, "Medium": 57.0, "High": 82.0}).fillna(40.0)
    else:
        X, y_reg, y_cls = generate_training_table()

    X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te = train_test_split(
        X, y_cls, y_reg, test_size=0.2, random_state=42, stratify=y_cls
    )

    clf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=16,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    reg = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=16,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=42,
    )

    clf.fit(X_tr, yc_tr)
    reg.fit(X_tr, yr_tr)

    pred_c = clf.predict(X_te)
    pred_r = reg.predict(X_te)

    metrics = {
        "clf_accuracy": round(float(accuracy_score(yc_te, pred_c)), 4),
        "clf_macro_f1": round(float(f1_score(yc_te, pred_c, average="macro")), 4),
        "reg_r2": round(float(r2_score(yr_te, pred_r)), 4),
        "feature_importances": {
            col: round(float(imp), 4)
            for col, imp in sorted(zip(FEATURE_COLS, clf.feature_importances_), key=lambda x: -x[1])
        },
    }

    joblib.dump(clf, out_dir / "rf_risk_clf.joblib")
    joblib.dump(reg, out_dir / "rf_score_reg.joblib")
    (out_dir / "rf_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
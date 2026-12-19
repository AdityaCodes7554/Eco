import numpy as np
import pandas as pd

FEATURE_COLS = [
    "elev",
    "rel_elev_mean",
    "rel_elev_center",
    "slope_deg",
    "aspect_sin",
    "aspect_cos",
    "hillshade",
    "local_relief",
    "neigh_elev_std",
    "log_flow_acc",
    "flow_cells",
    "dist_center_norm",
    "sink_flag",
]


def _smooth_3x3(arr: np.ndarray) -> np.ndarray:
    r, c = arr.shape
    p = np.pad(arr, 1, mode="edge")
    return sum(p[i : i + r, j : j + c] for i in range(3) for j in range(3)) / 9.0


def extract_terrain_features(
    z: np.ndarray,
    slope_deg: np.ndarray,
    hill: np.ndarray,
    acc: np.ndarray,
    sinks: np.ndarray,
    cell_m: float,
) -> pd.DataFrame:
    """Build per-cell terrain & hydrological features for Random Forest."""
    z = np.asarray(z, dtype=float)
    rows, cols = z.shape
    gy, gx = np.gradient(z, cell_m)
    aspect = np.arctan2(-gx, -gy)

    smooth_z = _smooth_3x3(z)
    local_relief = z - smooth_z

    p = np.pad(z, 1, mode="edge")
    patches = np.stack([p[i : i + rows, j : j + cols] for i in range(3) for j in range(3)], axis=0)
    neigh_std = patches.std(axis=0)

    cy, cx = rows // 2, cols // 2
    yy, xx = np.mgrid[0:rows, 0:cols]
    dist_center = np.hypot(yy - cy, xx - cx)
    dist_norm = dist_center / max(dist_center.max(), 1e-9)

    log_acc = np.log1p(np.maximum(acc, 0.0))
    rel_mean = z - float(np.mean(z))
    rel_center = z - float(z[cy, cx])

    return pd.DataFrame(
        {
            "elev": z.ravel(),
            "rel_elev_mean": rel_mean.ravel(),
            "rel_elev_center": rel_center.ravel(),
            "slope_deg": np.asarray(slope_deg, dtype=float).ravel(),
            "aspect_sin": np.sin(aspect).ravel(),
            "aspect_cos": np.cos(aspect).ravel(),
            "hillshade": np.asarray(hill, dtype=float).ravel(),
            "local_relief": local_relief.ravel(),
            "neigh_elev_std": neigh_std.ravel(),
            "log_flow_acc": log_acc.ravel(),
            "flow_cells": np.asarray(acc, dtype=float).ravel(),
            "dist_center_norm": dist_norm.ravel(),
            "sink_flag": np.asarray(sinks, dtype=float).ravel(),
        }
    )[FEATURE_COLS]
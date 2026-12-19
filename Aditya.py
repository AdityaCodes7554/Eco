"""Rainfall & Terrain Analysis - SINGLE-FILE version: features 1-8 (complete pipeline).
Run with:  streamlit run Aditya_v2.py
Needs:     pip install streamlit requests pandas numpy plotly pydeck scikit-learn joblib
Theme:     Add .streamlit/config.toml next to this file for the dark GIS palette.
"""
import json
import math
import os
import re
import smtplib
import ssl
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from ml.rf_elevation import predict_rf_risk

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import requests
import streamlit as st

try:
    from ai.elevation_ai import predict_elevation_risk as _predict_elevation_risk
except Exception:
    _predict_elevation_risk = None

# ======================= Step 1: location lookup =======================
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"


def search_locations(query: str, max_results: int = 5) -> list[dict]:
    """Return matching places as dicts: name, region, country, latitude, longitude.

    Returns an empty list if nothing matches. Raises RuntimeError on network/API failure.
    """
    query = query.strip()
    if len(query) < 2:
        return []
    try:
        resp = requests.get(
            GEOCODING_URL,
            params={"name": query, "count": max_results, "language": "en", "format": "json"},
            timeout=10,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach the location service: {exc}") from exc

    results = resp.json().get("results", [])
    return [
        {
            "name": r.get("name", ""),
            "region": r.get("admin1", ""),
            "country": r.get("country", ""),
            "latitude": r["latitude"],
            "longitude": r["longitude"],
        }
        for r in results
    ]


def label(place: dict) -> str:
    """Human-readable label, e.g. 'Pune, Maharashtra, India'."""
    parts = [place["name"], place["region"], place["country"]]
    return ", ".join(p for p in parts if p)


# ======================= Step 2: fetch forecast ========================
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


class ForecastError(Exception):
    """Raised when the forecast cannot be fetched or is unusable."""


def fetch_forecast(latitude: float, longitude: float, days: int = 3) -> dict:
    """Fetch hourly precipitation (mm) and precipitation probability (%).

    Returns a dict:
        hourly   -> {"time": [...], "precipitation": [...], "precipitation_probability": [...]}
        timezone -> timezone name of the location, e.g. "Asia/Kolkata"
        fetched_at -> UTC time (ISO text) when the data was downloaded
    Raises ForecastError with a user-friendly message on any problem.
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": "precipitation,precipitation_probability",
        "forecast_days": days,
        "timezone": "auto",
    }
    try:
        resp = requests.get(FORECAST_URL, params=params, timeout=15)
    except requests.Timeout as exc:
        raise ForecastError("The weather service took too long to respond. Please try again.") from exc
    except requests.RequestException as exc:
        raise ForecastError("Could not connect to the weather service. Check your internet.") from exc

    if resp.status_code == 429:
        raise ForecastError("Too many requests to the weather service. Wait a minute and retry.")
    if resp.status_code != 200:
        raise ForecastError(f"Weather service returned an error (code {resp.status_code}).")

    try:
        data = resp.json()
    except ValueError as exc:
        raise ForecastError("Weather service sent an unreadable response.") from exc

    hourly = data.get("hourly")
    if not hourly or "time" not in hourly or "precipitation" not in hourly:
        raise ForecastError("Forecast data has no rainfall information for this location.")

    return {
        "hourly": hourly,
        "timezone": data.get("timezone", "UTC"),
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


# ======================= Step 3: process data ==========================
class ProcessingError(Exception):
    """Raised when the forecast data is unusable."""


def build_dataframe(forecast: dict) -> pd.DataFrame:
    """Turn the raw forecast into a table: time, rain_mm, rain_prob_pct."""
    hourly = forecast.get("hourly", {})
    times = hourly.get("time", [])
    rain = hourly.get("precipitation", [])
    prob = hourly.get("precipitation_probability") or [None] * len(times)

    if not times or len(times) != len(rain) or len(times) != len(prob):
        raise ProcessingError("Forecast data is incomplete or its columns do not match.")

    df = pd.DataFrame({
        "time": pd.to_datetime(times, errors="coerce"),
        "rain_mm": pd.to_numeric(pd.Series(rain), errors="coerce"),
        "rain_prob_pct": pd.to_numeric(pd.Series(prob), errors="coerce"),
    })

    df = df.dropna(subset=["time"]).reset_index(drop=True)
    if df.empty:
        raise ProcessingError("No valid forecast times were found.")

    df.loc[df["rain_mm"] < 0, "rain_mm"] = float("nan")
    df.attrs["missing_hours"] = int(df["rain_mm"].isna().sum())
    df["rain_mm"] = df["rain_mm"].fillna(0.0).round(2)
    return df


def summarize(df: pd.DataFrame) -> dict:
    """Totals the later steps need."""
    peak = df.loc[df["rain_mm"].idxmax()]
    daily = (
        df.groupby(df["time"].dt.date)["rain_mm"].sum().round(2)
        .rename_axis("date").reset_index(name="rain_mm")
    )
    return {
        "total_mm": round(float(df["rain_mm"].sum()), 2),
        "max_hourly_mm": round(float(peak["rain_mm"]), 2),
        "peak_time": peak["time"],
        "rainy_hours": int((df["rain_mm"] > 0).sum()),
        "max_daily_mm": round(float(daily["rain_mm"].max()), 2),
        "daily": daily,
        "missing_hours": df.attrs.get("missing_hours", 0),
    }


# ======================= Step 4: assess rainfall =======================
NO_LIGHT = "No / Light"
MODERATE = "Moderate"
HEAVY = "Heavy"

DEFAULT_THRESHOLDS = {"moderate_min_mm": 15.6, "heavy_min_mm": 64.5}


class ThresholdError(ValueError):
    """Raised when the configured thresholds do not make sense."""


def validate_thresholds(t: dict) -> None:
    if t["moderate_min_mm"] <= 0:
        raise ThresholdError("The moderate limit must be greater than 0 mm.")
    if t["heavy_min_mm"] <= t["moderate_min_mm"]:
        raise ThresholdError("The heavy limit must be higher than the moderate limit.")


def classify(rain_mm: float, t: dict = DEFAULT_THRESHOLDS) -> str:
    """Category for one daily rainfall total in mm."""
    if rain_mm >= t["heavy_min_mm"]:
        return HEAVY
    if rain_mm >= t["moderate_min_mm"]:
        return MODERATE
    return NO_LIGHT


def assess(summary: dict, t: dict = DEFAULT_THRESHOLDS) -> dict:
    """Classify each day and the whole period (based on the wettest day)."""
    validate_thresholds(t)
    daily = summary["daily"].copy()
    daily["category"] = daily["rain_mm"].apply(lambda mm: classify(mm, t))
    worst = daily.loc[daily["rain_mm"].idxmax()]
    return {
        "category": classify(float(worst["rain_mm"]), t),
        "basis_mm": float(worst["rain_mm"]),
        "basis_date": worst["date"],
        "daily": daily,
        "thresholds": dict(t),
    }


# ======================= Demo data =====================================
_EVENT_MM = [5, 9, 14, 18, 14, 9, 5]
_EVENT_START_HOUR = 14


def make_demo_forecast(days: int = 3) -> dict:
    start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    event_day = 1 if days > 1 else 0
    times, rain, prob = [], [], []
    for i in range(days * 24):
        t = start + timedelta(hours=i)
        times.append(t.strftime("%Y-%m-%dT%H:00"))
        day, hour = divmod(i, 24)
        k = hour - _EVENT_START_HOUR
        if day == event_day and 0 <= k < len(_EVENT_MM):
            rain.append(float(_EVENT_MM[k]))
            prob.append(90)
        else:
            rain.append(0.0)
            prob.append(10)
    return {
        "hourly": {"time": times, "precipitation": rain, "precipitation_probability": prob},
        "timezone": "Demo",
        "fetched_at": "sample data (not a real forecast)",
    }


# ======================= Step 5: heavy-rain alert + email ==============
SAFETY_TIPS = [
    "Avoid travelling through low-lying or waterlogged areas.",
    "Move vehicles and valuables away from flood-prone spots.",
    "Keep phones charged and emergency contacts handy.",
    "Follow instructions from your local authority and official weather warnings.",
]


class AlertError(Exception):
    """Raised when the alert email cannot be sent."""


def check_alert(daily: pd.DataFrame, summary: dict, threshold_mm: float) -> dict:
    """Alert triggers when any day's forecast rain reaches the alert threshold."""
    hit = daily[daily["rain_mm"] >= threshold_mm]
    worst = daily.loc[daily["rain_mm"].idxmax()]
    return {
        "triggered": not hit.empty,
        "threshold_mm": threshold_mm,
        "days": [(str(r["date"]), float(r["rain_mm"])) for _, r in hit.iterrows()],
        "worst_date": str(worst["date"]),
        "worst_mm": float(worst["rain_mm"]),
        "peak_hour_mm": summary["max_hourly_mm"],
        "peak_time": summary["peak_time"],
    }


def build_email(place: str, alert: dict, fetched_at: str, demo: bool = False) -> tuple[str, str]:
    """Subject and plain-text body for the alert email."""
    tag = "[DEMO - sample data] " if demo else ""
    subject = f"{tag}Heavy rainfall alert for {place}"
    lines = [
        f"{tag}HEAVY RAINFALL ALERT - {place}",
        "",
        f"Forecast rain of {alert['worst_mm']} mm is expected on {alert['worst_date']}, "
        f"which reaches the alert limit of {alert['threshold_mm']} mm per day.",
        f"Heaviest hour: {alert['peak_hour_mm']} mm around "
        f"{alert['peak_time'].strftime('%d %b %Y, %H:%M')}.",
        "",
        "Days at or above the limit:",
    ]
    lines += [f"  - {d}: {mm} mm" for d, mm in alert["days"]]
    lines += ["", "Precautions:"] + [f"  - {tip}" for tip in SAFETY_TIPS]
    lines += [
        "",
        f"Forecast data last updated: {fetched_at}.",
        "This is an automated forecast estimate, not an official warning, and the "
        "alert limit is a project setting, not a universal standard.",
    ]
    return subject, "\n".join(lines)


def valid_email(address: str) -> bool:
    return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", address.strip()))


def get_email_settings() -> dict | None:
    """Read SMTP login from .streamlit/secrets.toml ([email]) or environment variables."""
    try:
        sec = st.secrets["email"]
        if sec.get("sender") and sec.get("password"):
            return {
                "sender": sec["sender"],
                "password": sec["password"],
                "host": sec.get("host", "smtp.gmail.com"),
                "port": int(sec.get("port", 465)),
            }
    except Exception:
        pass
    sender, password = os.getenv("RAIN_ALERT_EMAIL"), os.getenv("RAIN_ALERT_PASSWORD")
    if sender and password:
        return {
            "sender": sender,
            "password": password,
            "host": os.getenv("RAIN_ALERT_SMTP_HOST", "smtp.gmail.com"),
            "port": int(os.getenv("RAIN_ALERT_SMTP_PORT", "465")),
        }
    return None


def send_email(settings: dict, recipient: str, subject: str, body: str) -> None:
    """Send one email over SMTP. Raises AlertError with a friendly message on failure."""
    if not valid_email(recipient):
        raise AlertError("Please enter a valid email address.")
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = settings["sender"], recipient.strip(), subject
    msg.set_content(body)
    try:
        if settings["port"] == 465:
            server = smtplib.SMTP_SSL(
                settings["host"], 465, context=ssl.create_default_context(), timeout=20
            )
        else:
            server = smtplib.SMTP(settings["host"], settings["port"], timeout=20)
            server.starttls(context=ssl.create_default_context())
        with server:
            server.login(settings["sender"], settings["password"])
            server.send_message(msg)
    except smtplib.SMTPAuthenticationError as exc:
        raise AlertError(
            "Email login failed. For Gmail, use an App Password "
            "(requires 2-step verification), not your normal password."
        ) from exc
    except smtplib.SMTPRecipientsRefused as exc:
        raise AlertError("The email server rejected the recipient address.") from exc
    except smtplib.SMTPException as exc:
        raise AlertError(f"The email could not be sent ({exc.__class__.__name__}).") from exc
    except OSError as exc:
        raise AlertError("Could not connect to the email server. Check your internet.") from exc


# ======================= Feature 2: elevation backend =======================
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
BATCH_SIZE = 100
KM_PER_DEG = 111.32


class ElevationError(Exception):
    """Raised when elevation data cannot be fetched or is unusable."""


def build_grid(lat: float, lon: float, radius_km: float, n: int):
    """Square n x n grid centred on (lat, lon). Returns lats (S->N), lons (W->E), cell size in m."""
    half_lat = radius_km / KM_PER_DEG
    half_lon = radius_km / (KM_PER_DEG * max(math.cos(math.radians(lat)), 0.01))
    lats = np.linspace(lat - half_lat, lat + half_lat, n)
    lons = np.linspace(lon - half_lon, lon + half_lon, n)
    cell_m = 2 * radius_km * 1000 / (n - 1)
    return lats, lons, cell_m


def fetch_elevation_grid(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Download elevation (m) for every grid point. Returns array shape (len(lats), len(lons))."""
    lon_g, lat_g = np.meshgrid(lons, lats)
    flat_lat, flat_lon = lat_g.ravel(), lon_g.ravel()
    values: list = []
    for i in range(0, flat_lat.size, BATCH_SIZE):
        chunk_lat, chunk_lon = flat_lat[i:i + BATCH_SIZE], flat_lon[i:i + BATCH_SIZE]
        params = {
            "latitude": ",".join(f"{v:.5f}" for v in chunk_lat),
            "longitude": ",".join(f"{v:.5f}" for v in chunk_lon),
        }
        try:
            resp = requests.get(ELEVATION_URL, params=params, timeout=15)
        except requests.Timeout as exc:
            raise ElevationError("The elevation service took too long to respond. Try again.") from exc
        except requests.RequestException as exc:
            raise ElevationError("Could not connect to the elevation service. Check your internet.") from exc
        if resp.status_code == 429:
            raise ElevationError("Too many requests to the elevation service. Wait a minute and retry.")
        if resp.status_code != 200:
            raise ElevationError(f"Elevation service returned an error (code {resp.status_code}).")
        try:
            elev = resp.json().get("elevation")
        except ValueError as exc:
            raise ElevationError("Elevation service sent an unreadable response.") from exc
        if not elev or len(elev) != len(chunk_lat):
            raise ElevationError("Elevation data is incomplete for this location.")
        values.extend(elev)

    z = np.array([np.nan if v is None else v for v in values], dtype=float)
    if np.isnan(z).all():
        raise ElevationError("No elevation data is available for this location.")
    z[np.isnan(z)] = np.nanmean(z)
    return z.reshape(len(lats), len(lons))


def make_demo_dem(n: int) -> np.ndarray:
    """Synthetic terrain (hills, a river valley and a basin) for demo mode."""
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    z = 540 + 40 * X + 25 * Y
    z += 110 * np.exp(-((X + 0.6) ** 2 + (Y - 0.5) ** 2) / 0.15)
    z += 70 * np.exp(-((X - 0.7) ** 2 + (Y + 0.6) ** 2) / 0.10)
    z -= 35 * np.exp(-((X - 0.1) ** 2 + (Y + 0.1) ** 2) / 0.05)
    z -= 20 * np.exp(-((Y - 0.3 * np.sin(2.5 * X)) ** 2) / 0.02)
    z += np.random.default_rng(1).normal(0, 0.4, z.shape)
    return z


def _smooth(z: np.ndarray) -> np.ndarray:
    r, c = z.shape
    p = np.pad(z, 1, mode="edge")
    return sum(p[i:i + r, j:j + c] for i in range(3) for j in range(3)) / 9.0


def flow_accumulation(z: np.ndarray, cell_m: float):
    """D8 flow accumulation. Returns (cells draining through each cell, interior sinks mask)."""
    zf = _smooth(z) + np.random.default_rng(0).normal(0, 1e-3, z.shape)
    rows, cols = zf.shape
    acc = np.ones_like(zf)
    sinks = np.zeros(zf.shape, dtype=bool)
    for idx in np.argsort(-zf, axis=None):
        r, c = divmod(int(idx), cols)
        best, br, bc = 0.0, -1, -1
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols:
                    dist = cell_m * (1.4142 if dr and dc else 1.0)
                    drop = (zf[r, c] - zf[rr, cc]) / dist
                    if drop > best:
                        best, br, bc = drop, rr, cc
        if br < 0:
            if 0 < r < rows - 1 and 0 < c < cols - 1:
                sinks[r, c] = True
        else:
            acc[br, bc] += acc[r, c]
    return acc, sinks


def analyze(z, lats, lons, cell_m, low_pct=20.0, flat_deg=3.0) -> dict:
    """Slope, relief, low-lying mask and water-accumulation risk for the grid."""
    n = z.shape[0]
    gy, gx = np.gradient(z, cell_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.arctan2(-gx, -gy)
    zen, az, s = np.radians(45), np.radians(315), np.radians(slope)
    hill = np.clip(np.cos(zen) * np.cos(s) + np.sin(zen) * np.sin(s) * np.cos(az - aspect), 0, 1)

    thr = float(np.percentile(z, low_pct))
    low = z <= thr

    acc, sinks = flow_accumulation(z, cell_m)
    rank = z.ravel().argsort().argsort().reshape(z.shape) / max(z.size - 1, 1)
    lowness = 1 - rank
    flatness = np.clip(1 - slope / (2 * flat_deg), 0, 1)
    acc_n = np.log(acc) / max(np.log(acc.max()), 1e-9)
    score = 0.45 * lowness + 0.25 * flatness + 0.30 * acc_n

    # AI model prediction (Random Forest) with rule-based fallback
    ai_used = False
    ai_importances = None
    if _predict_elevation_risk is not None:
        try:
            risk, ai_conf, ai_importances = _predict_elevation_risk(lowness, slope, acc, sinks)
            ai_used = True
        except Exception:
            risk = np.where(sinks | (score >= 0.65), "High", np.where(score >= 0.50, "Medium", "Low"))
            ai_conf = np.full(z.shape, np.nan)
    else:
        risk = np.where(sinks | (score >= 0.65), "High", np.where(score >= 0.50, "Medium", "Low"))
        ai_conf = np.full(z.shape, np.nan)

    lon_g, lat_g = np.meshgrid(lons, lats)
    cells = pd.DataFrame({
        "lat": lat_g.ravel(),
        "lon": lon_g.ravel(),
        "elev": z.ravel().round(1),
        "slope": slope.ravel().round(1),
        "flow_cells": acc.ravel().astype(int),
        "score": score.ravel().round(2),
        "ai_conf": np.where(np.isnan(ai_conf), -1.0, ai_conf).ravel().round(2),
        "risk": risk.ravel(),
        "low_lying": low.ravel(),
        "sink": sinks.ravel(),
    })
    c = n // 2
    stats = {
        "center_elev": float(z[c, c]),
        "min": float(z.min()),
        "max": float(z.max()),
        "mean": float(z.mean()),
        "relief": float(z.max() - z.min()),
        "mean_slope": float(slope.mean()),
        "max_slope": float(slope.max()),
        "low_threshold": thr,
        "low_area_pct": float(low.mean() * 100),
        "below_center_pct": float((z < z[c, c]).mean() * 100),
        "high_risk_pct": float((risk == "High").mean() * 100),
        "medium_risk_pct": float((risk == "Medium").mean() * 100),
        "sink_count": int(sinks.sum()),
        "center_risk": str(risk[c, c]),
    }
    return {
        "z": z, "slope": slope, "hill": hill, "acc": acc, "score": score,
        "risk": risk, "low": low, "sinks": sinks, "cells": cells, "stats": stats, "thr": thr,
        "ai_used": ai_used, "ai_importances": ai_importances,
    }


def colorize(values, stops, vmin, vmax, alpha=255) -> list:
    """Map values to [r, g, b, a] lists using colour stops [(0..1, (r, g, b)), ...]."""
    t = np.clip((np.asarray(values, float) - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    pos = [p for p, _ in stops]
    rgb = [np.interp(t, pos, [col[k] for _, col in stops]) for k in range(3)]
    a = np.broadcast_to(np.asarray(alpha, float), t.shape)
    return np.stack(rgb + [a], axis=1).round().astype(int).tolist()


# ======================= Feature 2: elevation maps and graphs =======================
TERRAIN = [
    (0, (46, 125, 50)), (0.3, (163, 196, 80)), (0.55, (238, 220, 130)),
    (0.8, (166, 116, 74)), (1, (245, 245, 245)),
]
DEPTH = [(0, (198, 219, 239)), (0.5, (66, 146, 198)), (1, (8, 48, 107))]
RISK_COLORS = {"High": [214, 39, 40, 210], "Medium": [255, 152, 0, 180], "Low": [0, 0, 0, 0]}
TOOLTIP = {"text": "Elevation: {elev} m\nSlope: {slope}°\nWater-accumulation risk: {risk}\nAI conf: {ai_conf}"}


# ======================= Feature 2: elevation maps and graphs =======================
TERRAIN = [
    (0, (46, 125, 50)), (0.3, (163, 196, 80)), (0.55, (238, 220, 130)),
    (0.8, (166, 116, 74)), (1, (245, 245, 245)),
]
DEPTH = [(0, (198, 219, 239)), (0.5, (66, 146, 198)), (1, (8, 48, 107))]
RISK_COLORS = {"High": [214, 39, 40, 210], "Medium": [255, 152, 0, 180], "Low": [0, 0, 0, 0]}
TOOLTIP = {"text": "Elevation: {elev} m\nSlope: {slope}°\nWater-accumulation risk: {risk}"}


@st.cache_data(show_spinner=False, ttl=3600)
def load_dem(lat, lon, radius_km, n):
    lats, lons, cell_m = build_grid(lat, lon, radius_km, n)
    return lats, lons, cell_m, fetch_elevation_grid(lats, lons)


@st.cache_data(show_spinner=False, ttl=600)
def _cached_forecast(lat: float, lon: float, days: int) -> dict:
    return fetch_forecast(lat, lon, days)


@st.cache_data(show_spinner=False, ttl=600)
def _cached_search_locations(query: str, max_results: int = 5) -> list[dict]:
    return search_locations(query, max_results)


# ======================= Native UI / Theme Helpers =======================
DEMO_PLACE = {
    "name": "Demo City",
    "region": "Sample data",
    "country": "",
    "latitude": 0.0,
    "longitude": 0.0,
}

_PLOT_BG = "rgba(17, 24, 39, 0.72)"
_GRID_COLOR = "rgba(148, 163, 184, 0.16)"
_AXIS_LINE = "rgba(148, 163, 184, 0.28)"
_TEXT_COLOR = "#e2e8f0"


def _style_fig(
    fig: go.Figure,
    title: str | None = None,
    height: int = 360,
    margin: dict | None = None,
    **layout_kw,
) -> go.Figure:
    base_margin = dict(l=12, r=12, t=44 if title else 16, b=12)
    if margin:
        base_margin.update(margin)
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=14, color="#f1f5f9")) if title else None,
        height=height,
        margin=base_margin,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=_PLOT_BG,
        font=dict(color=_TEXT_COLOR, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor=_GRID_COLOR, zerolinecolor=_AXIS_LINE),
        yaxis=dict(gridcolor=_GRID_COLOR, zerolinecolor=_AXIS_LINE),
    )
    if layout_kw:
        fig.update_layout(**layout_kw)
    return fig


def _badge(text: str, color: str = "blue", icon: str | None = None) -> None:
    if hasattr(st, "badge"):
        st.badge(text, color=color, icon=icon)
    else:
        st.caption(text)


def _segmented(label_text: str, options: list, default=None, key: str | None = None, help_text: str | None = None):
    fallback = options[0] if default is None else default
    if hasattr(st, "segmented_control"):
        val = st.segmented_control(label_text, options, default=fallback, key=key, help=help_text)
        return fallback if val is None else val
    idx = options.index(fallback) if fallback in options else 0
    return st.radio(label_text, options, index=idx, horizontal=True, key=key, help=help_text)


def _multi_pills(label_text: str, options: list, default: list | None = None, key: str | None = None, help_text: str | None = None) -> list:
    init = list(options) if default is None else list(default)
    if hasattr(st, "pills"):
        val = st.pills(label_text, options, selection_mode="multi", default=init, key=key, help=help_text)
        return list(val) if val is not None else []
    return st.multiselect(label_text, options, default=init, key=key, help=help_text)


def _metric_card(parent, title: str, value: str, delta: str | None = None, delta_color: str = "normal", help_text: str | None = None) -> None:
    with parent.container(border=True):
        st.metric(title, value, delta=delta, delta_color=delta_color, help=help_text)


def _render_module_header(title: str, subtitle: str, demo: bool) -> None:
    h_col, b_col = st.columns([6, 1], vertical_alignment="center")
    with h_col:
        st.header(title)
        st.caption(subtitle)
    with b_col:
        if demo:
            _badge("Demo data", color="orange", icon=":material/science:")
        else:
            _badge("Live API", color="green", icon=":material/satellite_alt:")


def _render_handoff_banner(title: str, body: str, target_key: str | None = None, target_label: str | None = None) -> None:
    pages = st.session_state.get("_nav_pages", {})
    with st.container(border=True):
        c_txt, c_btn = st.columns([4.5, 1.5], vertical_alignment="center")
        with c_txt:
            st.markdown(f"**{title}**")
            st.caption(body)
        with c_btn:
            if target_key and target_key in pages:
                st.page_link(pages[target_key], label=target_label or "Next step", icon=":material/arrow_forward:")


def _enable_demo_cb() -> None:
    st.session_state["demo_mode"] = True


def _clear_site_cb() -> None:
    st.session_state["location"] = None
    st.session_state["_real_location"] = None
    for k in ("loc_query", "popover_loc_query", "inline_loc_query"):
        if k in st.session_state:
            st.session_state[k] = ""


def _location_picker(key_prefix: str, button_label: str = "Set active site") -> None:
    q_key = f"{key_prefix}_loc_query"
    p_key = f"{key_prefix}_loc_pick"
    query = st.text_input("Search city or area", placeholder="e.g. Pune, Thane, Kalyan", key=q_key)
    if not query or len(query.strip()) < 2:
        st.caption("Type at least 2 characters to search Open-Meteo geocoding.")
        return

    try:
        matches = _cached_search_locations(query)
    except RuntimeError as err:
        st.error(str(err))
        return

    if not matches:
        st.warning("No matching location found. Try a different spelling or a nearby city.")
        return

    choice = st.selectbox("Matching locations", matches, format_func=label, key=p_key)
    st.caption(f"Coordinates: {choice['latitude']:.4f}, {choice['longitude']:.4f}")
    if st.button(button_label, type="primary", icon=":material/location_on:", key=f"{key_prefix}_apply_btn", width="stretch"):
        st.session_state["location"] = choice
        st.session_state["_real_location"] = choice
        st.rerun()


def _render_active_site_bar(selected: dict | None, demo: bool) -> None:
    with st.container(border=True):
        c_site, c_mode, c_switch, c_clear = st.columns([4.4, 1.3, 1.4, 0.9], vertical_alignment="center")
        with c_site:
            if selected:
                st.markdown(f"**Active Site:** {label(selected)}")
                st.caption(
                    f"Coordinates: {selected['latitude']:.3f}, {selected['longitude']:.3f}"
                    + ("  ·  Synthetic sample location" if demo else "  ·  Open-Meteo & OSM zone centre")
                )
            else:
                st.markdown("**Active Site:** None selected")
                st.caption("Choose a city or toggle Demo Mode in the sidebar to begin analysis.")
        with c_mode:
            if demo:
                _badge("Demo Mode", color="orange", icon=":material/science:")
            elif selected:
                _badge("Active", color="green", icon=":material/check_circle:")
            else:
                _badge("Pending", color="gray", icon=":material/location_off:")
        with c_switch:
            if demo:
                st.button(
                    "Switch site",
                    icon=":material/swap_horiz:",
                    disabled=True,
                    key="site_switch_disabled",
                    width="stretch",
                    help="Disable Demo Mode in the sidebar to search live locations.",
                )
            else:
                btn_txt = "Switch site" if selected else "Select site"
                with st.popover(btn_txt, icon=":material/swap_horiz:", width="stretch"):
                    st.markdown("**Select analysis location**")
                    _location_picker("popover", button_label="Apply site")
        with c_clear:
            st.button(
                "Clear",
                icon=":material/close:",
                disabled=demo or selected is None,
                on_click=_clear_site_cb,
                key="site_clear_btn",
                width="stretch",
            )


def _render_site_required(module_name: str) -> None:
    with st.container(border=True):
        st.subheader(f"Select a location to run {module_name}")
        st.caption("All eight analysis modules share the same active location and pass outputs downstream.")
        c_search, c_demo = st.columns([3, 1.4], vertical_alignment="top")
        with c_search:
            _location_picker("inline", button_label="Analyze this site")
        with c_demo:
            st.markdown("**Or explore sample data**")
            st.caption("Loads synthetic rainfall, terrain, surface, drain, storage, RWH, collection, and stormwater layers for Demo City.")
            st.button(
                "Enable Demo Mode",
                icon=":material/science:",
                on_click=_enable_demo_cb,
                key=f"demo_btn_{module_name}",
                width="stretch",
            )


# ------------------------------ PyDeck & Plotly helpers ---------------------
def _view(lat, lon, radius_km, pitch=0, bearing=0):
    zoom = np.log2(156543 * np.cos(math.radians(lat)) * 350 / (radius_km * 1000)) - 0.3
    return pdk.ViewState(latitude=lat, longitude=lon, zoom=float(zoom), pitch=pitch, bearing=bearing)


def _cells(df, color_col, cell_m, extruded=False, opacity=0.75, coverage=1.0):
    return pdk.Layer(
        "GridCellLayer",
        df,
        get_position="[lon, lat]",
        cell_size=cell_m,
        get_fill_color=color_col,
        get_elevation="h" if extruded else 0,
        elevation_scale=1,
        extruded=extruded,
        opacity=opacity,
        coverage=coverage,
        pickable=True,
    )


def _marker(lat, lon, cell_m, z=0.0):
    return pdk.Layer(
        "ScatterplotLayer",
        [{"lat": lat, "lon": lon, "z": z}],
        get_position="[lon, lat, z]",
        get_radius=cell_m * 0.7,
        get_fill_color=[230, 0, 0, 255],
        get_line_color=[255, 255, 255],
        stroked=True,
        line_width_min_pixels=2,
    )


def _deck(layers, view):
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style=None, tooltip=TOOLTIP))


def _heat(z, lats, lons, scale, cbar, lat0, lon0, title):
    fig = go.Figure(go.Heatmap(z=z, x=lons, y=lats, colorscale=scale, colorbar=dict(title=cbar)))
    fig.add_trace(go.Scatter(
        x=[lon0], y=[lat0], mode="markers", showlegend=False,
        marker=dict(symbol="x", size=12, color="#ef4444"), hoverinfo="skip",
    ))
    return _style_fig(
        fig,
        title=title,
        height=400,
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        yaxis=dict(scaleanchor="x", scaleratio=1 / np.cos(np.radians(lat0)), gridcolor=_GRID_COLOR),
    )


# ======================= Fragment: Elevation 3D view =======================
@st.fragment
def _elevation_3d_panel(
    cells: pd.DataFrame, z: np.ndarray, lats: np.ndarray, lons: np.ndarray,
    s: dict, radius_km: float, exag: int, lat: float, lon: float,
    cell_m: float, zmin: float,
) -> None:
    mode = _segmented("3D style", ["Smooth surface", "Map blocks"], default="Smooth surface", key="elev_3d_style")
    st.caption(f"Vertical exaggeration ×{exag} (adjust in the sidebar). Switching style only refreshes this view.")
    if mode == "Map blocks":
        _deck(
            [_cells(cells, "c_elev", cell_m, extruded=True, opacity=0.95),
             _marker(lat, lon, cell_m, (s["center_elev"] - zmin) * exag + 30)],
            _view(lat, lon, radius_km, pitch=55, bearing=25),
        )
    else:
        fig = go.Figure(go.Surface(
            z=z, x=lons, y=lats, colorscale="Earth", colorbar=dict(title="m"),
            contours_z=dict(show=True, usecolormap=True, project_z=True),
        ))
        fig.add_trace(go.Scatter3d(
            x=[lon], y=[lat], z=[s["center_elev"] + 5], mode="markers",
            marker=dict(size=6, color="#ef4444"), name="City centre",
        ))
        _style_fig(
            fig,
            height=580,
            margin=dict(l=0, r=0, t=12, b=0),
            scene=dict(
                aspectmode="manual",
                aspectratio=dict(x=1, y=1, z=max(0.05, exag * max(s["relief"], 1) / (2000 * radius_km))),
                xaxis_title="Longitude",
                yaxis_title="Latitude",
                zaxis_title="Elevation (m)",
            ),
        )
        st.plotly_chart(fig, width="stretch")


# ======================= Feature 2: Elevation page =======================



def render_elevation(selected: dict, demo: bool):
    sb = st.sidebar
    sb.subheader(":material/terrain: Elevation Settings")
    radius_km = sb.slider("Analysis radius (km)", 2, 20, 5)
    n = sb.select_slider("Grid detail (points per side)", options=[21, 31, 41], value=31,
                         help="More points = finer map, but more downloads.")
    with sb.expander("Risk & 3D thresholds", expanded=False):
        low_pct = st.slider("Low-lying = lowest % of the area", 5, 40, 20)
        flat_deg = st.slider("Treat ground as flat below (° slope)", 1.0, 10.0, 3.0, 0.5)
        exag = st.slider("3D vertical exaggeration", 1, 10, 3)

    place, lat, lon = label(selected), selected["latitude"], selected["longitude"]
    _render_module_header("Elevation Analysis", "Terrain slope, relief, low-lying basins, and D8 flow accumulation.", demo)

    try:
        with st.spinner("Downloading elevation grid..."):
            if demo:
                lats, lons, cell_m = build_grid(lat, lon, radius_km, n)
                z = make_demo_dem(n)
            else:
                lats, lons, cell_m, z = load_dem(lat, lon, radius_km, n)
    except ElevationError as err:
        st.error(str(err))
        return

    res = analyze(z, lats, lons, cell_m, low_pct, flat_deg)
    s, cells = res["stats"], res["cells"].copy()

    # Hybrid Random Forest upgrade for Feature 2 (falls back to D8/MCDA if models are absent)
    rf = predict_rf_risk(
        z=z,
        slope_deg=res["slope"],
        hill=res["hill"],
        acc=res["acc"],
        sinks=res["sinks"],
        cell_m=cell_m,
        fallback_score=res["score"],
        fallback_risk=res["risk"],
    )
    if rf["used_rf"]:
        res["score"] = rf["score"]
        res["risk"] = rf["risk"]
        res["high_prob"] = rf["high_prob"]
        cells["score"] = rf["score"].ravel().round(2)
        cells["risk"] = rf["risk"].ravel()
        cells["rf_high_prob"] = (rf["high_prob"].ravel() * 100).round(1)
        s["high_risk_pct"] = float((rf["risk"] == "High").mean() * 100)
        s["medium_risk_pct"] = float((rf["risk"] == "Medium").mean() * 100)
        s["center_risk"] = str(rf["risk"][n // 2, n // 2])

    st.session_state["terrain"] = {
        "place": place, "sink_count": s["sink_count"],
        "high_risk_pct": s["high_risk_pct"], "mean_slope": s["mean_slope"],
        "used_rf": rf["used_rf"],
    }
    cells["h"] = (cells["elev"] - cells["elev"].min()) * exag
    zmin, zmax = float(z.min()), float(z.max())
    cells["c_elev"] = colorize(cells["elev"], TERRAIN, zmin, zmax, 255)

    st.caption(
        f"Area analysed: {2 * radius_km} km × {2 * radius_km} km around {place} "
        f"({n}×{n} points, one every {cell_m:.0f} m). "
        "Elevation source: Copernicus DEM (~90 m) via Open-Meteo."
        if not demo else
        "Demo mode: synthetic terrain, not real elevation data."
    )
    if rf["used_rf"]:
        st.caption("Risk model: **Random Forest** (`models/rf_risk_clf.joblib` + `models/rf_score_reg.joblib`).")
    else:
        st.caption("Risk model: **Deterministic D8/MCDA fallback** (train `models/` to enable Random Forest).")

    rain = st.session_state.get("assessment")
    if rain and st.session_state.get("assessment_place") == place and rain["category"] != NO_LIGHT:
        st.info(
            f"Rainfall handoff: **{rain['category']}** rain forecast ({rain['basis_mm']} mm on "
            f"{rain['basis_date']}). In this terrain, **{s['high_risk_pct']:.0f}%** of the area is "
            f"high water-accumulation risk and **{s['medium_risk_pct']:.0f}%** medium.",
            icon=":material/water_drop:",
        )

    m = st.columns(5)
    _metric_card(m[0], "Centre elevation", f"{s['center_elev']:.0f} m")
    _metric_card(m[1], "Lowest / highest", f"{s['min']:.0f} / {s['max']:.0f} m")
    _metric_card(m[2], "Relief (max − min)", f"{s['relief']:.0f} m")
    _metric_card(m[3], "Average slope", f"{s['mean_slope']:.1f}°", delta=f"Max {s['max_slope']:.1f}°", delta_color="off")
    _metric_card(m[4], "Centre water risk", s["center_risk"], delta=f"{s['sink_count']} sink(s)", delta_color="off")

    tabs = st.tabs([
        ":material/map: Elevation Map",
        ":material/view_in_ar: 3D Terrain",
        ":material/landscape: Slope & Relief",
        ":material/water: Low-Lying Areas",
        ":material/waves: Water Accumulation",
        ":material/show_chart: Profiles & Data",
    ])

    with tabs[0]:
        with st.container(border=True):
            _deck([_cells(cells, "c_elev", cell_m, opacity=0.68), _marker(lat, lon, cell_m)], _view(lat, lon, radius_km))
            st.caption(
                "Legend: Green = low elevation · Yellow/brown = mid elevation · White = high peaks · "
                "Red marker = site centre. Hover any cell for elevation, slope, and risk."
            )
        fig = go.Figure(go.Contour(
            z=z, x=lons, y=lats, colorscale="Earth", line=dict(width=0.6),
            contours=dict(showlabels=True, labelfont=dict(size=10, color="#f8fafc")),
            colorbar=dict(title="m"),
        ))
        _style_fig(
            fig, title="Topographic contour map", height=440,
            xaxis_title="Longitude", yaxis_title="Latitude",
            yaxis=dict(scaleanchor="x", scaleratio=1 / np.cos(np.radians(lat)), gridcolor=_GRID_COLOR),
        )
        st.plotly_chart(fig, width="stretch")

    with tabs[1]:
        _elevation_3d_panel(cells, z, lats, lons, s, radius_km, exag, lat, lon, cell_m, zmin)

    with tabs[2]:
        c1, c2 = st.columns(2)
        c1.plotly_chart(_heat(res["slope"], lats, lons, "YlOrRd", "°", lat, lon, "Slope (degrees)"), width="stretch")
        c2.plotly_chart(_heat(res["hill"], lats, lons, "gray", "light", lat, lon, "Relief shading (sun from NW)"), width="stretch")
        bins = [0, 2, 5, 10, 20, 90]
        names = ["Flat (<2°)", "Gentle (2–5°)", "Moderate (5–10°)", "Steep (10–20°)", "Very steep (>20°)"]
        share = pd.Series(pd.cut(res["slope"].ravel(), bins=bins, labels=names, include_lowest=True)).value_counts(normalize=True).reindex(names) * 100
        fig = go.Figure(go.Bar(
            x=names, y=share.values,
            marker_color=["#22c55e", "#84cc16", "#eab308", "#f97316", "#ef4444"],
            text=[f"{v:.0f}%" for v in share.values], textposition="outside",
        ))
        _style_fig(fig, title="Share of area by slope class", yaxis_title="% of area", height=340)
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Maximum slope: {s['max_slope']:.1f}°. Slopes come from a ~90 m terrain model, "
            "so small cuttings, embankments and buildings are smoothed out."
        )

    with tabs[3]:
        st.caption(
            f"Low-lying means the lowest **{low_pct}%** of the analysed area "
            f"(elevation ≤ **{s['low_threshold']:.1f} m**). Darker blue = further below threshold."
        )
        low_df = cells[cells["low_lying"]].copy()
        low_df["c_low"] = colorize(res["thr"] - low_df["elev"], DEPTH, 0, max(res["thr"] - zmin, 1e-9), 215)
        with st.container(border=True):
            _deck([_cells(low_df, "c_low", cell_m, opacity=0.9), _marker(lat, lon, cell_m)], _view(lat, lon, radius_km))
            st.caption("Legend: Light blue = near threshold · Deep navy = deepest low-lying cells · Red marker = site centre.")

        c1, c2 = st.columns([3, 2])
        fig = go.Figure(go.Histogram(x=z.ravel(), nbinsx=30, marker_color="#38bdf8"))
        fig.add_vline(x=res["thr"], line_dash="dash", line_color="#60a5fa", annotation_text="low-lying limit")
        fig.add_vline(x=s["center_elev"], line_color="#ef4444", annotation_text="city centre")
        _style_fig(fig, title="Elevation distribution", xaxis_title="Elevation (m)", yaxis_title="Cells", height=340)
        c1.plotly_chart(fig, width="stretch")
        with c2:
            st.markdown("**10 lowest points**")
            st.dataframe(
                cells.nsmallest(10, "elev")[["lat", "lon", "elev", "slope"]],
                hide_index=True, width="stretch",
                column_config={
                    "lat": st.column_config.NumberColumn("Latitude", format="%.4f"),
                    "lon": st.column_config.NumberColumn("Longitude", format="%.4f"),
                    "elev": st.column_config.NumberColumn("Elevation (m)", format="%.1f"),
                    "slope": st.column_config.NumberColumn("Slope (°)", format="%.1f"),
                },
            )
        st.caption(f"{s['below_center_pct']:.0f}% of the area is lower than the city centre.")

    with tabs[4]:
        st.caption(
            "Water collects where ground is **low, flat, and downstream** of larger catchments "
            "(D8 flow routing + Random Forest risk classification when trained)."
        )
        risk_df = cells[cells["risk"] != "Low"].copy()
        risk_df["c_risk"] = risk_df["risk"].map(RISK_COLORS)
        layers = [_cells(risk_df, "c_risk", cell_m, opacity=0.8)]
        thr_acc = max(np.percentile(res["acc"], 95), 4)
        flow_df = cells[cells["flow_cells"] >= thr_acc].copy()
        if not flow_df.empty:
            flow_df["c_flow"] = [[30, 110, 255, 230]] * len(flow_df)
            layers.append(_cells(flow_df, "c_flow", cell_m, opacity=0.9, coverage=0.45))
        sink_df = cells[cells["sink"]].copy()
        if not sink_df.empty:
            layers.append(pdk.Layer(
                "ScatterplotLayer", sink_df, get_position="[lon, lat]",
                get_radius=cell_m * 0.4, get_fill_color=[168, 85, 247, 240], pickable=True,
            ))
        layers.append(_marker(lat, lon, cell_m))
        with st.container(border=True):
            _deck(layers, _view(lat, lon, radius_km))
            st.caption(
                "Legend: Red = High risk · Orange = Medium risk · Blue = likely drainage paths · "
                "Purple dots = closed depressions (sinks) · Red circle = site centre."
            )

        c1, c2 = st.columns(2)
        counts = pd.Series(res["risk"].ravel()).value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.58, sort=False,
                               marker=dict(colors=["#ef4444", "#f59e0b", "#22c55e"])))
        _style_fig(fig, title="Area by water-accumulation risk", height=340)
        c1.plotly_chart(fig, width="stretch")
        c2.plotly_chart(
            _heat(np.log10(res["acc"]), lats, lons, "Blues", "log10(cells)", lat, lon, "Flow accumulation (where water gathers)"),
            width="stretch",
        )

        hotspot_cols = ["lat", "lon", "elev", "slope", "flow_cells", "risk"]
        if "rf_high_prob" in cells.columns:
            hotspot_cols.append("rf_high_prob")
        st.markdown("**Top 10 water-accumulation hotspots**")
        st.dataframe(
            cells.sort_values(["score", "flow_cells"], ascending=False).head(10)[hotspot_cols],
            hide_index=True, width="stretch",
            column_config={
                "lat": st.column_config.NumberColumn("Latitude", format="%.4f"),
                "lon": st.column_config.NumberColumn("Longitude", format="%.4f"),
                "elev": st.column_config.NumberColumn("Elevation (m)", format="%.1f"),
                "slope": st.column_config.NumberColumn("Slope (°)", format="%.1f"),
                "flow_cells": st.column_config.NumberColumn("Upstream cells", format="%d"),
                "risk": st.column_config.TextColumn("Risk"),
                "rf_high_prob": st.column_config.NumberColumn("RF High prob (%)", format="%.1f"),
            },
        )
        if rf["used_rf"] and rf["importances"]:
            with st.expander("Random Forest model metrics & feature importances", expanded=False):
                if rf["metrics"]:
                    st.json(rf["metrics"])
                imp_df = pd.DataFrame(
                    sorted(rf["importances"].items(), key=lambda x: -x[1]),
                    columns=["Feature", "Importance"],
                )
                fig_imp = go.Figure(go.Bar(x=imp_df["Importance"], y=imp_df["Feature"], orientation="h"))
                _style_fig(fig_imp, title="Random Forest Feature Importances", height=320, yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_imp, width="stretch")
        st.caption(
            f"{s['sink_count']} closed depression(s) found. Risk is relative to this area, uses no drainage "
            "networks, rivers or buildings, and is an estimate - not an official flood map."
        )

    with tabs[5]:
        km = np.linspace(-radius_km, radius_km, n)
        c = n // 2
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=km, y=z[c, :], name="West → East", fill="tozeroy",
                                 line=dict(color="#22c55e"), fillcolor="rgba(34,197,94,0.16)"))
        fig.add_trace(go.Scatter(x=km, y=z[:, c], name="South → North", line=dict(color="#38bdf8")))
        fig.add_vline(x=0, line_dash="dot", line_color="#94a3b8", annotation_text="city centre")
        _style_fig(
            fig, title="Elevation profiles through the city centre",
            xaxis_title="Distance from centre (km)", yaxis_title="Elevation (m)", height=380,
            yaxis=dict(range=[zmin - 0.05 * s["relief"] - 1, zmax + 0.05 * s["relief"] + 1], gridcolor=_GRID_COLOR),
        )
        st.plotly_chart(fig, width="stretch")

        c_sum, c_dl = st.columns([3, 1.4], vertical_alignment="bottom")
        with c_sum:
            st.markdown("**Terrain summary**")
            st.dataframe(
                pd.DataFrame({
                    "Measure": [
                        "Mean elevation", "Lowest point", "Highest point", "Relief", "Average slope",
                        "Low-lying area", "High water-risk area", "Closed depressions",
                    ],
                    "Value": [
                        f"{s['mean']:.1f} m", f"{s['min']:.1f} m", f"{s['max']:.1f} m", f"{s['relief']:.1f} m",
                        f"{s['mean_slope']:.1f}°", f"{s['low_area_pct']:.0f}%", f"{s['high_risk_pct']:.0f}%",
                        str(s["sink_count"]),
                    ],
                }),
                hide_index=True, width="stretch",
            )
        with c_dl:
            st.download_button(
                "Download grid data (CSV)", res["cells"].to_csv(index=False),
                file_name="elevation_grid.csv", mime="text/csv", icon=":material/download:", width="stretch",
            )

    st.divider()
    _render_handoff_banner(
        "Next in pipeline: Surface Characteristics",
        f"Terrain slope ({s['mean_slope']:.1f}°) and {s['sink_count']} closed depression(s) are saved for "
        "Drainage Infrastructure. Continue to quantify impermeable surfaces and runoff volume.",
        target_key="surface", target_label="Open Surface Analysis",
    )


# ======================= Fragment: Rainfall Email Panel =======================
@st.fragment
def _rainfall_email_panel(place: str, alert: dict, fetched_at: str, demo: bool) -> None:
    st.markdown("**Email notification**")
    recipient = st.text_input("Send alert to (email address)", key="alert_email", placeholder="name@example.com")
    subject, body_text = build_email(place, alert, fetched_at, demo)
    with st.expander("Preview email"):
        st.text(f"Subject: {subject}\n\n{body_text}")

    email_settings = get_email_settings()
    if email_settings is None:
        with st.expander("How to set up email sending"):
            st.markdown(
                "Create a file `.streamlit/secrets.toml` next to `Aditya_v2.py`:\n"
                "```toml\n[email]\nsender = \"you@gmail.com\"\npassword = \"your-app-password\"\n```\n"
                "For Gmail, create an **App Password** (Google Account → Security → 2-Step Verification "
                "→ App passwords). Never share or commit this file. Restart the app afterwards."
            )
    can_send = bool(alert["triggered"] and email_settings and valid_email(recipient or ""))
    if not alert["triggered"]:
        st.caption("Emails are only sent when an alert is triggered.")
    elif recipient and not valid_email(recipient):
        st.caption("Enter a valid email address to enable sending.")

    sent_key = f"{place}|{alert['worst_date']}|{alert['worst_mm']}|{recipient}"
    sent = st.session_state.setdefault("sent_alerts", {})
    if st.button("Send alert email", icon=":material/send:", disabled=not can_send, type="primary"):
        try:
            with st.spinner("Sending email..."):
                send_email(email_settings, recipient, subject, body_text)
            sent[sent_key] = datetime.now().strftime("%H:%M")
            st.success(f"Alert email sent to {recipient}.")
        except AlertError as err:
            st.error(str(err))
    elif sent_key in sent:
        st.caption(f"An alert for this forecast was already sent to {recipient} at {sent[sent_key]}.")
# ======================= Feature 1: Rainfall page (steps 2-5) =======================
def render_rainfall(selected: dict, demo: bool):
    sb = st.sidebar
    sb.subheader(":material/water_drop: Rainfall Settings")
    days = sb.slider("Forecast period (days)", min_value=1, max_value=7, value=3)
    with sb.expander("Daily thresholds & alerts", expanded=True):
        moderate_min = st.number_input("Moderate rain starts at (mm/day)", min_value=0.1,
                                       value=DEFAULT_THRESHOLDS["moderate_min_mm"], step=0.5)
        heavy_min = st.number_input("Heavy rain starts at (mm/day)", min_value=0.1,
                                    value=DEFAULT_THRESHOLDS["heavy_min_mm"], step=0.5)
        alert_threshold = st.number_input("Alert when a day's rain reaches (mm)", min_value=0.1,
                                          value=DEFAULT_THRESHOLDS["heavy_min_mm"], step=0.5)
        st.caption("Defaults follow IMD 24-hour categories (heavy rain: 64.5 mm or more). "
                   "Not a universal standard - change them to match your local guidance.")
    thresholds = {"moderate_min_mm": moderate_min, "heavy_min_mm": heavy_min}

    place = label(selected)
    _render_module_header(
        "Rainfall Forecast Analysis",
        "Hourly Open-Meteo precipitation retrieval, daily risk classification, and email alerting.",
        demo,
    )

    try:
        forecast = make_demo_forecast(days) if demo else _cached_forecast(selected["latitude"], selected["longitude"], days)
    except ForecastError as err:
        st.error(str(err))
        return
    st.session_state["forecast"] = forecast

    try:
        df = build_dataframe(forecast)
        summary = summarize(df)
    except ProcessingError as err:
        st.error(str(err))
        return
    st.session_state["df"], st.session_state["summary"] = df, summary

    try:
        result = assess(summary, thresholds)
    except ThresholdError as err:
        st.error(str(err))
        return
    st.session_state["assessment"] = result
    st.session_state["assessment_place"] = place

    alert = check_alert(result["daily"], summary, alert_threshold)
    st.session_state["alert"] = alert

    st.caption(
        f"Forecast received: {len(forecast['hourly']['time'])} hourly records "
        f"(timezone {forecast['timezone']}, fetched {forecast['fetched_at']})."
    )
    if summary["missing_hours"]:
        st.warning(f"{summary['missing_hours']} hour(s) had missing rainfall data and were counted as 0 mm.")

    m = st.columns(4)
    _metric_card(m[0], "Total rain expected", f"{summary['total_mm']} mm", delta=f"{days}-day window", delta_color="off")
    if summary["max_hourly_mm"] > 0:
        _metric_card(m[1], "Heaviest hour", f"{summary['max_hourly_mm']} mm",
                     delta=summary["peak_time"].strftime("%d %b, %H:%M"), delta_color="off")
    else:
        _metric_card(m[1], "Heaviest hour", "No rain expected")
    _metric_card(m[2], "Hours with rain", str(summary["rainy_hours"]))
    _metric_card(m[3], "Wettest day", f"{result['basis_mm']} mm", delta=result["category"], delta_color="off")

    cat_text = (f"Rainfall category: **{result['category']}** — wettest day "
                f"{result['basis_date']} with {result['basis_mm']} mm expected.")
    (st.error if result["category"] == HEAVY else st.warning if result["category"] == MODERATE else st.success)(cat_text)

    tabs = st.tabs([":material/bar_chart: Forecast Charts", ":material/notifications: Heavy Rain Alert", ":material/table_chart: Data & Raw Preview"])

    with tabs[0]:
        c_daily, c_hourly = st.columns([2, 3])
        with c_daily:
            daily_df = result["daily"].copy()
            d_colors = ["#ef4444" if c == HEAVY else "#f59e0b" if c == MODERATE else "#22c55e" for c in daily_df["category"]]
            fig_d = go.Figure(go.Bar(
                x=daily_df["date"].astype(str), y=daily_df["rain_mm"], marker_color=d_colors,
                text=[f"{v:.1f}" for v in daily_df["rain_mm"]], textposition="outside",
            ))
            fig_d.add_hline(y=thresholds["moderate_min_mm"], line_dash="dot", line_color="#f59e0b", annotation_text="Moderate")
            fig_d.add_hline(y=thresholds["heavy_min_mm"], line_dash="dash", line_color="#ef4444", annotation_text="Heavy")
            _style_fig(fig_d, title="Daily rainfall totals (mm)", yaxis_title="mm", height=350)
            st.plotly_chart(fig_d, width="stretch")

        with c_hourly:
            fig_h = go.Figure()
            fig_h.add_bar(x=df["time"], y=df["rain_mm"], name="Rain (mm/hr)", marker_color="#38bdf8")
            if df["rain_prob_pct"].notna().any():
                fig_h.add_trace(go.Scatter(
                    x=df["time"], y=df["rain_prob_pct"], name="Probability (%)",
                    mode="lines", line=dict(color="#a78bfa", width=2), yaxis="y2",
                ))
            _style_fig(
                fig_h, title="Hourly rainfall & precipitation probability", height=350, yaxis_title="mm / hr",
                yaxis2=dict(title="Prob (%)", overlaying="y", side="right", range=[0, 105], showgrid=False),
            )
            st.plotly_chart(fig_h, width="stretch")

        st.markdown("**Category for each day**")
        st.dataframe(
            result["daily"], hide_index=True, width="stretch",
            column_config={
                "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                "rain_mm": st.column_config.NumberColumn("Rainfall (mm)", format="%.2f"),
                "category": st.column_config.TextColumn("Category"),
            },
        )
        max_prob = df["rain_prob_pct"].max()
        if pd.notna(max_prob):
            st.caption(f"Highest chance of rain in any hour: {int(max_prob)}%. "
                       "Chance of rain (%) and rainfall amount (mm) are different things.")
        st.caption(f"Limits used: moderate from {thresholds['moderate_min_mm']} mm/day, "
                   f"heavy from {thresholds['heavy_min_mm']} mm/day. Forecasts are estimates, not guarantees.")

    with tabs[1]:
        if alert["triggered"]:
            st.error(
                f"**HEAVY RAINFALL ALERT — {place}**: {alert['worst_mm']} mm is forecast on "
                f"{alert['worst_date']} (alert limit: {alert_threshold} mm/day).",
                icon=":material/warning:",
            )
            with st.container(border=True):
                st.markdown("**Recommended precautions**")
                for tip in SAFETY_TIPS:
                    st.write(f"- {tip}")
        else:
            st.success(
                f"No heavy-rainfall alert. Highest daily forecast is {alert['worst_mm']} mm, "
                f"below the {alert_threshold} mm/day limit.",
                icon=":material/check_circle:",
            )
        with st.container(border=True):
            _rainfall_email_panel(place, alert, forecast["fetched_at"], demo)

    with tabs[2]:
        st.markdown("**Hourly forecast table**")
        st.dataframe(
            df, hide_index=True, width="stretch",
            column_config={
                "time": st.column_config.DatetimeColumn("Time", format="YYYY-MM-DD HH:mm"),
                "rain_mm": st.column_config.NumberColumn("Rainfall (mm)", format="%.2f"),
                "rain_prob_pct": st.column_config.ProgressColumn("Rain probability (%)", min_value=0, max_value=100, format="%d"),
            },
        )
        with st.expander("Preview raw forecast response (first 6 entries)"):
            st.write({k: v[:6] for k, v in forecast["hourly"].items()})

    st.divider()
    _render_handoff_banner(
        "Next in pipeline: Elevation Analysis",
        f"Forecast peak ({result['basis_mm']} mm on {result['basis_date']}) is saved and linked to "
        "Elevation, Surface, and Drainage modules. Inspect low-lying terrain and flow sinks next.",
        target_key="elevation", target_label="Open Elevation Analysis",
    )


# ======================= Features 3-5: shared helpers =======================
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

SURFACES = ["Rooftops", "Roads & Pavements", "Concrete", "Gardens & Open Soil"]
RUNOFF_C = {
    "Rooftops": (0.90, 0.975),
    "Roads & Pavements": (0.90, 0.975),
    "Concrete": (0.90, 0.975),
    "Gardens & Open Soil": (0.30, 0.425),
}
SURF_COLORS = {
    "Rooftops": [239, 108, 0, 210],
    "Roads & Pavements": [69, 90, 100, 220],
    "Concrete": [176, 190, 197, 200],
    "Gardens & Open Soil": [67, 160, 71, 190],
}
SAMPLE_AREAS_HA = {"Rooftops": 2.0, "Roads & Pavements": 1.5, "Concrete": 0.5, "Gardens & Open Soil": 1.0}

HIGHWAY_WIDTH_M = {
    "motorway": 14, "trunk": 12, "primary": 10, "secondary": 8, "tertiary": 7,
    "residential": 5.5, "unclassified": 5, "living_street": 5, "service": 3.5,
    "pedestrian": 3, "track": 3, "cycleway": 2, "footway": 1.5, "steps": 1.5, "path": 1,
}
SKIP_HIGHWAY = {"proposed", "construction", "razed", "abandoned"}
PAVED = {"paved", "asphalt", "concrete", "concrete:plates", "concrete:lanes", "paving_stones", "sett", "cobblestone", "metal"}
GREEN_LEISURE = {"park", "garden", "playground", "recreation_ground", "pitch", "nature_reserve"}
GREEN_LANDUSE = {"grass", "forest", "meadow", "recreation_ground", "village_green", "orchard", "farmland", "cemetery", "allotments", "greenfield", "flowerbed"}
GREEN_NATURAL = {"wood", "grassland", "scrub", "wetland", "heath"}


class OSMError(Exception):
    """Raised when OpenStreetMap data cannot be fetched."""


def zone_bounds(lat, lon, radius_km):
    half_lat = radius_km / KM_PER_DEG
    half_lon = radius_km / (KM_PER_DEG * max(math.cos(math.radians(lat)), 0.01))
    return lat - half_lat, lon - half_lon, lat + half_lat, lon + half_lon


def _xy(pts, lat0, lon0):
    a = np.asarray(pts, float)
    x = (a[:, 0] - lon0) * KM_PER_DEG * 1000 * math.cos(math.radians(lat0))
    y = (a[:, 1] - lat0) * KM_PER_DEG * 1000
    return x, y


def _poly_area(pts, lat0, lon0):
    x, y = _xy(pts, lat0, lon0)
    return float(0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _line_len(pts, lat0, lon0):
    x, y = _xy(pts, lat0, lon0)
    return float(np.hypot(np.diff(x), np.diff(y)).sum())


def _num(v):
    try:
        return float(str(v).replace(",", ".").split()[0])
    except (ValueError, IndexError):
        return None


def fetch_osm_elements(lat, lon, radius_km):
    s, w, n, e = zone_bounds(lat, lon, radius_km)
    b = f"({s:.6f},{w:.6f},{n:.6f},{e:.6f})"
    query = (
        '[out:json][timeout:60];('
        f'way["building"]{b};way["highway"]{b};way["area:highway"]{b};way["place"="square"]{b};'
        f'way["amenity"="parking"]{b};'
        f'way["leisure"~"^({"|".join(GREEN_LEISURE)})$"]{b};'
        f'way["landuse"~"^({"|".join(GREEN_LANDUSE)}|garages)$"]{b};'
        f'way["natural"~"^({"|".join(GREEN_NATURAL)})$"]{b};'
        f'way["waterway"~"^(drain|ditch|stream|river|canal)$"]{b};'
        ');out geom;'
    )
    last = "Could not reach the map-data service."
    for url in OVERPASS_URLS:
        try:
            resp = requests.post(url, data={"data": query}, timeout=75)
        except requests.Timeout:
            last = "The map-data service took too long to respond. Try a smaller radius."
            continue
        except requests.RequestException:
            last = "Could not connect to the map-data service. Check your internet."
            continue
        if resp.status_code in (429, 503, 504):
            last = "The map-data service is busy. Wait a minute and retry."
            continue
        if resp.status_code != 200:
            last = f"Map-data service returned an error (code {resp.status_code})."
            continue
        try:
            return resp.json().get("elements", [])
        except ValueError:
            last = "Map-data service sent an unreadable response."
    raise OSMError(last)


def _area_category(tags):
    paved = tags.get("surface") in PAVED
    if tags.get("amenity") == "parking" or tags.get("landuse") == "garages":
        return "concrete"
    if "highway" in tags or "area:highway" in tags or tags.get("place") == "square":
        return "concrete"
    if tags.get("leisure") in GREEN_LEISURE:
        return "concrete" if paved else "green"
    if tags.get("landuse") in GREEN_LANDUSE or tags.get("natural") in GREEN_NATURAL:
        return "green"
    return "concrete" if paved else None


def parse_osm(elements, lat0, lon0):
    out = {"roofs": [], "roads": [], "concrete": [], "green": [], "drains": []}
    for el in elements:
        if el.get("type") != "way":
            continue
        tags, geom = el.get("tags", {}), el.get("geometry") or []
        if len(geom) < 2:
            continue
        pts = [[g["lon"], g["lat"]] for g in geom]
        closed = len(pts) >= 4 and pts[0] == pts[-1]
        if "waterway" in tags:
            out["drains"].append({
                "path": pts, "type": tags["waterway"], "name": tags.get("name", ""),
                "length_m": _line_len(pts, lat0, lon0),
            })
        elif "building" in tags:
            if closed:
                out["roofs"].append({"polygon": pts, "area_m2": _poly_area(pts, lat0, lon0)})
        elif "highway" in tags and not (tags.get("area") == "yes" and closed):
            h = tags["highway"]
            if h in SKIP_HIGHWAY:
                continue
            width = _num(tags.get("width")) or HIGHWAY_WIDTH_M.get(h, 4.0)
            length = _line_len(pts, lat0, lon0)
            out["roads"].append({"path": pts, "type": h, "width": width, "length_m": length, "area_m2": length * width})
        elif closed:
            cat = _area_category(tags)
            if cat:
                out[cat].append({"polygon": pts, "area_m2": _poly_area(pts, lat0, lon0)})
    return out


@st.cache_data(show_spinner=False, ttl=3600)
def load_osm(lat, lon, radius_km):
    return parse_osm(fetch_osm_elements(lat, lon, radius_km), lat, lon)


def make_demo_drains(lat, lon, radius_km):
    s, w, n, e = zone_bounds(lat, lon, radius_km)
    pt = lambda fx, fy: [w + (e - w) * fx, s + (n - s) * fy]
    lines = [
        ([pt(0, .85), pt(1, .85)], "drain"),
        ([pt(0, .6), pt(.7, .6)], "drain"),
        ([pt(.25, 0), pt(.25, 1)], "ditch"),
        ([pt(0, .2), pt(.45, .2)], "drain"),
    ]
    return [{"path": p, "type": t, "name": "", "length_m": _line_len(p, lat, lon)} for p, t in lines]


def drain_density_grid(drains, lat, lon, radius_km, n):
    s, w, nn, e = zone_bounds(lat, lon, radius_km)
    length_m = np.zeros((n, n))
    cell_m = 2 * radius_km * 1000 / n
    for d in drains:
        p = np.asarray(d["path"], float)
        for a, b in zip(p[:-1], p[1:]):
            dx = (b[0] - a[0]) * KM_PER_DEG * 1000 * math.cos(math.radians(lat))
            dy = (b[1] - a[1]) * KM_PER_DEG * 1000
            seg_m = math.hypot(dx, dy)
            parts = max(1, math.ceil(seg_m / (cell_m / 4)))
            for k in range(parts):
                mid = a + (b - a) * (k + 0.5) / parts
                ix = int(np.clip((mid[0] - w) / (e - w) * n, 0, n - 1))
                iy = int(np.clip((mid[1] - s) / (nn - s) * n, 0, n - 1))
                length_m[iy, ix] += seg_m / parts
    cell_km2 = (2 * radius_km / n) ** 2
    return length_m / 1000 / cell_km2


def get_rain(selected: dict, demo: bool):
    place = label(selected)
    res, summ = st.session_state.get("assessment"), st.session_state.get("summary")
    if res and summ and st.session_state.get("assessment_place") == place:
        return {"daily_mm": float(res["basis_mm"]), "hourly_mm": float(summ["max_hourly_mm"]),
                "source": "Rainfall Forecast feature (wettest forecast day)"}
    try:
        fc = make_demo_forecast(3) if demo else _cached_forecast(selected["latitude"], selected["longitude"], 3)
        sm = summarize(build_dataframe(fc))
        return {"daily_mm": float(sm["max_daily_mm"]), "hourly_mm": float(sm["max_hourly_mm"]),
                "source": "sample forecast (demo)" if demo else "live 3-day forecast (wettest day)"}
    except (ForecastError, ProcessingError):
        return None


def _stored(key: str, place: str):
    d = st.session_state.get(key)
    return d if d and d.get("place") == place else None


# ======================= Feature 3: Surface Characteristics =======================
def classify_surfaces(geo: dict, area_total_m2: float, paved_share: float) -> pd.DataFrame:
    roof = sum(r["area_m2"] for r in geo["roofs"])
    road = sum(r["area_m2"] for r in geo["roads"])
    conc = sum(r["area_m2"] for r in geo["concrete"])
    green = sum(r["area_m2"] for r in geo["green"])
    mapped = roof + road + conc + green
    scale = min(1.0, area_total_m2 / mapped) if mapped > 0 else 1.0
    roof, road, conc, green = (v * scale for v in (roof, road, conc, green))
    rest = max(area_total_m2 - mapped * scale, 0.0)
    rows = [
        ("Rooftops", roof, 0.0),
        ("Roads & Pavements", road, 0.0),
        ("Concrete", conc, rest * paved_share),
        ("Gardens & Open Soil", green, rest * (1 - paved_share)),
    ]
    df = pd.DataFrame(rows, columns=["Surface", "Mapped (m²)", "Assumed (m²)"])
    df["Area (m²)"] = df["Mapped (m²)"] + df["Assumed (m²)"]
    return df


def surface_runoff(areas_m2: dict, C: dict, P_mm: float) -> pd.DataFrame:
    rows = []
    for s in SURFACES:
        A, c = float(areas_m2[s]), float(C[s])
        rows.append({
            "Surface": s, "Area (m²)": A, "Area (ha)": A / 1e4, "C": c,
            "Runoff (m³)": P_mm * A * c / 1000, "Infiltrated (m³)": P_mm * A * (1 - c) / 1000,
        })
    df = pd.DataFrame(rows)
    df["Area share (%)"] = df["Area (m²)"] / max(df["Area (m²)"].sum(), 1e-9) * 100
    df["Runoff share (%)"] = df["Runoff (m³)"] / max(df["Runoff (m³)"].sum(), 1e-9) * 100
    df["Runoff (litres)"] = df["Runoff (m³)"] * 1000
    return df


def _poly_layer(items, name, color, cap=6000):
    data = [{"polygon": it["polygon"], "kind": name, "info": f"{it['area_m2']:,.0f} m²", "color": color}
            for it in items[:cap]]
    return pdk.Layer(
        "PolygonLayer", data, get_polygon="polygon", get_fill_color="color",
        get_line_color=[255, 255, 255, 45], line_width_min_pixels=1, pickable=True,
    )


def render_surface(selected: dict, demo: bool):
    sb = st.sidebar
    sb.subheader(":material/layers: Surface Settings")
    place, lat, lon = label(selected), selected["latitude"], selected["longitude"]
    OSM, MAN = "OpenStreetMap (automatic)", "Manual entry"
    source = "Demo" if demo else sb.radio("Surface data source", [OSM, MAN])
    radius_km = sb.slider("Area radius (km)", 0.2, 1.5, 0.5, 0.1, disabled=source != OSM)
    paved_share = sb.slider("Unmapped land that is paved (%)", 0, 100, 40, 5, disabled=source != OSM) / 100
    with sb.expander("Runoff coefficients (C)", expanded=False):
        extreme = st.checkbox("Extreme storm (≥ 25-year): use adjusted C", value=False)
        C = {s: st.number_input(f"C - {s}", 0.0, 1.0, RUNOFF_C[s][1 if extreme else 0], 0.01, key=f"c_{s}_{extreme}")
             for s in SURFACES}

    _render_module_header(
        "Surface Characteristics Analysis",
        "Land-cover classification, composite runoff coefficient (C), and volume estimation (V = P × A × C ÷ 1000).",
        demo,
    )

    rain = get_rain(selected, demo)
    with st.container(border=True):
        st.markdown("**1. Design rainfall & surface areas**")
        P = st.number_input("Design rainfall depth P for one event / day (mm)", 0.0, 1000.0,
                            float(rain["daily_mm"]) if rain else 64.5, 0.5)
        st.caption(f"Default taken from: {rain['source']}." if rain else "Forecast unavailable - enter rainfall manually.")
        if P == 0:
            st.warning("No rain is forecast, so runoff will be 0. Enter a design rainfall to test a storm.")

        geo = None
        if source == OSM:
            try:
                with st.spinner("Downloading buildings, roads and land cover from OpenStreetMap..."):
                    geo = load_osm(lat, lon, radius_km)
            except OSMError as err:
                st.error(f"{err} You can switch to **Manual entry** in the sidebar.")
                return
            area_total = (2 * radius_km * 1000) ** 2
            area_df = classify_surfaces(geo, area_total, paved_share)
            if area_df["Mapped (m²)"].sum() <= 0:
                st.warning("OpenStreetMap has no mapped buildings or roads here. Use **Manual entry** instead.")
                return
            areas = dict(zip(area_df["Surface"], area_df["Area (m²)"]))
        else:
            if demo:
                st.info("Demo: the 5-hectare dense Kalyan block from the Drainage reference document.")
            cols = st.columns(4)
            ha = {s: cols[i].number_input(f"{s} (ha)", 0.0, 10000.0, SAMPLE_AREAS_HA[s], 0.1, key=f"ha_{s}", disabled=demo)
                  for i, s in enumerate(SURFACES)}
            areas = {s: v * 1e4 for s, v in ha.items()}
            area_df = pd.DataFrame({
                "Surface": SURFACES, "Mapped (m²)": [areas[s] for s in SURFACES],
                "Assumed (m²)": 0.0, "Area (m²)": [areas[s] for s in SURFACES],
            })
            area_total = sum(areas.values())

    if area_total <= 0:
        st.warning("Total area is 0. Enter at least one surface area.")
        return

    res = surface_runoff(areas, C, P)
    tot_A, tot_V = res["Area (m²)"].sum(), res["Runoff (m³)"].sum()
    c_comp = float((res["Area (m²)"] * res["C"]).sum() / tot_A)
    roof_pct = float(res.loc[res["Surface"] == "Rooftops", "Area share (%)"].iloc[0])
    open_pct = float(res.loc[res["Surface"] == "Gardens & Open Soil", "Area share (%)"].iloc[0])
    st.session_state["surface"] = {
        "place": place, "df": res, "A_total_m2": tot_A, "c_comp": c_comp,
        "P_mm": P, "total_runoff_L": tot_V * 1000, "roof_pct": roof_pct, "open_pct": open_pct,
    }

    m = st.columns(4)
    _metric_card(m[0], "Total area", f"{tot_A / 1e4:,.2f} ha")
    _metric_card(m[1], "Composite C", f"{c_comp:.3f}", delta="Adjusted extreme" if extreme else "Standard storm", delta_color="off")
    _metric_card(m[2], "Total runoff", f"{tot_V:,.0f} m³", delta=f"{tot_V * 1000:,.0f} L", delta_color="off")
    _metric_card(m[3], "Impermeable share", f"{100 - open_pct:.0f}%", delta=f"Rooftops {roof_pct:.0f}%", delta_color="off")

    tabs = st.tabs([":material/map: Surface Map", ":material/bar_chart: Areas & Runoff", ":material/description: Report"])
    with tabs[0]:
        if geo is None:
            st.info("The surface map needs the **OpenStreetMap** data source (not manual / demo mode).")
        else:
            layers = [
                _poly_layer(geo["green"], "Garden / open soil", SURF_COLORS["Gardens & Open Soil"]),
                _poly_layer(geo["concrete"], "Concrete / paved", SURF_COLORS["Concrete"]),
                pdk.Layer(
                    "PathLayer",
                    [{"path": r["path"], "width": r["width"], "kind": "Road: " + r["type"], "info": f"width ≈ {r['width']:g} m"}
                     for r in geo["roads"]],
                    get_path="path", get_color=SURF_COLORS["Roads & Pavements"], get_width="width",
                    width_units="meters", width_min_pixels=1, pickable=True,
                ),
                _poly_layer(geo["roofs"], "Rooftop", SURF_COLORS["Rooftops"]),
            ]
            with st.container(border=True):
                st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=_view(lat, lon, radius_km), map_style=None, tooltip={"text": "{kind}\n{info}"}))

    with tabs[1]:
        c1, c2 = st.columns(2)
        fig = go.Figure(go.Pie(
            labels=res["Surface"], values=res["Area (m²)"], hole=0.55, sort=False,
            marker=dict(colors=[f"rgb({v[0]},{v[1]},{v[2]})" for v in SURF_COLORS.values()]),
        ))
        _style_fig(fig, title="Share of area", height=350)
        c1.plotly_chart(fig, width="stretch")

        fig = go.Figure()
        fig.add_bar(x=res["Surface"], y=res["Runoff (m³)"], name="Runoff", marker_color="#ef4444")
        fig.add_bar(x=res["Surface"], y=res["Infiltrated (m³)"], name="Soaks into ground", marker_color="#22c55e")
        _style_fig(fig, title=f"Where {P:g} mm of rain goes", yaxis_title="m³", height=350, barmode="stack")
        c2.plotly_chart(fig, width="stretch")

    with tabs[2]:
        show = res[["Surface", "Area (ha)", "Area share (%)", "C", "Runoff (m³)", "Runoff (litres)", "Runoff share (%)"]].round(3)
        st.dataframe(show, hide_index=True, width="stretch")
        st.download_button("Download surface report (CSV)", show.to_csv(index=False), file_name="surface_runoff_report.csv", mime="text/csv")

    st.divider()
    _render_handoff_banner(
        "Next in pipeline: Drainage Infrastructure",
        f"Composite C ({c_comp:.3f}), rooftop share ({roof_pct:.0f}%), open ground ({open_pct:.0f}%), and "
        f"runoff volume ({tot_V * 1000:,.0f} L) are ready to feed Drainage, Water Storage, and Collection Estimation.",
        target_key="drainage", target_label="Open Drainage Analysis",
    )


# ======================= Feature 4: Drainage Infrastructure =======================
DRAIN_SHAPES = ["Rectangular", "Trapezoidal", "Circular"]
DR_WATCH, DR_OVER = 0.80, 1.00
MCDA_W = {
    "Drainage deficit": 0.25, "Rainfall potential": 0.20, "Runoff imperviousness": 0.20,
    "Terrain slope": 0.15, "Open space & soil": 0.20,
}
COL = {
    "seg": "Segment", "shape": "Shape", "b": "Width / dia (m)", "H": "Depth H (m)",
    "z": "Side slope z", "S": "Slope S", "n": "Manning n", "silt": "Silt depth (m)",
    "A": "Catchment (ha)", "il": "Invert level (m)",
}


def drain_capacity(shape, b, H, z, S, n, silt=0.0):
    if shape == "Circular":
        H = b
    if min(b, H, S, n) <= 0:
        return None
    zero = {"y": 0.0, "A": 0.0, "P": 0.0, "R": 0.0, "V": 0.0, "Q": 0.0}
    if shape == "Circular":
        y = max(0.8 * b - silt, 0.0)
        if y <= 0:
            return zero
        th = 2 * math.acos(1 - 2 * min(y / b, 1.0))
        A, P = b * b / 8 * (th - math.sin(th)), b * th / 2
    else:
        y = max(H - max(0.30, 0.30 * H) - silt, 0.0)
        if y <= 0:
            return zero
        A, P = (b * y, b + 2 * y) if shape == "Rectangular" else ((b + z * y) * y, b + 2 * y * math.sqrt(1 + z * z))
    R = A / P
    V = R ** (2 / 3) * math.sqrt(S) / n
    return {"y": y, "A": A, "P": P, "R": R, "V": V, "Q": A * V}


def peak_runoff(c, i_mm_hr, area_ha):
    return c * i_mm_hr * area_ha / 360


def shave_loop(q_runoff, q_cap, i, c_rwh, a_max_ha, step=0.05):
    if q_cap <= 0:
        return None, float("inf")
    a = 0.0
    while a <= a_max_ha + 1e-9:
        q_net = max(0.0, q_runoff - peak_runoff(c_rwh, i, a))
        if q_net / q_cap <= DR_OVER:
            return a, q_net / q_cap
        a += step
    return None, max(0.0, q_runoff - peak_runoff(c_rwh, i, a_max_ha)) / q_cap


def mcda_scores(dr, daily_mm, c_comp, slope_pct, open_pct):
    clip = lambda v: float(np.clip(v, 0, 100))
    return {
        "Drainage deficit": clip((dr - DR_WATCH) / (1.5 - DR_WATCH) * 100),
        "Rainfall potential": clip(daily_mm / 152 * 100),
        "Runoff imperviousness": clip((c_comp - 0.10) / (0.85 - 0.10) * 100),
        "Terrain slope": 100.0 if slope_pct <= 4 else clip((15 - slope_pct) / (15 - 4) * 100),
        "Open space & soil": clip(open_pct / 30 * 100),
    }


def route_actions(dr, backflow, zone_gap, roof_pct, slope_pct, open_pct):
    acts = []
    if backflow:
        acts.append("O1: backflow - flap / non-return gates or detention basin")
    if zone_gap:
        acts.append("O1: coverage gap - add drains, desilt, or build a detention basin")
    if dr < DR_WATCH:
        acts.append("O4: standard conservation RWH")
    else:
        rooftop_ok, pit_ok = roof_pct >= 25, (slope_pct <= 4 and open_pct >= 10)
        if rooftop_ok:
            acts.append("O2: rooftop RWH storage tanks")
        if pit_ok:
            acts.append("O3: recharge pits / trenches / bioswales")
        if dr > DR_OVER and not (rooftop_ok or pit_ok):
            acts.append("O1: civic drain upgrade or desilting")
    return "; ".join(acts) if acts else "No action flagged"


def _default_segments(area_ha):
    return pd.DataFrame([
        {COL["seg"]: "Roadside box drain (clean)", COL["shape"]: "Rectangular", COL["b"]: 1.0, COL["H"]: 1.0, COL["z"]: 0.0, COL["S"]: 0.002, COL["n"]: 0.015, COL["silt"]: 0.0, COL["A"]: area_ha, COL["il"]: None},
        {COL["seg"]: "Same drain, silted", COL["shape"]: "Rectangular", COL["b"]: 1.0, COL["H"]: 1.0, COL["z"]: 0.0, COL["S"]: 0.002, COL["n"]: 0.025, COL["silt"]: 0.0, COL["A"]: area_ha, COL["il"]: None},
        {COL["seg"]: "Circular culvert", COL["shape"]: "Circular", COL["b"]: 0.9, COL["H"]: 0.9, COL["z"]: 0.0, COL["S"]: 0.004, COL["n"]: 0.013, COL["silt"]: 0.0, COL["A"]: 3.0, COL["il"]: None},
    ])


@st.fragment
def _drainage_mcda_panel(out: pd.DataFrame) -> None:
    pick = st.selectbox("Segment for the site-suitability breakdown", out["Segment"].tolist(), key="mcda_seg_pick")
    sc = out.loc[out["Segment"] == pick, "_scores"].iloc[0]
    total_score = sum(MCDA_W[k] * sc[k] for k in MCDA_W)
    fig = go.Figure(go.Bar(
        x=list(MCDA_W), y=[MCDA_W[k] * sc[k] for k in MCDA_W],
        marker_color="#22c55e", text=[f"{MCDA_W[k] * sc[k]:.1f}" for k in MCDA_W], textposition="outside",
    ))
    _style_fig(fig, title=f"RWH suitability score = {total_score:.1f} / 100", yaxis_title="Weighted points", height=340)
    st.plotly_chart(fig, width="stretch")


def render_drainage(selected: dict, demo: bool):
    sb = st.sidebar
    sb.subheader(":material/waves: Drainage Settings")
    place, lat, lon = label(selected), selected["latitude"], selected["longitude"]
    radius_km = sb.slider("Area radius (km)", 0.2, 1.5, 0.5, 0.1, key="drain_radius", disabled=demo)
    grid_n = sb.select_slider("Sub-zones per side (coverage check)", options=[3, 4, 5, 6], value=4)
    dd_min = sb.number_input("Low drainage density below (km/km²)", 0.1, 20.0, 1.0, 0.1)

    rain = get_rain(selected, demo)
    with sb.expander("Storm parameters", expanded=True):
        preset = st.radio("Rainfall intensity i", ["Forecast peak hour", "Moderate cloudburst (75 mm/hr)", "Severe cloudburst (100 mm/hr)", "Custom"])
        if preset == "Forecast peak hour":
            i_mm = rain["hourly_mm"] if rain and rain["hourly_mm"] > 0 else 75.0
        elif preset.startswith("Moderate"):
            i_mm = 75.0
        elif preset.startswith("Severe"):
            i_mm = 100.0
        else:
            i_mm = st.number_input("Custom intensity (mm/hr)", 1.0, 500.0, 60.0, 5.0)
        t_hr = st.number_input("Storm duration (hours)", 0.25, 24.0, 1.0, 0.25)

    with sb.expander("Backflow check & RWH", expanded=False):
        use_mwl = st.checkbox("Compare drain invert with river / lake level", False)
        mwl = st.number_input("Max water level of receiving water (m)", value=0.0, disabled=not use_mwl)
        c_rwh = st.number_input("Rooftop runoff coefficient", 0.1, 1.0, 0.85, 0.05)
        eta = st.slider("Collection efficiency η", 0.75, 0.90, 0.85, 0.01)

    _render_module_header("Drainage Infrastructure Analysis", "CPHEEO Rational Method + Manning's equation, coverage density checks, and RWH peak shaving.", demo)

    drains, inv_ok = [], True
    if demo:
        drains = make_demo_drains(lat, lon, radius_km)
        st.info("Demo: synthetic drain network (the south-east corner has no drains on purpose).")
    else:
        try:
            with st.spinner("Downloading drains from OpenStreetMap..."):
                drains = load_osm(lat, lon, radius_km)["drains"]
        except OSMError as err:
            inv_ok = False
            st.warning(f"{err} Drain inventory is unavailable - the capacity check below still works.")

    area_km2 = (2 * radius_km) ** 2
    terrain = _stored("terrain", place)
    zone_gap = False

    if inv_ok:
        with st.expander("1. Drainage locations and density map", expanded=True):
            total_km = sum(d["length_m"] for d in drains) / 1000
            dd = total_km / area_km2
            dd_grid = drain_density_grid(drains, lat, lon, radius_km, grid_n)
            n_low = int((dd_grid < dd_min).sum())
            zone_gap = dd < dd_min or (bool(terrain and terrain["sink_count"] > 0) and n_low > 0)

            m = st.columns(4)
            _metric_card(m[0], "Drains mapped", f"{len(drains)}")
            _metric_card(m[1], "Total drain length", f"{total_km:.2f} km")
            _metric_card(m[2], "Drainage density D_d", f"{dd:.2f} km/km²")
            _metric_card(m[3], "Sub-zones below limit", f"{n_low} of {grid_n * grid_n}")

    surf = _stored("surface", place)
    with st.expander("Catchment characteristics (taken from Surface analysis - editable)", expanded=surf is None):
        c1, c2, c3, c4 = st.columns(4)
        c_comp = c1.number_input("Composite runoff coeff C", 0.05, 1.0, round(surf["c_comp"], 3) if surf else 0.73, 0.01, key=f"d_c_{surf is not None}")
        roof_pct = c2.number_input("Rooftop share (%)", 0.0, 100.0, round(surf["roof_pct"], 1) if surf else 40.0, 1.0, key=f"d_r_{surf is not None}")
        open_pct = c3.number_input("Open ground share (%)", 0.0, 100.0, round(surf["open_pct"], 1) if surf else 10.0, 1.0, key=f"d_o_{surf is not None}")
        slope_default = (math.tan(math.radians(terrain["mean_slope"])) * 100) if terrain else 2.0
        slope_pct = c4.number_input("Ground slope (%)", 0.0, 100.0, round(slope_default, 1), 0.5, key=f"d_s_{terrain is not None}")
    P_daily = rain["daily_mm"] if rain and rain["daily_mm"] > 0 else 100.0

    with st.container(border=True):
        st.markdown("**2. Drain segments (editable)**")
        seg = st.data_editor(
            _default_segments(5.0 if not surf else round(min(5.0, surf["A_total_m2"] / 1e4), 2)),
            num_rows="dynamic", hide_index=True, width="stretch", key="drain_segments",
        )

    rows = []
    for _, r in seg.iterrows():
        try:
            shape = r[COL["shape"]]
            vals = [float(r[COL[k]]) for k in ("b", "H", "z", "S", "n", "silt", "A")]
        except (TypeError, ValueError, KeyError):
            continue
        if shape not in DRAIN_SHAPES or any(math.isnan(v) for v in vals):
            continue
        b, H, z, S, n, silt, A = vals
        cap = drain_capacity(shape, b, H, z, S, n, silt)
        if cap is None or A <= 0:
            continue
        q_run = peak_runoff(c_comp, i_mm, A)
        dr = q_run / cap["Q"] if cap["Q"] > 0 else 99.0
        status = "Adequate" if dr < DR_WATCH else "Watch zone" if dr <= DR_OVER else "Overloaded"
        q_exc = max(0.0, q_run - cap["Q"])
        il = r.get(COL["il"])
        backflow = bool(use_mwl and il is not None and pd.notna(il) and float(il) < mwl)
        a_rwh, dr_new = shave_loop(q_run, cap["Q"], i_mm, c_rwh, A)
        roof_avail = A * roof_pct / 100
        sc = mcda_scores(dr, P_daily, c_comp, slope_pct, open_pct)
        score = sum(MCDA_W[k] * sc[k] for k in MCDA_W)
        rows.append({
            "Segment": r[COL["seg"]], "Q runoff (m³/s)": q_run, "Q capacity (m³/s)": cap["Q"],
            "Velocity (m/s)": cap["V"], "DR": dr, "Status": status, "Excess volume (m³)": q_exc * t_hr * 3600,
            "Backflow": "YES" if backflow else "no",
            "RWH area to fix (ha)": a_rwh if a_rwh is not None else float("nan"),
            "DR after RWH": dr_new, "Roof area available (ha)": roof_avail,
            "Harvest per event (L)": roof_avail * 1e4 * P_daily * c_rwh * eta,
            "RWH suitability (0-100)": score,
            "Actions": route_actions(dr, backflow, zone_gap, roof_pct, slope_pct, open_pct),
            "_scores": sc, "_Q": q_run, "_Qc": cap["Q"], "_conveyed": min(q_run, cap["Q"]) * t_hr * 3600 * 1000,
        })
    if not rows:
        st.warning("Enter at least one complete, valid drain segment in the table.")
        return

    out = pd.DataFrame(rows)
    st.session_state["drainage"] = {
        "place": place, "conveyed_L": float(out["_conveyed"].sum()),
        "worst_dr": float(out["DR"].max()), "excess_m3": float(out["Excess volume (m³)"].sum()),
        "i_mm": i_mm, "t_hr": t_hr, "zone_gap": zone_gap,
    }

    tabs = st.tabs([":material/compare_arrows: Demand vs Capacity", ":material/water_drop: RWH Relief & Site Score", ":material/table_chart: Full Table"])
    with tabs[0]:
        fig = go.Figure(go.Bar(x=out["Segment"], y=out["DR"], text=out["DR"].round(2), textposition="outside"))
        _style_fig(fig, title="Demand-to-capacity ratio (DR)", height=360)
        st.plotly_chart(fig, width="stretch")
    with tabs[1]:
        _drainage_mcda_panel(out)
    with tabs[2]:
        full = out.drop(columns=[c for c in out.columns if c.startswith("_")])
        st.dataframe(full.round(3), hide_index=True, width="stretch")
        st.download_button("Download drainage report (CSV)", full.to_csv(index=False), file_name="drainage_report.csv", mime="text/csv")

    st.divider()
    _render_handoff_banner(
        "Next in pipeline: Water Storage Capacity",
        f"Conveyed storm volume ({float(out['_conveyed'].sum()):,.0f} L over {t_hr:g} h) is saved as diverted flow (D).",
        target_key="storage", target_label="Open Storage Capacity",
    )


# ======================= Feature 5: Water Storage Capacity =======================
def storage_calc(tanks: pd.DataFrame, R_L: float, D_L: float, eta: float) -> dict:
    T = float(tanks["capacity"].sum())
    W0 = float(tanks["water"].sum())
    E = T - W0
    H = max(R_L - D_L, 0.0) * eta
    W = min(H, E)
    U = (W0 + W) / T * 100 if T > 0 else 0.0
    A = max(0.0, H - E)
    return {"T": T, "W0": W0, "E": E, "R": R_L, "D": D_L, "eta": eta, "H": H, "W": W, "U": U, "A": A,
            "U_before": W0 / T * 100 if T > 0 else 0.0, "overflow": H - W}


def render_storage(selected: dict, demo: bool):
    sb = st.sidebar
    sb.subheader(":material/water: Storage Settings")
    place = label(selected)
    eta = sb.slider("Collection efficiency η", 0.50, 1.00, 0.80, 0.05)
    d_mode = sb.radio("Runoff diverted away from harvesting (D)", ["None (D = 0)", "From drainage analysis", "Manual"])
    tank_size = sb.number_input("Standard tank size for suggestions (litres)", 500.0, 1e6, 5000.0, 500.0)

    _render_module_header("Water Storage Capacity Analysis", "Event harvest balance, empty tank capacity check, utilization ratio, and additional tank sizing.", demo)

    surf = _stored("surface", place)
    if surf:
        chosen = _multi_pills("Surfaces that feed the tanks", SURFACES, default=SURFACES, key="storage_surfaces")
        sel = surf["df"][surf["df"]["Surface"].isin(chosen)]
        R_L = float(sel["Runoff (litres)"].sum())
    else:
        rain = get_rain(selected, demo)
        c1, c2, c3 = st.columns(3)
        A_m2 = c1.number_input("Catchment area (m²)", 1.0, 1e8, 1000.0, 100.0)
        C_in = c2.number_input("Runoff coefficient C", 0.05, 1.0, 0.85, 0.05)
        P_in = c3.number_input("Rainfall (mm)", 0.0, 1000.0, float(rain["daily_mm"]) if rain else 64.5, 0.5)
        R_L = P_in * A_m2 * C_in

    D_L = 0.0
    if d_mode == "From drainage analysis":
        dr = _stored("drainage", place)
        if dr:
            D_L = dr["conveyed_L"]
    elif d_mode == "Manual":
        D_L = st.number_input("Diverted volume D (litres)", 0.0, 1e12, 0.0, 100.0)
    D_L = min(D_L, R_L)

    tanks_in = st.data_editor(
        pd.DataFrame({"Tank": ["Tank 1", "Tank 2"], "Capacity (L)": [10000.0, 5000.0], "Water now (L)": [2000.0, 0.0]}),
        num_rows="dynamic", hide_index=True, width="stretch", key="tank_table",
    )
    tanks = pd.DataFrame({
        "name": tanks_in["Tank"].fillna("Tank").astype(str),
        "capacity": pd.to_numeric(tanks_in["Capacity (L)"], errors="coerce").fillna(0.0),
        "water": pd.to_numeric(tanks_in["Water now (L)"], errors="coerce").fillna(0.0),
    })
    tanks = tanks[tanks["capacity"] > 0].reset_index(drop=True)
    if tanks.empty:
        st.warning("Add at least one tank with a capacity above 0 litres.")
        return
    tanks["water"] = tanks["water"].clip(upper=tanks["capacity"])

    r = storage_calc(tanks, R_L, D_L, eta)
    st.session_state["storage"] = {"place": place, **r}

    m = st.columns(5)
    _metric_card(m[0], "Total capacity (T)", f"{r['T']:,.0f} L")
    _metric_card(m[1], "Water stored (W₀)", f"{r['W0']:,.0f} L")
    _metric_card(m[2], "Empty capacity (E)", f"{r['E']:,.0f} L")
    _metric_card(m[3], "Harvestable (H)", f"{r['H']:,.0f} L")
    _metric_card(m[4], "Utilization (U)", f"{r['U']:.1f}%", delta=f"{r['U'] - r['U_before']:+.1f} pts", delta_color="off")

    if r["A"] > 0:
        st.warning(f"Additional storage required: **{r['A']:,.0f} L** (~{math.ceil(r['A'] / tank_size)} tank(s) of {tank_size:,.0f} L).")

    rep = pd.DataFrame({
        "Item": ["T", "W0", "E", "R", "D", "eta", "H", "W", "U", "A", "overflow"],
        "Value": [r["T"], r["W0"], r["E"], r["R"], r["D"], r["eta"], r["H"], r["W"], r["U"], r["A"], r["overflow"]],
    }).round(2)
    st.dataframe(rep, hide_index=True, width="stretch")
    st.download_button("Download storage report (CSV)", rep.to_csv(index=False), file_name="storage_report.csv", mime="text/csv")

    st.divider()
    _render_handoff_banner(
        "Next in pipeline: RWH Location Identification",
        f"Storage shortfall ({r['A']:,.0f} L) and harvestable volume ({r['H']:,.0f} L) are saved and linked to Feature 6.",
        target_key="rwh", target_label="Open RWH Locations",
    )


# ======================= Feature 6: RWH Location Identification (Part 1) =======================
RWH_TYPES = ["Rooftop", "Open Space", "Groundwater Recharge", "Collection Point"]

RWH_COLORS = {
    "Rooftop": [249, 115, 22, 225],
    "Open Space": [34, 197, 94, 215],
    "Groundwater Recharge": [56, 189, 248, 225],
    "Collection Point": [168, 85, 247, 230],
}

RWH_DEFAULT_WEIGHTS = {
    "Available area": 0.20,
    "Soil infiltration": 0.20,
    "Rainfall potential": 0.15,
    "Slope suitability": 0.10,
    "Groundwater conditions": 0.15,
    "Drainage connectivity": 0.10,
    "Water quality / contamination risk": 0.10,
}

RWH_INTERVENTIONS = {
    "Rooftop": "Roof gutters, downpipes, first-flush unit, filter and storage tank",
    "Open Space": "Recharge trench, infiltration basin, rain garden or surface storage",
    "Groundwater Recharge": "Recharge pit, recharge well or infiltration structure (subject to technical approval)",
    "Collection Point": "Collection chamber, sump, storage tank or detention structure",
}

RWH_QUALITY_SCORES = {
    "Low": 95.0,
    "Moderate": 65.0,
    "High": 15.0,
    "Critical": 0.0,
}


def rwh_roof_potential_m3(P_mm: float, A_m2: float, C: float, eta: float) -> float:
    """Formula 1: V = (P * A * C * eta) / 1000 (m3)."""
    p = max(0.0, float(P_mm))
    a = max(0.0, float(A_m2))
    c = float(np.clip(C, 0.0, 1.0))
    e = float(np.clip(eta, 0.0, 1.0))
    return (p * a * c * e) / 1000.0


def rwh_open_potential_m3(P_mm: float, A_m2: float, C_open: float, eta: float) -> float:
    """Formula 2: Vo = (P * Ao * Co * eta) / 1000 (m3)."""
    p = max(0.0, float(P_mm))
    a = max(0.0, float(A_m2))
    c = float(np.clip(C_open, 0.0, 1.0))
    e = float(np.clip(eta, 0.0, 1.0))
    return (p * a * c * e) / 1000.0


def rwh_infiltration_rate_mm_hr(delta_V_m3: float, A_m2: float, delta_t_hr: float) -> float | None:
    """Formula 3: f = (delta_V / (A * delta_t)) * 1000 (mm/hour)."""
    if delta_V_m3 < 0 or A_m2 <= 0 or delta_t_hr <= 0:
        return None
    return (float(delta_V_m3) / (float(A_m2) * float(delta_t_hr))) * 1000.0


def rwh_slope_pct(rise_m: float, run_m: float) -> float | None:
    """Formula 4: Slope (%) = (Vertical rise / Horizontal distance) * 100."""
    if run_m <= 0:
        return None
    return (float(rise_m) / float(run_m)) * 100.0


def _is_missing(val) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        return val.strip() == "" or val.strip().lower() in ("unverified", "missing", "nan", "none")
    try:
        return bool(np.isnan(float(val)))
    except (TypeError, ValueError):
        return True


def _norm_area(area_m2: float | None, site_type: str) -> float | None:
    if _is_missing(area_m2):
        return None
    a = max(0.0, float(area_m2))
    scale = 300.0 if site_type == "Rooftop" else 10000.0 if site_type == "Collection Point" else 2000.0
    return float(np.clip(a / scale * 100.0, 0.0, 100.0))


def _norm_infiltration(rate_mm_hr: float | None) -> float | None:
    if _is_missing(rate_mm_hr):
        return None
    return float(np.clip(float(rate_mm_hr) / 40.0 * 100.0, 0.0, 100.0))


def _norm_rainfall(P_mm: float | None) -> float | None:
    if _is_missing(P_mm):
        return None
    return float(np.clip(float(P_mm) / 100.0 * 100.0, 0.0, 100.0))


def _norm_slope(slope_pct: float | None, site_type: str) -> float | None:
    if _is_missing(slope_pct):
        return None
    s = max(0.0, float(slope_pct))
    if site_type == "Rooftop":
        return 100.0 if s <= 5.0 else float(np.clip(100.0 - (s - 5.0) * (80.0 / 15.0), 20.0, 100.0))
    if site_type == "Collection Point":
        if s < 1.0:
            return 85.0
        if s <= 4.0:
            return 100.0
        return float(np.clip(100.0 - (s - 4.0) * 5.0, 20.0, 100.0))
    if s <= 3.0:
        return 100.0
    return float(np.clip((15.0 - s) / 12.0 * 100.0, 0.0, 100.0))


def _norm_gw(gw_depth_m: float | None) -> float | None:
    if _is_missing(gw_depth_m):
        return None
    d = max(0.0, float(gw_depth_m))
    if d < 2.0:
        return 10.0
    if d < 3.0:
        return 45.0
    if d <= 15.0:
        return float(85.0 + min(15.0, (d - 3.0) * 2.5))
    return 75.0


def _norm_drain(dist_m: float | None) -> float | None:
    if _is_missing(dist_m):
        return None
    d = max(0.0, float(dist_m))
    if d <= 50.0:
        return 100.0
    return float(np.clip((500.0 - d) / 450.0 * 100.0, 0.0, 100.0))


def _norm_quality(risk_label: str | None) -> float | None:
    if _is_missing(risk_label):
        return None
    return RWH_QUALITY_SCORES.get(str(risk_label).strip())


def normalize_rwh_weights(weights: dict) -> dict:
    clean = {k: max(0.0, float(weights.get(k, 0.0))) for k in RWH_DEFAULT_WEIGHTS}
    total = sum(clean.values())
    if total <= 0:
        return dict(RWH_DEFAULT_WEIGHTS)
    return {k: v / total for k, v in clean.items()}


def check_rwh_safety(
    site_type: str,
    quality_risk: str | None,
    gw_depth_m: float | None,
    geology_blocked: bool = False,
    access_ok: bool = True,
    min_gw_depth_m: float = 2.0,
) -> tuple[bool, list[str]]:
    """Hard safety / regulatory gate: failures override numerical score."""
    flags: list[str] = []
    q = "" if _is_missing(quality_risk) else str(quality_risk).strip()

    if q == "Critical":
        flags.append("Critical contamination hazard")
    elif q == "High" and site_type == "Groundwater Recharge":
        flags.append("High contamination risk: recharge prohibited")

    if site_type == "Groundwater Recharge" and not _is_missing(gw_depth_m):
        if float(gw_depth_m) < min_gw_depth_m:
            flags.append(f"Shallow water table ({float(gw_depth_m):.1f} m < {min_gw_depth_m:.1f} m limit)")

    if bool(geology_blocked):
        flags.append("Unsuitable geology or regulatory restriction")

    if not bool(access_ok):
        flags.append("Access / ownership not approved")

    return len(flags) == 0, flags


def classify_rwh_score(score: float | None, safety_passed: bool) -> str:
    """Formula 6: 80-100 Highly suitable | 60-79 Moderate | 40-59 Low | <40 Not recommended."""
    if not safety_passed:
        return "Not recommended"
    if _is_missing(score):
        return "Unverified"
    s = float(score)
    if s >= 80.0:
        return "Highly suitable"
    if s >= 60.0:
        return "Moderate"
    if s >= 40.0:
        return "Low"
    return "Not recommended"


def score_rwh_dataframe(
    df: pd.DataFrame,
    P_mm: float,
    weights: dict,
    min_gw_depth_m: float = 2.0,
) -> pd.DataFrame:
    """Score every candidate using Formula 5 (renormalized strictly over verified inputs)."""
    w = normalize_rwh_weights(weights)
    scored_rows = []
    for _, row in df.iterrows():
        stype = row["site_type"]
        parts = {
            "Available area": _norm_area(row.get("area_m2"), stype),
            "Soil infiltration": _norm_infiltration(row.get("infil_mm_hr")),
            "Rainfall potential": _norm_rainfall(P_mm),
            "Slope suitability": _norm_slope(row.get("slope_pct"), stype),
            "Groundwater conditions": _norm_gw(row.get("gw_depth_m")),
            "Drainage connectivity": _norm_drain(row.get("drain_dist_m")),
            "Water quality / contamination risk": _norm_quality(row.get("quality_risk")),
        }
        verified_w = sum(w[k] for k, v in parts.items() if v is not None)
        missing_names = [k for k, v in parts.items() if v is None]
        if verified_w > 0:
            total_score = sum(w[k] * v for k, v in parts.items() if v is not None) / verified_w
        else:
            total_score = float("nan")

        safety_ok, flags = check_rwh_safety(
            stype,
            row.get("quality_risk"),
            row.get("gw_depth_m"),
            geology_blocked=bool(row.get("geology_blocked", False)),
            access_ok=bool(row.get("access_ok", True)),
            min_gw_depth_m=min_gw_depth_m,
        )
        rating = classify_rwh_score(total_score, safety_ok)

        is_sim = bool(row.get("is_simulated", False))
        if is_sim:
            confidence = "Low (Simulated)"
        elif verified_w >= 0.85:
            confidence = "High"
        elif verified_w >= 0.55:
            confidence = "Medium"
        else:
            confidence = "Low (Unverified)"

        reasons = []
        if not safety_ok:
            reasons.append("REJECTED: " + "; ".join(flags))
        elif _is_missing(total_score):
            reasons.append("Score Unverified")
        else:
            reasons.append(f"Score {total_score:.1f}/100 ({rating})")
        if stype == "Groundwater Recharge" and missing_names:
            reasons.append("Field check required before recharge approval")
        if missing_names:
            reasons.append("Unverified: " + ", ".join(missing_names))
        if is_sim:
            reasons.append("Simulated sample values (not field-verified)")

        rec = row.to_dict()
        rec["score"] = round(float(total_score), 1) if not _is_missing(total_score) else np.nan
        rec["verified_weight_pct"] = round(verified_w * 100.0, 0)
        rec["safety_passed"] = safety_ok
        rec["safety_flags"] = "; ".join(flags) if flags else "Pass"
        rec["classification"] = rating
        rec["confidence"] = confidence
        rec["reasons"] = " | ".join(reasons)
        for k, v in parts.items():
            rec[f"n_{k}"] = np.nan if v is None else round(float(v), 1)
        scored_rows.append(rec)

    out = pd.DataFrame(scored_rows)
    if out.empty:
        return out
    out["sort_key"] = np.where(out["safety_passed"], out["score"].fillna(-1.0), -100.0)
    out = out.sort_values(["sort_key", "potential_L"], ascending=[False, False]).drop(columns=["sort_key"]).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


# ======================= Feature 6: RWH Location Identification (Part 2) =======================
def _poly_centroid(pts: list) -> tuple[float, float]:
    ring = pts[:-1] if len(pts) > 3 and pts[0] == pts[-1] else pts
    arr = np.asarray(ring, float)
    return float(arr[:, 1].mean()), float(arr[:, 0].mean())


def _pt_seg_dist_m(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _nearest_drain_dist_m(lat: float, lon: float, drains: list[dict], lat0: float, lon0: float) -> float | None:
    if not drains:
        return None
    px_arr, py_arr = _xy([[lon, lat]], lat0, lon0)
    px, py = float(px_arr[0]), float(py_arr[0])
    best = float("inf")
    for d in drains:
        pts = d.get("path") or []
        if len(pts) < 2:
            continue
        xs, ys = _xy(pts, lat0, lon0)
        for i in range(len(xs) - 1):
            dist = _pt_seg_dist_m(px, py, float(xs[i]), float(ys[i]), float(xs[i + 1]), float(ys[i + 1]))
            if dist < best:
                best = dist
    return round(best, 1) if best < float("inf") else None


def _sample_dem(
    lat: float, lon: float, lats: np.ndarray, lons: np.ndarray,
    z: np.ndarray, slope_deg: np.ndarray, acc: np.ndarray,
) -> tuple[float, float, int]:
    iy = int(np.argmin(np.abs(lats - lat)))
    ix = int(np.argmin(np.abs(lons - lon)))
    elev_m = float(z[iy, ix])
    slope_p = math.tan(math.radians(float(slope_deg[iy, ix]))) * 100.0
    flow_cells = int(acc[iy, ix])
    return round(elev_m, 1), round(slope_p, 2), flow_cells


def _base_candidate(
    cid: str, name: str, stype: str, lat: float, lon: float, area_m2: float,
    elev_m: float | None, slope_pct: float | None, drain_dist_m: float | None,
    pot_m3: float, source: str, data_date: str, resolution: str,
    is_simulated: bool = False,
    infil_mm_hr: float | None = None,
    gw_depth_m: float | None = None,
    quality_risk: str = "Unverified",
    geology_blocked: bool = False,
    access_ok: bool = True,
    notes: str = "",
) -> dict:
    return {
        "candidate_id": cid,
        "name": name,
        "site_type": stype,
        "lat": round(float(lat), 5),
        "lon": round(float(lon), 5),
        "area_m2": round(float(area_m2), 1),
        "elev_m": elev_m,
        "slope_pct": slope_pct,
        "drain_dist_m": drain_dist_m,
        "infil_mm_hr": infil_mm_hr,
        "gw_depth_m": gw_depth_m,
        "quality_risk": quality_risk,
        "geology_blocked": geology_blocked,
        "access_ok": access_ok,
        "potential_m3": round(float(pot_m3), 2),
        "potential_L": round(float(pot_m3) * 1000.0, 0),
        "intervention": RWH_INTERVENTIONS[stype],
        "source": source,
        "data_date": data_date,
        "resolution": resolution,
        "is_simulated": is_simulated,
        "notes": notes,
    }


def extract_rwh_candidates(
    lat0: float, lon0: float,
    lats: np.ndarray, lons: np.ndarray, cell_m: float, dem_res: dict,
    geo: dict | None, drains: list[dict],
    P_mm: float, eta: float, roof_c: float, open_c: float,
    max_per_type: int = 20,
) -> pd.DataFrame:
    """Build candidate rooftops, open spaces, groundwater recharge sites & collection points."""
    today = datetime.now().strftime("%Y-%m-%d")
    z, slope_deg, acc, sinks = dem_res["z"], dem_res["slope"], dem_res["acc"], dem_res["sinks"]
    rows: list[dict] = []

    if geo:
        roofs = sorted([r for r in geo.get("roofs", []) if r["area_m2"] >= 25.0],
                       key=lambda r: r["area_m2"], reverse=True)[:max_per_type]
        for i, r in enumerate(roofs, start=1):
            clat, clon = _poly_centroid(r["polygon"])
            elev, slp, _ = _sample_dem(clat, clon, lats, lons, z, slope_deg, acc)
            dd = _nearest_drain_dist_m(clat, clon, drains, lat0, lon0)
            pot = rwh_roof_potential_m3(P_mm, r["area_m2"], roof_c, eta)
            rows.append(_base_candidate(
                f"RF-{i:02d}", f"Rooftop #{i} ({r['area_m2']:,.0f} m²)", "Rooftop",
                clat, clon, r["area_m2"], elev, slp, dd, pot,
                source="OpenStreetMap + Copernicus DEM", data_date=today,
                resolution=f"OSM vector / ~{cell_m:.0f} m DEM",
                notes="Verify roof material, gutters and downpipes on site",
            ))

        greens = sorted([g for g in geo.get("green", []) if g["area_m2"] >= 50.0],
                        key=lambda g: g["area_m2"], reverse=True)[:max_per_type]
        for i, g in enumerate(greens, start=1):
            clat, clon = _poly_centroid(g["polygon"])
            elev, slp, _ = _sample_dem(clat, clon, lats, lons, z, slope_deg, acc)
            dd = _nearest_drain_dist_m(clat, clon, drains, lat0, lon0)
            pot = rwh_open_potential_m3(P_mm, g["area_m2"], open_c, eta)
            rows.append(_base_candidate(
                f"OS-{i:02d}", f"Open Space #{i} ({g['area_m2']:,.0f} m²)", "Open Space",
                clat, clon, g["area_m2"], elev, slp, dd, pot,
                source="OpenStreetMap + Copernicus DEM", data_date=today,
                resolution=f"OSM vector / ~{cell_m:.0f} m DEM",
                notes="Check soil permeability and nearby runoff sources",
            ))

        gw_count = 0
        for i, g in enumerate(greens, start=1):
            clat, clon = _poly_centroid(g["polygon"])
            elev, slp, _ = _sample_dem(clat, clon, lats, lons, z, slope_deg, acc)
            if slp > 5.0:
                continue
            gw_count += 1
            dd = _nearest_drain_dist_m(clat, clon, drains, lat0, lon0)
            pot = rwh_open_potential_m3(P_mm, g["area_m2"], open_c, eta)
            rows.append(_base_candidate(
                f"GW-{gw_count:02d}", f"Recharge Candidate #{gw_count} (Open Space #{i})",
                "Groundwater Recharge", clat, clon, g["area_m2"], elev, slp, dd, pot,
                source="OpenStreetMap + Copernicus DEM", data_date=today,
                resolution=f"OSM vector / ~{cell_m:.0f} m DEM",
                notes="Soil, geology, GW depth & water quality MUST be verified before recharge",
            ))
            if gw_count >= max_per_type:
                break

    flat_acc = acc.ravel()
    thr = float(np.percentile(flat_acc, 90))
    order = np.argsort(-flat_acc)
    picked = 0
    cell_area = float(cell_m * cell_m)
    for idx in order:
        if flat_acc[idx] < thr and not bool(sinks.ravel()[idx]):
            continue
        iy, ix = divmod(int(idx), acc.shape[1])
        clat, clon = float(lats[iy]), float(lons[ix])
        elev = round(float(z[iy, ix]), 1)
        slp = round(math.tan(math.radians(float(slope_deg[iy, ix]))) * 100.0, 2)
        dd = _nearest_drain_dist_m(clat, clon, drains, lat0, lon0)
        catch_m2 = float(flat_acc[idx]) * cell_area
        pot = rwh_open_potential_m3(P_mm, catch_m2, open_c, eta)
        picked += 1
        tag = "Closed sink" if bool(sinks[iy, ix]) else "Flow convergence"
        rows.append(_base_candidate(
            f"CP-{picked:02d}", f"Collection Point #{picked} ({tag})", "Collection Point",
            clat, clon, catch_m2, elev, slp, dd, pot,
            source="Copernicus DEM (D8 flow routing)", data_date=today,
            resolution=f"~{cell_m:.0f} m grid",
            notes=f"{int(flat_acc[idx])} upstream DEM cells; confirm safe overflow route",
        ))
        if picked >= max_per_type:
            break

    return pd.DataFrame(rows)


def make_demo_rwh_candidates(
    lat0: float, lon0: float, radius_km: float,
    P_mm: float, eta: float, roof_c: float, open_c: float,
) -> pd.DataFrame:
    """Synthetic sample candidates clearly labeled as simulated (includes one safety-rejected site)."""
    s, w, n, e = zone_bounds(lat0, lon0, radius_km)
    pt = lambda fx, fy: (s + (n - s) * fy, w + (e - w) * fx)
    src = "Demo / Simulated data (not verified field data)"
    specs = [
        ("RF-01", "Campus Academic Roof", "Rooftop", pt(0.32, 0.72), 1400.0, 562.0, 1.2, 35.0, 18.0, 8.5, "Low", False, True, roof_c, "Good RCC slab with perimeter parapet"),
        ("RF-02", "Community Hall Roof", "Rooftop", pt(0.60, 0.64), 680.0, 556.0, 2.0, 80.0, 12.0, 6.0, "Low", False, True, roof_c, "Downpipes need first-flush retrofit"),
        ("RF-03", "Market Shed Roof", "Rooftop", pt(0.76, 0.38), 320.0, 548.0, 1.8, 190.0, None, None, "Moderate", False, True, roof_c, "Confirm owner permission before gutters"),
        ("OS-01", "East Park Lawn", "Open Space", pt(0.70, 0.74), 4200.0, 554.0, 1.5, 45.0, 32.0, 7.2, "Low", False, True, open_c, "High open-soil ratio near roadside drain"),
        ("OS-02", "School Playground Margin", "Open Space", pt(0.28, 0.36), 2100.0, 543.0, 2.6, 110.0, 22.0, 5.5, "Moderate", False, True, open_c, "Buffer strip suited for rain garden"),
        ("GW-01", "North Garden Recharge Zone", "Groundwater Recharge", pt(0.45, 0.80), 1800.0, 559.0, 1.1, 60.0, 38.0, 9.0, "Low", False, True, open_c, "Permeable alluvium; verify with CGWB bore log"),
        ("GW-02", "Low Basin (Shallow WT)", "Groundwater Recharge", pt(0.55, 0.25), 2400.0, 530.0, 0.8, 30.0, 28.0, 1.3, "Low", False, True, open_c, "Safety gate test: water table < 2.0 m"),
        ("GW-03", "Depot Edge (Contaminated)", "Groundwater Recharge", pt(0.84, 0.24), 1600.0, 534.0, 1.4, 25.0, 35.0, 8.0, "High", False, True, open_c, "Safety gate test: industrial/fuel runoff risk"),
        ("CP-01", "Central Drain Junction", "Collection Point", pt(0.50, 0.50), 12000.0, 536.0, 1.9, 15.0, 16.0, 6.4, "Moderate", False, True, open_c, "Primary sump candidate with road access"),
        ("CP-02", "South-East Low Sump", "Collection Point", pt(0.78, 0.16), 9500.0, 531.0, 2.4, 340.0, 14.0, 4.5, "Moderate", False, True, open_c, "Low drain density zone; needs overflow route"),
    ]
    rows = []
    for cid, name, stype, (lat, lon), area, elev, slp, dd, inf, gw, q, geo_blk, acc_ok, c_val, note in specs:
        pot = rwh_roof_potential_m3(P_mm, area, c_val, eta) if stype == "Rooftop" else rwh_open_potential_m3(P_mm, area, c_val, eta)
        rows.append(_base_candidate(
            cid, name, stype, lat, lon, area, elev, slp, dd, pot,
            source=src, data_date="Sample (not live)", resolution="Synthetic demo",
            is_simulated=True, infil_mm_hr=inf, gw_depth_m=gw,
            quality_risk=q, geology_blocked=geo_blk, access_ok=acc_ok, notes=note,
        ))
    return pd.DataFrame(rows)


def merge_field_survey(candidates: pd.DataFrame, survey: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Overlay verified field-survey CSV rows onto candidates matching candidate_id."""
    if candidates.empty or survey is None or survey.empty or "candidate_id" not in survey.columns:
        return candidates, 0
    df = candidates.copy()
    sv = survey.copy()
    sv["candidate_id"] = sv["candidate_id"].astype(str).str.strip()
    df["candidate_id"] = df["candidate_id"].astype(str).str.strip()
    idx_map = {cid: idx for idx, cid in enumerate(df["candidate_id"])}
    updated = 0
    today = datetime.now().strftime("%Y-%m-%d")

    for _, srow in sv.iterrows():
        cid = srow["candidate_id"]
        if cid not in idx_map:
            continue
        i = idx_map[cid]
        for col in ("infil_mm_hr", "gw_depth_m", "slope_pct", "drain_dist_m"):
            if col in sv.columns and not _is_missing(srow.get(col)):
                df.at[i, col] = float(srow[col])
        if "quality_risk" in sv.columns and not _is_missing(srow.get("quality_risk")):
            q_val = str(srow["quality_risk"]).strip().capitalize()
            if q_val in RWH_QUALITY_SCORES:
                df.at[i, "quality_risk"] = q_val
        for bcol in ("geology_blocked", "access_ok"):
            if bcol in sv.columns and not _is_missing(srow.get(bcol)):
                txt = str(srow[bcol]).strip().lower()
                df.at[i, bcol] = txt in ("true", "1", "yes", "y")
        df.at[i, "source"] = "Field survey (uploaded CSV)"
        df.at[i, "data_date"] = today
        df.at[i, "is_simulated"] = False
        updated += 1
    return df, updated


# ======================= Feature 6: RWH Location Identification (Part 3) =======================
RWH_CLASS_ORDER = ["Highly suitable", "Moderate", "Low", "Unverified", "Not recommended"]

RWH_CLASS_COLORS = {
    "Highly suitable": [34, 197, 94, 225],
    "Moderate": [234, 179, 8, 225],
    "Low": [249, 115, 22, 225],
    "Unverified": [148, 163, 184, 200],
    "Not recommended": [239, 68, 68, 235],
}

RWH_CLASS_HEX = {
    "Highly suitable": "#22c55e",
    "Moderate": "#eab308",
    "Low": "#f97316",
    "Unverified": "#94a3b8",
    "Not recommended": "#ef4444",
}

RWH_SURVEY_COLS = [
    "candidate_id", "infil_mm_hr", "gw_depth_m", "slope_pct",
    "drain_dist_m", "quality_risk", "geology_blocked", "access_ok",
]


def _rwh_template_csv(df: pd.DataFrame) -> str:
    cols = [c for c in RWH_SURVEY_COLS if c in df.columns]
    return df[cols].copy().to_csv(index=False)


def _rwh_build_map_df(df: pd.DataFrame, color_mode: str) -> pd.DataFrame:
    mdf = df.copy()
    if color_mode == "Site type":
        mdf["fill_color"] = mdf["site_type"].map(RWH_COLORS)
    else:
        mdf["fill_color"] = mdf["classification"].map(RWH_CLASS_COLORS)
    mdf["fill_color"] = mdf["fill_color"].apply(
        lambda c: c if isinstance(c, list) else [148, 163, 184, 200]
    )
    mdf["line_color"] = mdf["safety_passed"].apply(
        lambda ok: [255, 255, 255, 210] if ok else [220, 38, 38, 255]
    )
    pot = pd.to_numeric(mdf["potential_m3"], errors="coerce").fillna(0.0).clip(lower=0.0)
    mdf["radius_m"] = np.clip(18.0 + np.sqrt(pot) * 2.4, 18.0, 95.0).astype(float)
    mdf["tip_title"] = mdf["candidate_id"].astype(str) + " - " + mdf["name"].astype(str)
    mdf["tip_line1"] = mdf["site_type"].astype(str) + " | " + mdf["classification"].astype(str)
    mdf["tip_line2"] = mdf["score"].apply(
        lambda v: "Score: Unverified" if pd.isna(v) else f"Score: {float(v):.1f}/100"
    )
    mdf["tip_line3"] = mdf.apply(
        lambda r: f"Potential: {float(r['potential_L']):,.0f} L | Safety: {r['safety_flags']}",
        axis=1,
    )
    keep = [
        "lon", "lat", "radius_m", "fill_color", "line_color",
        "tip_title", "tip_line1", "tip_line2", "tip_line3",
    ]
    return mdf[keep].reset_index(drop=True)


@st.fragment
def _rwh_candidate_inspector(df: pd.DataFrame, weights: dict) -> None:
    if df.empty:
        return
    w = normalize_rwh_weights(weights)
    labels = df.apply(
        lambda r: f"#{int(r['rank'])} {r['candidate_id']} - {r['name']} ({r['classification']})",
        axis=1,
    ).tolist()
    picked = st.selectbox("Inspect candidate scoring & evidence", labels, key="rwh_inspect_pick")
    row = df.iloc[labels.index(picked)]

    c_info, c_chart = st.columns([2, 3], vertical_alignment="top")
    with c_info:
        score_txt = "Unverified" if pd.isna(row["score"]) else f"{float(row['score']):.1f} / 100"
        st.markdown(f"**{row['candidate_id']} — {row['name']}**")
        st.caption(f"Type: {row['site_type']}  |  Coordinates: {row['lat']:.5f}, {row['lon']:.5f}")
        st.write(f"- **Score:** {score_txt} ({row['classification']})")
        st.write(f"- **Verified weight coverage:** {float(row['verified_weight_pct']):.0f}%")
        st.write(f"- **Confidence:** {row['confidence']}")
        st.write(f"- **Potential (per event):** {float(row['potential_m3']):,.2f} m³ ({float(row['potential_L']):,.0f} L)")
        st.write(f"- **Recommended intervention:** {row['intervention']}")
        if row["safety_passed"]:
            st.success("Safety gate: PASS", icon=":material/check_circle:")
        else:
            st.error(f"Safety gate: REJECTED ({row['safety_flags']})", icon=":material/block:")
        st.caption(
            f"Source: {row['source']} | Date: {row['data_date']} | Resolution: {row['resolution']}"
        )
        if row.get("notes"):
            st.caption(f"Note: {row['notes']}")

    with c_chart:
        crit_names = list(RWH_DEFAULT_WEIGHTS.keys())
        raw_scores = [row.get(f"n_{k}", np.nan) for k in crit_names]
        bar_vals = [0.0 if pd.isna(v) else round(float(v) * w[k], 2) for k, v in zip(crit_names, raw_scores)]
        bar_colors = ["#64748b" if pd.isna(v) else "#38bdf8" for v in raw_scores]
        bar_text = [
            "Unverified" if pd.isna(v) else f"{val:.1f} pts ({float(v):.0f}x{w[k]:.2f})"
            for k, v, val in zip(crit_names, raw_scores, bar_vals)
        ]
        fig = go.Figure(go.Bar(
            x=bar_vals, y=crit_names, orientation="h",
            marker_color=bar_colors, text=bar_text, textposition="outside",
        ))
        _style_fig(
            fig,
            title="Weighted contribution per criterion (Formula 5)",
            xaxis_title="Weighted points (base weight before renormalization)",
            height=340,
            yaxis=dict(autorange="reversed", gridcolor=_GRID_COLOR),
            margin=dict(l=12, r=70, t=44, b=12),
        )
        st.plotly_chart(fig, use_container_width=True)


@st.fragment
def _rwh_field_calculators() -> None:
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**Formula 3 — Soil infiltration rate**")
        st.caption("f = (ΔV / (A × Δt)) × 1000  (mm/hour)")
        dv = st.number_input("Infiltrated volume ΔV (m³)", min_value=0.0, value=0.02, step=0.005, format="%.3f", key="rwh_calc_dv")
        area = st.number_input("Test area A (m²)", min_value=0.01, value=1.0, step=0.1, key="rwh_calc_a")
        dt = st.number_input("Elapsed time Δt (hours)", min_value=0.01, value=0.5, step=0.1, key="rwh_calc_dt")
        f_rate = rwh_infiltration_rate_mm_hr(dv, area, dt)
        if f_rate is None:
            st.warning("Enter positive test area and elapsed time.")
        else:
            st.metric("Infiltration rate f", f"{f_rate:.2f} mm/hour")
            suit_note = "Strong recharge potential" if f_rate >= 25 else "Moderate infiltration" if f_rate >= 10 else "Low infiltration (favor storage)"
            st.caption(f"Screening hint: {suit_note}.")

    with c2.container(border=True):
        st.markdown("**Formula 4 — Land slope**")
        st.caption("Slope (%) = (Vertical rise / Horizontal distance) × 100")
        rise = st.number_input("Vertical rise (m)", value=2.0, step=0.5, key="rwh_calc_rise")
        run = st.number_input("Horizontal distance (m)", min_value=0.1, value=100.0, step=1.0, key="rwh_calc_run")
        slp = rwh_slope_pct(rise, run)
        if slp is None:
            st.warning("Horizontal distance must be above 0.")
        else:
            deg = math.degrees(math.atan(slp / 100.0))
            st.metric("Slope", f"{slp:.2f}%", delta=f"{deg:.2f}°", delta_color="off")
            slp_note = "Flat / gentle (suitable for recharge & storage)" if abs(slp) <= 4 else "Moderate (check erosion control)" if abs(slp) <= 10 else "Steep (avoid open infiltration pits)"
            st.caption(f"Screening hint: {slp_note}.")


def render_rwh_locations(selected: dict, demo: bool) -> None:
    sb = st.sidebar
    sb.subheader(":material/pin_drop: RWH Location Settings")
    place, lat, lon = label(selected), selected["latitude"], selected["longitude"]

    radius_km = sb.slider(
        "Candidate search radius (km)", 0.2, 1.5, 0.5, 0.1,
        key="rwh_radius", disabled=demo,
        help="Used for OpenStreetMap buildings, green areas and drains.",
    )
    max_per_type = sb.slider("Max candidates per type", 5, 30, 15, 5, key="rwh_max_type", disabled=demo)

    rain = get_rain(selected, demo)
    surf = _stored("surface", place)
    raw_default_p = float(surf["P_mm"]) if surf else (float(rain["daily_mm"]) if rain and rain["daily_mm"] > 0 else 100.0)
    default_p = float(np.clip(raw_default_p, 0.0, 1000.0))

    with sb.expander("Harvesting & safety parameters", expanded=True):
        P_mm = st.number_input("Design rainfall P (mm)", min_value=0.0, max_value=1000.0, value=default_p, step=1.0, key="rwh_P")
        eta = st.slider("Collection efficiency η", 0.50, 0.98, 0.90, 0.01, key="rwh_eta")
        roof_c = st.number_input("Rooftop runoff coeff C", 0.10, 1.00, 0.85, 0.01, key="rwh_roof_c")
        open_c = st.number_input("Open-space runoff coeff Cₒ", 0.05, 1.00, 0.30, 0.01, key="rwh_open_c")
        min_gw_depth = st.number_input("Min groundwater depth for recharge (m)", 0.5, 10.0, 2.0, 0.5, key="rwh_min_gw")

    with sb.expander("Suitability weights (Formula 5)", expanded=False):
        raw_w = {}
        for k, default_val in RWH_DEFAULT_WEIGHTS.items():
            raw_w[k] = st.slider(k, 0.0, 0.50, float(default_val), 0.05, key=f"rwh_w_{k}")
        norm_w = normalize_rwh_weights(raw_w)
        st.caption(
            f"Raw sum: {sum(raw_w.values()):.2f}  |  Auto-normalized to 1.00 for scoring."
        )

    _render_module_header(
        "Suitable RWH Location Identification",
        "Rank rooftops, open spaces, groundwater recharge zones, and collection points with weighted MCDA and safety gates.",
        demo,
    )

    if demo:
        st.info(
            "Demo mode: showing **simulated sample candidates** (including two safety-gate test sites: "
            "GW-02 shallow water table and GW-03 high contamination risk). Not verified field measurements.",
            icon=":material/science:",
        )
        drains = make_demo_drains(lat, lon, radius_km)
        cand_df = make_demo_rwh_candidates(lat, lon, radius_km, P_mm, eta, roof_c, open_c)
    else:
        geo = None
        drains = []
        dem_radius = max(radius_km, 1.0)
        try:
            with st.spinner("Loading Copernicus DEM for terrain & flow routing..."):
                lats, lons, cell_m, z = load_dem(lat, lon, dem_radius, 21)
                dem_res = analyze(z, lats, lons, cell_m)
        except ElevationError as err:
            st.error(str(err))
            return
        try:
            with st.spinner("Loading buildings, open spaces & drains from OpenStreetMap..."):
                geo = load_osm(lat, lon, radius_km)
                drains = geo.get("drains", [])
        except OSMError as err:
            st.warning(f"{err} Showing terrain-derived collection points only.")

        cand_df = extract_rwh_candidates(
            lat, lon, lats, lons, cell_m, dem_res, geo, drains,
            P_mm=P_mm, eta=eta, roof_c=roof_c, open_c=open_c, max_per_type=max_per_type,
        )
        st.caption(
            "Data-quality policy: soil infiltration, groundwater depth, and water-quality risk are kept "
            "**Unverified** until field survey CSV data is uploaded below (never silently assumed)."
        )

    if cand_df.empty:
        st.warning("No candidate locations could be extracted for this area. Try increasing the radius.")
        return

    with st.expander("Optional: Upload verified field-survey CSV", expanded=False):
        c_up, c_tpl = st.columns([3, 1.4], vertical_alignment="bottom")
        with c_up:
            survey_file = st.file_uploader(
                "Overlay soil infiltration, groundwater depth, water quality & access results by candidate_id",
                type=["csv"], key="rwh_survey_upload",
            )
        with c_tpl:
            st.download_button(
                "Download CSV template",
                _rwh_template_csv(cand_df),
                file_name="rwh_field_survey_template.csv",
                mime="text/csv",
                icon=":material/download:",
                use_container_width=True,
                key="rwh_tpl_btn",
            )
        if survey_file is not None:
            try:
                sv_df = pd.read_csv(survey_file)
                cand_df, n_upd = merge_field_survey(cand_df, sv_df)
                if n_upd > 0:
                    st.success(f"Merged verified field data for {n_upd} candidate(s).")
                else:
                    st.warning("No matching candidate_id rows found in the uploaded CSV.")
            except Exception as exc:
                st.error(f"Could not read survey CSV: {exc}")

    scored = score_rwh_dataframe(cand_df, P_mm=P_mm, weights=norm_w, min_gw_depth_m=min_gw_depth)

    eligible_ro_os = scored[
        scored["safety_passed"] & scored["site_type"].isin(["Rooftop", "Open Space"])
    ]
    eligible_roof_open_L = float(eligible_ro_os["potential_L"].sum())
    n_high = int(((scored["classification"] == "Highly suitable") & scored["safety_passed"]).sum())
    n_rej = int((~scored["safety_passed"]).sum())

    st.session_state["rwh_locations"] = {
        "place": place,
        "df": scored,
        "total_candidates": int(len(scored)),
        "highly_suitable": n_high,
        "rejected_count": n_rej,
        "eligible_roof_open_L": eligible_roof_open_L,
        "P_mm": P_mm,
        "eta": eta,
        "is_demo": demo,
    }

    m = st.columns(5)
    _metric_card(m[0], "Candidates found", str(len(scored)), delta=f"{len(scored) - n_rej} passed safety", delta_color="off")
    _metric_card(m[1], "Highly suitable", str(n_high), delta="Score 80-100", delta_color="off")
    _metric_card(m[2], "Safety-flagged / rejected", str(n_rej), delta="Overrides score" if n_rej else "None flagged", delta_color="off")
    _metric_card(
        m[3], "Roof + open potential", f"{eligible_roof_open_L / 1000:,.1f} m³",
        delta=f"{eligible_roof_open_L:,.0f} L", delta_color="off",
        help_text="Sum of safety-passed Rooftop and Open Space candidates only (excludes Collection Points to avoid double-counting).",
    )
    storage = _stored("storage", place)
    if storage:
        shortfall = float(storage["A"])
        _metric_card(
            m[4], "Step 5 shortfall (A)", f"{shortfall:,.0f} L",
            delta="Matched below" if shortfall > 0 else "No deficit", delta_color="off",
        )
    else:
        _metric_card(m[4], "Step 5 storage link", "Pending", delta="Run Storage step", delta_color="off")

    with st.container(border=True):
        f1, f2, f3 = st.columns([2.2, 2.2, 1.2], vertical_alignment="center")
        with f1:
            sel_types = _multi_pills("Filter by location type", RWH_TYPES, default=RWH_TYPES, key="rwh_filter_types")
        with f2:
            sel_classes = _multi_pills("Filter by suitability", RWH_CLASS_ORDER, default=RWH_CLASS_ORDER, key="rwh_filter_classes")
        with f3:
            show_rejected = st.toggle("Show safety-rejected", value=True, key="rwh_show_rejected")

    filt = scored[
        scored["site_type"].isin(sel_types) & scored["classification"].isin(sel_classes)
    ].copy()
    if not show_rejected:
        filt = filt[filt["safety_passed"]].copy()

    if filt.empty:
        st.info("No candidates match the current filters. Adjust type, suitability, or safety filters above.")
        return

    tabs = st.tabs([
        ":material/map: Suitability Map",
        ":material/format_list_numbered: Ranked Sites & Safety",
        ":material/bar_chart: Charts & Comparison",
        ":material/calculate: Step 5 Match & Calculators",
    ])

    with tabs[0]:
        color_mode = _segmented("Color markers by", ["Site type", "Suitability"], default="Site type", key="rwh_map_color")
        mdf = _rwh_build_map_df(filt, color_mode)
        layers = []
        if drains:
            drain_data = [
                {
                    "path": d["path"],
                    "tip_title": "Stormwater drain / waterway",
                    "tip_line1": str(d.get("type", "drain")).capitalize(),
                    "tip_line2": f"Length: {float(d.get('length_m', 0)):,.0f} m",
                    "tip_line3": d.get("name", "") or "OpenStreetMap / demo line",
                }
                for d in drains
            ]
            layers.append(pdk.Layer(
                "PathLayer", drain_data, get_path="path",
                get_color=[59, 130, 246, 175], get_width=3, width_min_pixels=2, pickable=True,
            ))
        layers.append(pdk.Layer(
            "ScatterplotLayer", mdf,
            get_position="[lon, lat]",
            get_radius="radius_m",
            get_fill_color="fill_color",
            get_line_color="line_color",
            stroked=True, line_width_min_pixels=2, pickable=True,
        ))
        layers.append(_marker(lat, lon, 25))
        map_tooltip = {"text": "{tip_title}\n{tip_line1}\n{tip_line2}\n{tip_line3}"}
        with st.container(border=True):
            st.pydeck_chart(pdk.Deck(
                layers=layers,
                initial_view_state=_view(lat, lon, max(radius_km, 0.45)),
                map_style=None,
                tooltip=map_tooltip,
            ))
            if color_mode == "Site type":
                st.caption(
                    "Legend: Orange = Rooftop · Green = Open Space · Cyan = Groundwater Recharge · "
                    "Purple = Collection Point · Blue lines = Drains · Red ring = Safety-rejected · Red dot = Site centre."
                )
            else:
                st.caption(
                    "Legend: Green = Highly suitable (80-100) · Yellow = Moderate (60-79) · Orange = Low (40-59) · "
                    "Gray = Unverified · Red = Not recommended / Safety-rejected · Marker size scales with water potential."
                )

    with tabs[1]:
        if n_rej > 0:
            rej_df = scored[~scored["safety_passed"]][
                ["candidate_id", "name", "site_type", "score", "safety_flags", "notes"]
            ]
            with st.expander(f"Safety-gate alerts: {n_rej} site(s) rejected regardless of score", expanded=True):
                st.dataframe(
                    rej_df, hide_index=True, use_container_width=True,
                    column_config={
                        "candidate_id": st.column_config.TextColumn("ID"),
                        "name": st.column_config.TextColumn("Candidate"),
                        "site_type": st.column_config.TextColumn("Type"),
                        "score": st.column_config.NumberColumn("Raw score", format="%.1f"),
                        "safety_flags": st.column_config.TextColumn("Rejection reason"),
                        "notes": st.column_config.TextColumn("Notes"),
                    },
                )

        display_cols = [
            "rank", "candidate_id", "name", "site_type", "score", "classification",
            "safety_flags", "area_m2", "potential_m3", "potential_L",
            "confidence", "verified_weight_pct", "intervention", "reasons",
        ]
        st.dataframe(
            filt[display_cols],
            hide_index=True, use_container_width=True,
            column_config={
                "rank": st.column_config.NumberColumn("Rank", format="%d"),
                "candidate_id": st.column_config.TextColumn("ID"),
                "name": st.column_config.TextColumn("Candidate"),
                "site_type": st.column_config.TextColumn("Type"),
                "score": st.column_config.NumberColumn("Score (0-100)", format="%.1f"),
                "classification": st.column_config.TextColumn("Class"),
                "safety_flags": st.column_config.TextColumn("Safety gate"),
                "area_m2": st.column_config.NumberColumn("Area (m²)", format="%.0f"),
                "potential_m3": st.column_config.NumberColumn("Potential (m³)", format="%.2f"),
                "potential_L": st.column_config.NumberColumn("Potential (L)", format="%.0f"),
                "confidence": st.column_config.TextColumn("Confidence"),
                "verified_weight_pct": st.column_config.NumberColumn("Verified %", format="%.0f%%"),
                "intervention": st.column_config.TextColumn("Recommended structure"),
                "reasons": st.column_config.TextColumn("Basis / caveats"),
            },
        )
        c_dl1, c_dl2 = st.columns([2, 3], vertical_alignment="center")
        with c_dl1:
            st.download_button(
                "Download ranked candidates (CSV)",
                filt.to_csv(index=False),
                file_name="rwh_ranked_locations.csv",
                mime="text/csv",
                icon=":material/download:",
                use_container_width=True,
                key="rwh_dl_ranked",
            )
        with c_dl2:
            st.caption(
                "Screening note: prototype suitability thresholds (80/60/40) are not final engineering approval. "
                "Confirm ownership, soil tests, groundwater logs, and local municipal permissions before construction."
            )

        st.divider()
        _rwh_candidate_inspector(filt, norm_w)

    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            fig_cnt = go.Figure()
            for cls in RWH_CLASS_ORDER:
                vals = [
                    int(((filt["site_type"] == st_name) & (filt["classification"] == cls)).sum())
                    for st_name in RWH_TYPES
                ]
                if sum(vals) > 0:
                    fig_cnt.add_bar(name=cls, x=RWH_TYPES, y=vals, marker_color=RWH_CLASS_HEX[cls])
            _style_fig(fig_cnt, title="Candidates by type & suitability", yaxis_title="Count", height=350, barmode="stack")
            st.plotly_chart(fig_cnt, use_container_width=True)

        with c2:
            elig_top = filt[filt["safety_passed"]].sort_values("potential_L", ascending=False).head(10)
            if elig_top.empty:
                st.info("No safety-passed candidates in current filter to plot.")
            else:
                fig_pot = go.Figure(go.Bar(
                    x=elig_top["potential_L"],
                    y=elig_top["candidate_id"] + " (" + elig_top["site_type"].str.split().str[0] + ")",
                    orientation="h",
                    marker_color="#38bdf8",
                    text=[f"{v:,.0f} L" for v in elig_top["potential_L"]],
                    textposition="outside",
                ))
                _style_fig(
                    fig_pot, title="Top 10 eligible sites by water potential (L)",
                    xaxis_title="Litres per event", height=350,
                    yaxis=dict(autorange="reversed", gridcolor=_GRID_COLOR),
                    margin=dict(l=12, r=70, t=44, b=12),
                )
                st.plotly_chart(fig_pot, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            sc_df = filt.dropna(subset=["score"]).copy()
            if sc_df.empty:
                st.info("Scores unavailable for current selection.")
            else:
                fig_sc = go.Figure()
                for st_name in RWH_TYPES:
                    sub = sc_df[sc_df["site_type"] == st_name]
                    if sub.empty:
                        continue
                    rgb = RWH_COLORS[st_name]
                    fig_sc.add_trace(go.Scatter(
                        x=sub["area_m2"].tolist(), y=sub["score"].tolist(), mode="markers", name=st_name,
                        text=(sub["candidate_id"] + ": " + sub["name"]).tolist(),
                        marker=dict(
                            size=np.clip(np.sqrt(sub["potential_m3"].clip(lower=0.0)) * 2.2 + 8, 8, 36).tolist(),
                            color=f"rgb({rgb[0]},{rgb[1]},{rgb[2]})",
                            line=dict(
                                width=sub["safety_passed"].apply(lambda ok: 1.0 if ok else 2.5).tolist(),
                                color=sub["safety_passed"].apply(lambda ok: "#ffffff" if ok else "#ef4444").tolist(),
                            ),
                        ),
                    ))
                fig_sc.add_hline(y=80, line_dash="dash", line_color="#22c55e", annotation_text="Highly suitable (80)")
                fig_sc.add_hline(y=60, line_dash="dot", line_color="#eab308", annotation_text="Moderate (60)")
                fig_sc.add_hline(y=40, line_dash="dot", line_color="#f97316", annotation_text="Low (40)")
                _style_fig(
                    fig_sc, title="Area vs suitability score (red outline = safety-rejected)",
                    xaxis_title="Area / catchment (m²)", yaxis_title="Suitability score (0-100)", height=360,
                )
                st.plotly_chart(fig_sc, use_container_width=True)

        with c4:
            crit_names = list(RWH_DEFAULT_WEIGHTS.keys())
            means_plot, has_data = [], []
            for k in crit_names:
                col_s = pd.to_numeric(filt[f"n_{k}"], errors="coerce").dropna()
                if col_s.empty:
                    has_data.append(False)
                    means_plot.append(0.0)
                else:
                    has_data.append(True)
                    means_plot.append(float(col_s.mean()))
            fig_avg = go.Figure(go.Bar(
                x=crit_names, y=means_plot,
                marker_color=["#a78bfa" if hd else "#64748b" for hd in has_data],
                text=[f"{val:.0f}" if hd else "N/A" for hd, val in zip(has_data, means_plot)],
                textposition="outside",
            ))
            _style_fig(
                fig_avg, title="Average normalized indicator score (0-100)",
                yaxis_title="Mean score (verified rows)", height=360,
                yaxis=dict(range=[0, 112], gridcolor=_GRID_COLOR),
            )
            st.plotly_chart(fig_avg, use_container_width=True)

    with tabs[3]:
        st.markdown("**Connection to Step 5 — Storage capacity matching**")
        if storage is None:
            st.info(
                "Run **Water Storage Capacity** (Step 5) for this site to match tank shortfall "
                "against the ranked candidate locations above.",
                icon=":material/water:",
            )
        else:
            T_val = float(storage["T"])
            E_val = float(storage["E"])
            H_val = float(storage["H"])
            A_val = float(storage["A"])
            s_cols = st.columns(4)
            _metric_card(s_cols[0], "Current tank cap (T)", f"{T_val:,.0f} L")
            _metric_card(s_cols[1], "Empty room (E)", f"{E_val:,.0f} L")
            _metric_card(s_cols[2], "Step 5 harvestable (H)", f"{H_val:,.0f} L")
            _metric_card(s_cols[3], "Additional needed (A)", f"{A_val:,.0f} L")

            ranked_ro_os = scored[
                scored["safety_passed"] & scored["site_type"].isin(["Rooftop", "Open Space"])
            ].copy()
            if ranked_ro_os.empty:
                st.warning("No safety-passed rooftop or open-space sites available for matching.")
            elif A_val <= 0:
                st.success(
                    "Existing Step 5 tanks cover the modelled event volume. Top-ranked sites above can serve "
                    "future expansion or groundwater recharge."
                )
            else:
                ranked_ro_os["cumulative_L"] = ranked_ro_os["potential_L"].cumsum()
                covered = ranked_ro_os[ranked_ro_os["cumulative_L"] >= A_val]
                if not covered.empty:
                    stop_pos = ranked_ro_os.index.get_loc(covered.index[0])
                    chosen = ranked_ro_os.iloc[: stop_pos + 1]
                    st.success(
                        f"Top **{len(chosen)}** eligible rooftop/open-space candidate(s) cover the "
                        f"**{A_val:,.0f} L** Step 5 storage shortfall "
                        f"(combined potential: **{float(chosen['potential_L'].sum()):,.0f} L**)."
                    )
                else:
                    chosen = ranked_ro_os
                    tot_cov = float(chosen["potential_L"].sum())
                    pct_cov = (tot_cov / A_val * 100.0) if A_val > 0 else 0.0
                    st.warning(
                        f"All **{len(chosen)}** eligible rooftop/open-space candidates combined provide "
                        f"**{tot_cov:,.0f} L** ({pct_cov:.1f}% of the {A_val:,.0f} L shortfall). "
                        "Expand radius or pair with detention / recharge structures."
                    )
                st.dataframe(
                    chosen[["rank", "candidate_id", "name", "site_type", "score", "potential_L", "cumulative_L", "intervention"]],
                    hide_index=True, use_container_width=True,
                    column_config={
                        "rank": st.column_config.NumberColumn("Rank", format="%d"),
                        "potential_L": st.column_config.NumberColumn("Potential (L)", format="%.0f"),
                        "cumulative_L": st.column_config.NumberColumn("Cumulative (L)", format="%.0f"),
                        "score": st.column_config.NumberColumn("Score", format="%.1f"),
                    },
                )

        st.divider()
        st.markdown("**Field measurement calculators (Formulas 3 & 4)**")
        _rwh_field_calculators()
        st.caption(
            "Safety reminder: low elevation alone does not justify groundwater recharge. "
            "Verify soil permeability, aquifer depth, geology, contamination risk, and municipal approvals."
        )

    st.divider()
    _render_handoff_banner(
        "Next in pipeline: Potential Water Collection Estimation (Feature 7)",
        f"{len(scored)} candidate site(s) and {eligible_roof_open_L:,.0f} L eligible roof/open-space event potential "
        "are ready to feed annual harvest, efficiency loss breakdown, and household savings estimation.",
        target_key="collection", target_label="Open Collection Estimation",
    )


# ======================= Feature 7: Potential Water Collection Estimation =======================
ARCHIVE_RAINFALL_URL = "https://archive-api.open-meteo.com/v1/archive"
SQFT_TO_SQM = 0.0929
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Standard runoff coefficient lookup (CGWB 2007 & CPWD 2002 guidance via spec)
CATCHMENT_LOOKUP = {
    "rcc_roof": {
        "label": "RCC or Metal Sheet Roof",
        "C": 0.85,
        "is_roof": True,
        "is_impervious_ground": False,
        "notes": "Smooth, nearly impervious; highest yield",
    },
    "tiled_roof": {
        "label": "Tiled or Sloping Roof",
        "C": 0.75,
        "is_roof": True,
        "is_impervious_ground": False,
        "notes": "Minor absorption/splash between tiles",
    },
    "concrete_yard": {
        "label": "Paved Area or Concrete Yard",
        "C": 0.70,
        "is_roof": False,
        "is_impervious_ground": True,
        "notes": "Higher dirt/debris load; requires better silt filtration",
    },
    "gravel_brick": {
        "label": "Gravel or Brick Paving",
        "C": 0.50,
        "is_roof": False,
        "is_impervious_ground": True,
        "notes": "Partial joint percolation",
    },
    "unpaved_ground": {
        "label": "Unpaved Open Ground",
        "C": 0.20,
        "is_roof": False,
        "is_impervious_ground": False,
        "notes": "Mostly infiltrates locally",
    },
    "lawn_garden": {
        "label": "Lawn or Garden",
        "C": 0.15,
        "is_roof": False,
        "is_impervious_ground": False,
        "notes": "High absorption and evapotranspiration",
    },
}
CATCHMENT_KEYS = list(CATCHMENT_LOOKUP.keys())
CATCHMENT_LABELS = [CATCHMENT_LOOKUP[k]["label"] for k in CATCHMENT_KEYS]
LABEL_TO_CATCH_KEY = {v["label"]: k for k, v in CATCHMENT_LOOKUP.items()}

# Offline district climatology fallback cache (mm/month, sum = annual_mm)
CITY_CLIMATOLOGY_FALLBACK = {
    "kalyan_mumbai": {
        "display": "Kalyan / Mumbai Metro (Fallback Climatology)",
        "aliases": ["kalyan", "mumbai", "thane", "dombivli", "navi mumbai", "vasai", "ulhasnagar"],
        "lat": 19.2183, "lon": 73.1645,
        "annual_mm": 2200.0,
        "monthly_mm": [1.0, 1.0, 1.0, 2.0, 15.0, 495.0, 790.0, 520.0, 295.0, 65.0, 12.0, 3.0],
        "peak_24hr_mm": 150.0,
        "peak_intensity_mm_hr": 75.0,
    },
    "pune": {
        "display": "Pune (Fallback Climatology)",
        "aliases": ["pune", "pimpri", "chinchwad"],
        "lat": 18.5204, "lon": 73.8567,
        "annual_mm": 760.0,
        "monthly_mm": [1.0, 1.0, 3.0, 15.0, 36.0, 130.0, 195.0, 145.0, 135.0, 72.0, 22.0, 5.0],
        "peak_24hr_mm": 90.0,
        "peak_intensity_mm_hr": 50.0,
    },
    "jaipur": {
        "display": "Jaipur (Fallback Climatology)",
        "aliases": ["jaipur", "ajmer", "jodhpur", "rajasthan"],
        "lat": 26.9124, "lon": 75.7873,
        "annual_mm": 600.0,
        "monthly_mm": [6.0, 9.0, 5.0, 6.0, 15.0, 58.0, 200.0, 195.0, 82.0, 16.0, 4.0, 4.0],
        "peak_24hr_mm": 75.0,
        "peak_intensity_mm_hr": 45.0,
    },
    "bengaluru": {
        "display": "Bengaluru (Fallback Climatology)",
        "aliases": ["bengaluru", "bangalore", "mysuru", "mysore"],
        "lat": 12.9716, "lon": 77.5946,
        "annual_mm": 970.0,
        "monthly_mm": [2.0, 8.0, 14.0, 48.0, 110.0, 92.0, 115.0, 140.0, 195.0, 175.0, 55.0, 16.0],
        "peak_24hr_mm": 95.0,
        "peak_intensity_mm_hr": 55.0,
    },
    "delhi": {
        "display": "New Delhi / NCR (Fallback Climatology)",
        "aliases": ["delhi", "new delhi", "noida", "gurgaon", "gurugram", "faridabad"],
        "lat": 28.6139, "lon": 77.2090,
        "annual_mm": 790.0,
        "monthly_mm": [18.0, 20.0, 14.0, 12.0, 28.0, 82.0, 240.0, 232.0, 118.0, 14.0, 5.0, 7.0],
        "peak_24hr_mm": 100.0,
        "peak_intensity_mm_hr": 60.0,
    },
    "chennai": {
        "display": "Chennai (Fallback Climatology)",
        "aliases": ["chennai", "madras", "kanchipuram"],
        "lat": 13.0827, "lon": 80.2707,
        "annual_mm": 1400.0,
        "monthly_mm": [26.0, 10.0, 8.0, 16.0, 42.0, 58.0, 102.0, 130.0, 145.0, 278.0, 395.0, 190.0],
        "peak_24hr_mm": 140.0,
        "peak_intensity_mm_hr": 70.0,
    },
    "hyderabad": {
        "display": "Hyderabad (Fallback Climatology)",
        "aliases": ["hyderabad", "secunderabad", "telangana"],
        "lat": 17.3850, "lon": 78.4867,
        "annual_mm": 810.0,
        "monthly_mm": [6.0, 9.0, 12.0, 22.0, 35.0, 105.0, 172.0, 185.0, 148.0, 88.0, 22.0, 6.0],
        "peak_24hr_mm": 95.0,
        "peak_intensity_mm_hr": 55.0,
    },
    "kolkata": {
        "display": "Kolkata (Fallback Climatology)",
        "aliases": ["kolkata", "calcutta", "howrah"],
        "lat": 22.5726, "lon": 88.3639,
        "annual_mm": 1650.0,
        "monthly_mm": [14.0, 26.0, 34.0, 55.0, 132.0, 295.0, 360.0, 345.0, 250.0, 115.0, 18.0, 6.0],
        "peak_24hr_mm": 135.0,
        "peak_intensity_mm_hr": 65.0,
    },
    "ahmedabad": {
        "display": "Ahmedabad (Fallback Climatology)",
        "aliases": ["ahmedabad", "gandhinagar", "surat", "vadodara"],
        "lat": 23.0225, "lon": 72.5714,
        "annual_mm": 780.0,
        "monthly_mm": [2.0, 2.0, 1.0, 2.0, 12.0, 96.0, 298.0, 232.0, 116.0, 13.0, 4.0, 2.0],
        "peak_24hr_mm": 110.0,
        "peak_intensity_mm_hr": 60.0,
    },
}

F7_BENCHMARK_PRESETS = {
    "Custom / Pipeline Data": None,
    "Case A: Mumbai 100 m² RCC Roof (2,200 mm/yr, η=80%)": {
        "annual_mm": 2200.0, "storm_mm": 50.0, "intensity_mm_hr": 75.0,
        "eta_mode": "Manual slider", "eta_manual": 0.80,
        "occupants": 4, "per_capita": 135.0,
        "rows": [{"Surface Type": "RCC or Metal Sheet Roof", "Area": 100.0, "Unit": "sq m", "C": 0.85}],
    },
    "Case B: Jaipur 100 m² RCC Roof (600 mm/yr, η=80%)": {
        "annual_mm": 600.0, "storm_mm": 50.0, "intensity_mm_hr": 45.0,
        "eta_mode": "Manual slider", "eta_manual": 0.80,
        "occupants": 4, "per_capita": 135.0,
        "rows": [{"Surface Type": "RCC or Metal Sheet Roof", "Area": 100.0, "Unit": "sq m", "C": 0.85}],
    },
    "Case C: Mixed Catchment — Mumbai (2,200 mm/yr, η=80%)": {
        "annual_mm": 2200.0, "storm_mm": 50.0, "intensity_mm_hr": 75.0,
        "eta_mode": "Manual slider", "eta_manual": 0.80,
        "occupants": 4, "per_capita": 135.0,
        "rows": [
            {"Surface Type": "RCC or Metal Sheet Roof", "Area": 100.0, "Unit": "sq m", "C": 0.85},
            {"Surface Type": "Paved Area or Concrete Yard", "Area": 50.0, "Unit": "sq m", "C": 0.70},
            {"Surface Type": "Lawn or Garden", "Area": 50.0, "Unit": "sq m", "C": 0.15},
        ],
    },
    "API Spec Example: Kalyan (100 m² RCC + 50 m² Yard, η=85%)": {
        "annual_mm": 2200.0, "storm_mm": 50.0, "intensity_mm_hr": 80.0,
        "eta_mode": "Dynamic (toggles)", "first_flush": True, "gutter_mesh": True, "roof_condition": "good",
        "occupants": 4, "per_capita": 135.0,
        "rows": [
            {"Surface Type": "RCC or Metal Sheet Roof", "Area": 100.0, "Unit": "sq m", "C": 0.85},
            {"Surface Type": "Paved Area or Concrete Yard", "Area": 50.0, "Unit": "sq m", "C": 0.70},
        ],
    },
    "Housing Society (500 m² Roof + 300 m² Parking + 200 m² Lawn)": {
        "annual_mm": 2200.0, "storm_mm": 65.0, "intensity_mm_hr": 75.0,
        "eta_mode": "Dynamic (toggles)", "first_flush": True, "gutter_mesh": True, "roof_condition": "good",
        "occupants": 40, "per_capita": 135.0,
        "rows": [
            {"Surface Type": "RCC or Metal Sheet Roof", "Area": 500.0, "Unit": "sq m", "C": 0.85},
            {"Surface Type": "Paved Area or Concrete Yard", "Area": 300.0, "Unit": "sq m", "C": 0.70},
            {"Surface Type": "Lawn or Garden", "Area": 200.0, "Unit": "sq m", "C": 0.15},
        ],
    },
}


def get_fallback_climatology(city_name: str, lat: float, lon: float) -> dict:
    """Return offline district-level historical climatology JSON by city name or nearest coordinates."""
    city_l = (city_name or "").strip().lower()
    for key, rec in CITY_CLIMATOLOGY_FALLBACK.items():
        if any(alias in city_l for alias in rec["aliases"]):
            return {
                "source_name": rec["display"],
                "annual_mm": float(rec["annual_mm"]),
                "monthly_mm": [float(v) for v in rec["monthly_mm"]],
                "peak_24hr_mm": float(rec["peak_24hr_mm"]),
                "peak_intensity_mm_hr": float(rec["peak_intensity_mm_hr"]),
                "is_fallback": True,
                "fallback_key": key,
            }
    # Nearest fallback by Euclidean degree distance (Demo City defaults to Kalyan/Mumbai monsoon profile)
    if abs(lat) < 0.01 and abs(lon) < 0.01:
        rec = CITY_CLIMATOLOGY_FALLBACK["kalyan_mumbai"]
        return {
            "source_name": "Demo Monsoon Climatology (Kalyan/Mumbai baseline)",
            "annual_mm": float(rec["annual_mm"]),
            "monthly_mm": [float(v) for v in rec["monthly_mm"]],
            "peak_24hr_mm": float(rec["peak_24hr_mm"]),
            "peak_intensity_mm_hr": float(rec["peak_intensity_mm_hr"]),
            "is_fallback": True,
            "fallback_key": "kalyan_mumbai",
        }
    best_key, best_dist = "kalyan_mumbai", float("inf")
    for key, rec in CITY_CLIMATOLOGY_FALLBACK.items():
        d = math.hypot(lat - rec["lat"], lon - rec["lon"])
        if d < best_dist:
            best_dist, best_key = d, key
    rec = CITY_CLIMATOLOGY_FALLBACK[best_key]
    return {
        "source_name": f"{rec['display']} (nearest regional fallback)",
        "annual_mm": float(rec["annual_mm"]),
        "monthly_mm": [float(v) for v in rec["monthly_mm"]],
        "peak_24hr_mm": float(rec["peak_24hr_mm"]),
        "peak_intensity_mm_hr": float(rec["peak_intensity_mm_hr"]),
        "is_fallback": True,
        "fallback_key": best_key,
    }


def fetch_historical_rainfall(lat: float, lon: float, years: int = 5) -> dict:
    """Fetch multi-year daily precipitation from Open-Meteo ERA5 Historical Archive API."""
    end_year = datetime.now().year - 1
    start_year = end_year - max(1, int(years)) + 1
    params = {
        "latitude": round(float(lat), 5),
        "longitude": round(float(lon), 5),
        "start_date": f"{start_year}-01-01",
        "end_date": f"{end_year}-12-31",
        "daily": "precipitation_sum",
        "timezone": "auto",
    }
    resp = requests.get(ARCHIVE_RAINFALL_URL, params=params, timeout=18)
    resp.raise_for_status()
    data = resp.json()
    daily = data.get("daily") or {}
    times = daily.get("time") or []
    precip = daily.get("precipitation_sum") or []
    if not times or len(times) != len(precip):
        raise ValueError("Incomplete historical precipitation series")

    df = pd.DataFrame({
        "date": pd.to_datetime(times, errors="coerce"),
        "rain_mm": pd.to_numeric(pd.Series(precip), errors="coerce").fillna(0.0).clip(lower=0.0),
    }).dropna(subset=["date"])
    if df.empty:
        raise ValueError("Empty historical precipitation dataset")

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    yearly_totals = df.groupby("year")["rain_mm"].sum()
    annual_mm = float(yearly_totals.mean())
    monthly_means = df.groupby(["year", "month"])["rain_mm"].sum().groupby("month").mean()
    monthly_arr = [round(float(monthly_means.get(m, 0.0)), 1) for m in range(1, 13)]
    peak_24hr = float(df["rain_mm"].max())

    if annual_mm <= 0.0:
        raise ValueError("Zero historical rainfall returned")

    return {
        "source_name": f"Open-Meteo ERA5 ({start_year}–{end_year}, {int(years)}-yr avg)",
        "annual_mm": round(annual_mm, 1),
        "monthly_mm": monthly_arr,
        "peak_24hr_mm": round(peak_24hr, 1),
        "peak_intensity_mm_hr": round(max(25.0, min(120.0, peak_24hr * 0.45)), 1),
        "is_fallback": False,
        "fallback_key": None,
    }


@st.cache_data(show_spinner=False, ttl=86400)
def load_historical_rainfall(lat: float, lon: float, city_name: str, years: int = 5, demo: bool = False) -> dict:
    """Return historical rainfall summary with automatic offline JSON fallback."""
    if demo:
        return get_fallback_climatology(city_name, lat, lon)
    try:
        return fetch_historical_rainfall(lat, lon, years=years)
    except Exception:
        fb = get_fallback_climatology(city_name, lat, lon)
        fb["source_name"] += " [API unavailable]"
        return fb


def compute_collection_efficiency(
    first_flush_installed: bool = True,
    gutter_mesh_installed: bool = True,
    roof_condition: str = "good",
) -> tuple[float, dict]:
    """Compute realistic collection efficiency η from explicit loss components.

    All installed + good condition -> 1 - (0.05 + 0.05 + 0.05) = 0.85 (85%).
    """
    cond = str(roof_condition).strip().lower()
    wetting_map = {"good": 0.05, "fair": 0.08, "aged": 0.11}
    first_flush_loss = 0.05 if first_flush_installed else 0.08
    gutter_loss = 0.05 if gutter_mesh_installed else 0.09
    wetting_loss = wetting_map.get(cond, 0.08)
    eta = float(np.clip(1.0 - (first_flush_loss + gutter_loss + wetting_loss), 0.65, 0.95))
    return round(eta, 4), {
        "first_flush_loss": round(first_flush_loss, 4),
        "gutter_loss": round(gutter_loss, 4),
        "wetting_loss": round(wetting_loss, 4),
    }


def _scale_monthly_distribution(base_monthly_mm: list[float], target_annual_mm: float) -> list[float]:
    base_sum = sum(max(0.0, float(v)) for v in base_monthly_mm)
    target = max(0.0, float(target_annual_mm))
    if base_sum <= 1e-9 or target <= 0.0:
        return [round(target / 12.0, 2) for _ in range(12)]
    factor = target / base_sum
    return [round(max(0.0, float(v)) * factor, 2) for v in base_monthly_mm]


def estimate_water_collection(
    catchments: list[dict],
    annual_rainfall_mm: float,
    monthly_rainfall_mm: list[float],
    eta: float,
    storm_depth_mm: float = 50.0,
    peak_intensity_mm_hr: float = 75.0,
    occupants: int = 4,
    per_capita_lpd: float = 135.0,
    municipal_tariff_inr_per_kl: float = 10.0,
    tanker_price_inr_per_10kl: float = 1500.0,
    loss_breakdown: dict | None = None,
) -> dict:
    """Feature 7 core calculation engine: Harvestable Water = [Σ(A_i × C_i)] × R × η.

    Each catchment dict expects: {"surface_key": str, "area_sqm": float, "C": float}.
    """
    eta_c = float(np.clip(eta, 0.01, 1.0))
    R_ann = max(0.0, float(annual_rainfall_mm))
    R_storm = max(0.0, float(storm_depth_mm))
    I_peak = max(0.0, float(peak_intensity_mm_hr))
    occ = max(0, int(occupants))
    lpd = max(0.0, float(per_capita_lpd))

    monthly_scaled = _scale_monthly_distribution(monthly_rainfall_mm, R_ann)

    rows = []
    total_area = 0.0
    eff_area = 0.0
    clean_roof_area = 0.0
    clean_roof_eff = 0.0
    imp_ground_area = 0.0
    open_yard_area = 0.0

    for item in catchments:
        key = str(item.get("surface_key", "rcc_roof"))
        meta = CATCHMENT_LOOKUP.get(key, CATCHMENT_LOOKUP["rcc_roof"])
        area = max(0.0, float(item.get("area_sqm", 0.0)))
        c_val = float(np.clip(item.get("C", meta["C"]), 0.0, 1.0))
        eff = area * c_val
        gross_rain = area * R_ann
        gross_runoff = eff * R_ann
        harvest_l = gross_runoff * eta_c

        total_area += area
        eff_area += eff
        if meta["is_roof"]:
            clean_roof_area += area
            clean_roof_eff += eff
        elif meta["is_impervious_ground"]:
            imp_ground_area += area
        else:
            open_yard_area += area

        rows.append({
            "surface_key": key,
            "Surface": meta["label"],
            "Area (m²)": round(area, 2),
            "C": round(c_val, 3),
            "Effective Area (m²)": round(eff, 2),
            "Gross Rain (L/yr)": round(gross_rain, 0),
            "Gross Runoff (L/yr)": round(gross_runoff, 0),
            "Harvestable (L/yr)": round(harvest_l, 0),
            "Clean Roof?": "Yes" if meta["is_roof"] else "No (filter/recharge)",
        })

    c_df = pd.DataFrame(rows)
    weighted_c = (eff_area / total_area) if total_area > 0 else 0.0
    ground_area = max(0.0, total_area - clean_roof_area)
    # Impervious ground ratio relative to total plot (matches spec Section 6.2 & Decision Matrix)
    imp_ground_ratio = (imp_ground_area / total_area) if total_area > 0 else 0.0
    imp_of_ground_ratio = (imp_ground_area / ground_area) if ground_area > 0 else 0.0

    gross_rain_ann_L = total_area * R_ann
    gross_runoff_ann_L = eff_area * R_ann
    annual_harvest_L = gross_runoff_ann_L * eta_c
    monthly_avg_L = annual_harvest_L / 12.0
    single_storm_L = eff_area * R_storm * eta_c
    clean_roof_harvest_L = clean_roof_eff * R_ann * eta_c
    clean_roof_storm_L = clean_roof_eff * R_storm * eta_c

    # Peak storm runoff via Rational Formula: Q (m³/hr) = C * I (mm/hr) * A (m²) / 1000
    peak_runoff_m3_hr = (weighted_c * I_peak * total_area) / 1000.0
    peak_runoff_m3_s = peak_runoff_m3_hr / 3600.0

    # Monthly harvest schedule
    monthly_harvest_L = [round(eff_area * rm * eta_c, 1) for rm in monthly_scaled]
    monthly_df = pd.DataFrame({
        "Month": MONTH_NAMES,
        "Rainfall (mm)": monthly_scaled,
        "Gross Runoff (L)": [round(eff_area * rm, 0) for rm in monthly_scaled],
        "Harvestable (L)": [round(v, 0) for v in monthly_harvest_L],
        "Season": ["Monsoon" if m in ("Jun", "Jul", "Aug", "Sep") else "Non-Monsoon" for m in MONTH_NAMES],
    })

    # Water & cost savings
    daily_demand_L = occ * lpd
    days_covered = (annual_harvest_L / daily_demand_L) if daily_demand_L > 0 else 0.0
    tankers_saved = annual_harvest_L / 10000.0
    municipal_savings_inr = (annual_harvest_L / 1000.0) * max(0.0, float(municipal_tariff_inr_per_kl))
    tanker_savings_inr = tankers_saved * max(0.0, float(tanker_price_inr_per_10kl))

    # Loss waterfall decomposition (sum of losses matches gross_runoff - annual_harvest)
    total_loss_L = max(0.0, gross_runoff_ann_L - annual_harvest_L)
    if loss_breakdown:
        raw_sum = sum(loss_breakdown.values()) or 1.0
        ff_L = total_loss_L * (loss_breakdown["first_flush_loss"] / raw_sum)
        gt_L = total_loss_L * (loss_breakdown["gutter_loss"] / raw_sum)
        wt_L = total_loss_L * (loss_breakdown["wetting_loss"] / raw_sum)
    else:
        ff_L = total_loss_L * 0.40
        gt_L = total_loss_L * 0.35
        wt_L = total_loss_L * 0.25

    monsoon_share_pct = (
        monthly_df.loc[monthly_df["Season"] == "Monsoon", "Harvestable (L)"].sum()
        / max(annual_harvest_L, 1e-9) * 100.0
    ) if annual_harvest_L > 0 else 0.0

    return {
        "total_area_sqm": round(total_area, 2),
        "effective_area_sqm": round(eff_area, 2),
        "weighted_c": round(weighted_c, 4),
        "eta": round(eta_c, 4),
        "collection_efficiency_pct": round(eta_c * 100.0, 1),
        "annual_rainfall_mm": round(R_ann, 1),
        "monthly_mm": monthly_scaled,
        "storm_depth_mm": round(R_storm, 1),
        "peak_intensity_mm_hr": round(I_peak, 1),
        "gross_rain_ann_L": round(gross_rain_ann_L, 0),
        "gross_runoff_ann_L": round(gross_runoff_ann_L, 0),
        "surface_infiltration_L": round(max(0.0, gross_rain_ann_L - gross_runoff_ann_L), 0),
        "annual_harvest_L": round(annual_harvest_L, 0),
        "monthly_avg_L": round(monthly_avg_L, 0),
        "single_storm_L": round(single_storm_L, 0),
        "clean_roof_area_sqm": round(clean_roof_area, 2),
        "clean_roof_harvest_L": round(clean_roof_harvest_L, 0),
        "clean_roof_storm_L": round(clean_roof_storm_L, 0),
        "impervious_ground_area_sqm": round(imp_ground_area, 2),
        "impervious_ground_ratio": round(imp_ground_ratio, 3),
        "imp_of_ground_ratio": round(imp_of_ground_ratio, 3),
        "open_yard_area_sqm": round(open_yard_area, 2),
        "peak_runoff_m3_hr": round(peak_runoff_m3_hr, 2),
        "peak_runoff_m3_s": round(peak_runoff_m3_s, 5),
        "daily_demand_L": round(daily_demand_L, 1),
        "days_covered": round(days_covered, 1),
        "tanker_10kl_equiv": round(tankers_saved, 2),
        "municipal_savings_inr": round(municipal_savings_inr, 0),
        "tanker_savings_inr": round(tanker_savings_inr, 0),
        "monsoon_share_pct": round(monsoon_share_pct, 1),
        "loss_first_flush_L": round(ff_L, 0),
        "loss_gutter_L": round(gt_L, 0),
        "loss_wetting_L": round(wt_L, 0),
        "catchments_df": c_df,
        "monthly_df": monthly_df,
    }


def _seed_f7_df_from_surface(surf: dict) -> pd.DataFrame:
    df_s = surf["df"]
    map_s = {
        "Rooftops": ("RCC or Metal Sheet Roof", 0.85),
        "Roads & Pavements": ("Paved Area or Concrete Yard", 0.70),
        "Concrete": ("Paved Area or Concrete Yard", 0.70),
        "Gardens & Open Soil": ("Lawn or Garden", 0.15),
    }
    agg: dict[str, float] = {}
    for _, row in df_s.iterrows():
        s_name = row["Surface"]
        a_m2 = float(row["Area (m²)"])
        if a_m2 <= 0:
            continue
        lbl = map_s.get(s_name, ("Paved Area or Concrete Yard", 0.70))[0]
        agg[lbl] = agg.get(lbl, 0.0) + a_m2
    rows = [
        {"Surface Type": lbl, "Area": round(val, 1), "Unit": "sq m", "C": CATCHMENT_LOOKUP[LABEL_TO_CATCH_KEY[lbl]]["C"]}
        for lbl, val in agg.items()
    ]
    return pd.DataFrame(rows) if rows else pd.DataFrame([
        {"Surface Type": "RCC or Metal Sheet Roof", "Area": 100.0, "Unit": "sq m", "C": 0.85},
    ])


def render_collection(selected: dict, demo: bool) -> None:
    sb = st.sidebar
    sb.subheader(":material/analytics: Collection Settings")
    place, lat, lon = label(selected), selected["latitude"], selected["longitude"]

    preset_name = sb.selectbox("Benchmark preset / scenario", list(F7_BENCHMARK_PRESETS.keys()), key="f7_preset")
    preset = F7_BENCHMARK_PRESETS[preset_name]

    hist_years = sb.slider("Historical rainfall window (years)", 3, 10, 5, key="f7_hist_years", disabled=demo or preset is not None)
    clim = load_historical_rainfall(lat, lon, selected.get("name", place), years=hist_years, demo=demo)

    # Pull optional upstream defaults from F1/F3/F4/F6
    surf = _stored("surface", place)
    dr = _stored("drainage", place)
    rwh = _stored("rwh_locations", place)
    rain_fc = get_rain(selected, demo)

    default_ann = float(preset["annual_mm"]) if preset else float(clim["annual_mm"])
    default_storm = float(preset["storm_mm"]) if preset else 50.0
    default_i = float(preset["intensity_mm_hr"]) if preset else (
        float(dr["i_mm"]) if dr and dr.get("i_mm", 0) > 0 else (
            float(rain_fc["hourly_mm"]) if rain_fc and rain_fc["hourly_mm"] > 0 else float(clim["peak_intensity_mm_hr"])
        )
    )

    with sb.expander("Rainfall & peak intensity", expanded=True):
        override_rain = st.checkbox("Override rainfall values", value=preset is not None, key=f"f7_ovr_{preset_name}")
        if override_rain:
            annual_mm = st.number_input("Annual rainfall R (mm/yr)", 0.0, 10000.0, default_ann, 25.0, key=f"f7_ann_{preset_name}")
            storm_mm = st.number_input("Single storm day depth (mm)", 0.0, 500.0, default_storm, 5.0, key=f"f7_stm_{preset_name}")
            peak_i = st.number_input("Peak rainfall intensity I (mm/hr)", 1.0, 300.0, max(1.0, default_i), 5.0, key=f"f7_i_{preset_name}")
        else:
            annual_mm = default_ann
            storm_mm = default_storm
            peak_i = max(1.0, default_i)
            st.caption(f"Annual: **{annual_mm:,.0f} mm** | Storm: **{storm_mm:.0f} mm** | I: **{peak_i:.1f} mm/hr**")

    with sb.expander("Collection efficiency (η)", expanded=True):
        eta_mode_default = preset.get("eta_mode", "Dynamic (toggles)") if preset else "Dynamic (toggles)"
        eta_mode = st.radio(
            "Efficiency calculation",
            ["Dynamic (toggles)", "Manual slider"],
            index=0 if eta_mode_default == "Dynamic (toggles)" else 1,
            key=f"f7_eta_mode_{preset_name}",
        )
        if eta_mode == "Dynamic (toggles)":
            ff_def = preset.get("first_flush", True) if preset else True
            gm_def = preset.get("gutter_mesh", True) if preset else True
            rc_def = preset.get("roof_condition", "good") if preset else "good"
            first_flush_on = st.checkbox("First-flush diverter installed (5% vs 8% loss)", value=ff_def, key=f"f7_ff_{preset_name}")
            gutter_mesh_on = st.checkbox("Gutter leaf mesh fitted (5% vs 9% loss)", value=gm_def, key=f"f7_gm_{preset_name}")
            roof_cond = st.selectbox(
                "Roof surface condition",
                ["good", "fair", "aged"],
                index=["good", "fair", "aged"].index(rc_def),
                format_func=lambda v: {"good": "Good / New (5% wetting loss)", "fair": "Fair (8% wetting loss)", "aged": "Aged / Cracked (11% wetting loss)"}[v],
                key=f"f7_rc_{preset_name}",
            )
            eta_val, loss_bd = compute_collection_efficiency(first_flush_on, gutter_mesh_on, roof_cond)
            st.caption(f"Calculated η = **{eta_val * 100:.1f}%**")
        else:
            first_flush_on, gutter_mesh_on, roof_cond = True, True, "good"
            eta_def = float(preset.get("eta_manual", 0.80)) if preset else 0.80
            eta_val = st.slider("Collection efficiency η", 0.65, 0.95, eta_def, 0.01, key=f"f7_eta_sl_{preset_name}")
            total_l = max(0.01, 1.0 - eta_val)
            loss_bd = {
                "first_flush_loss": round(total_l * 0.40, 4),
                "gutter_loss": round(total_l * 0.35, 4),
                "wetting_loss": round(total_l * 0.25, 4),
            }

    with sb.expander("Demand & tariff assumptions", expanded=False):
        occ_def = int(preset.get("occupants", 4)) if preset else 4
        lpd_def = float(preset.get("per_capita", 135.0)) if preset else 135.0
        occupants = st.number_input("Household / building occupants", 1, 5000, occ_def, 1, key=f"f7_occ_{preset_name}")
        per_capita = st.number_input("Daily demand per person (L/day)", 30.0, 500.0, lpd_def, 5.0, key=f"f7_lpd_{preset_name}")
        mun_tariff = st.number_input("Municipal water tariff (INR/kL)", 0.0, 200.0, 10.0, 1.0, key="f7_mun_inr")
        tanker_price = st.number_input("Private 10,000 L tanker price (INR)", 0.0, 10000.0, 1500.0, 100.0, key="f7_tnk_inr")
        st.caption(
            "Reference baselines (override for current rates): BMC Mumbai rules (Apr 2015) Rs. 4.32–90/kL; "
            "KDMC Kalyan-Dombivli (Feb 2019) Rs. 7/kL (proposed Rs. 10/kL)."
        )

    _render_module_header(
        "Potential Water Collection Estimation (Feature 7)",
        "Catchment-scale rainwater yield (A × R × C × η), dynamic loss breakdown, tanker equivalents, and cost savings.",
        demo,
    )

    if clim["is_fallback"] and not override_rain:
        st.info(
            f"Offline climatology cache active: **{clim['source_name']}** ({clim['annual_mm']:,.0f} mm/yr). "
            "Enable *Override rainfall values* in the sidebar to enter custom measurements.",
            icon=":material/cloud_off:",
        )
    elif override_rain:
        st.caption(f"Rainfall source: Custom / Preset override (**{annual_mm:,.0f} mm/yr**, monthly pattern scaled from {clim['source_name']}).")
    else:
        st.caption(f"Rainfall source: **{clim['source_name']}** ({annual_mm:,.0f} mm/yr).")

    # Catchment input builder with pipeline import options
    with st.container(border=True):
        st.markdown("**1. Define catchment surface(s)**")
        src_options = ["Manual / Mixed Entry"]
        if surf:
            src_options.append("Import from Surface Analysis (Step 3)")
        if rwh:
            src_options.append("Import Eligible Rooftops (Step 6)")

        if preset is not None:
            seed_df = pd.DataFrame(preset["rows"])
            st.caption(f"Preset loaded: **{preset_name}**. Edit rows below to explore variations.")
        else:
            src_pick = _segmented("Catchment source", src_options, default=src_options[0], key="f7_catch_src")
            if src_pick == "Import from Surface Analysis (Step 3)" and surf:
                seed_df = _seed_f7_df_from_surface(surf)
                st.caption(f"Imported mixed surfaces from Step 3 ({surf['A_total_m2']:,.0f} m² total).")
            elif src_pick == "Import Eligible Rooftops (Step 6)" and rwh:
                elig_rf = rwh["df"][(rwh["df"]["safety_passed"]) & (rwh["df"]["site_type"] == "Rooftop")]
                rf_area = float(elig_rf["area_m2"].sum()) if not elig_rf.empty else 100.0
                seed_df = pd.DataFrame([
                    {"Surface Type": "RCC or Metal Sheet Roof", "Area": round(rf_area, 1), "Unit": "sq m", "C": 0.85},
                ])
                st.caption(f"Imported {len(elig_rf)} safety-passed rooftop(s) totaling **{rf_area:,.1f} m²** from Step 6.")
            else:
                seed_df = pd.DataFrame([
                    {"Surface Type": "RCC or Metal Sheet Roof", "Area": 100.0, "Unit": "sq m", "C": 0.85},
                    {"Surface Type": "Paved Area or Concrete Yard", "Area": 50.0, "Unit": "sq m", "C": 0.70},
                    {"Surface Type": "Lawn or Garden", "Area": 50.0, "Unit": "sq m", "C": 0.15},
                ])

        edited = st.data_editor(
            seed_df,
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            key=f"f7_editor_{preset_name}_{'custom' if preset else st.session_state.get('f7_catch_src', 'man')}",
            column_config={
                "Surface Type": st.column_config.SelectboxColumn("Surface Type", options=CATCHMENT_LABELS, required=True),
                "Area": st.column_config.NumberColumn("Plan Area", min_value=0.0, step=5.0, format="%.1f", required=True),
                "Unit": st.column_config.SelectboxColumn("Unit", options=["sq m", "sq ft"], default="sq m", required=True),
                "C": st.column_config.NumberColumn("Runoff Coeff C", min_value=0.0, max_value=1.0, step=0.05, format="%.2f"),
            },
        )
        st.caption(
            "**Important:** Enter horizontal **plan (top-view)** catchment area, NOT sloped roof surface area (1 sq ft = 0.0929 m²). "
            "Runoff from paved yards/roads carries silt/oil—route it to permeable pavements, rain gardens, or filtered recharge pits rather than indoor tanks."
        )

    catchments: list[dict] = []
    for _, row in edited.iterrows():
        s_lbl = row.get("Surface Type")
        if s_lbl not in LABEL_TO_CATCH_KEY:
            continue
        s_key = LABEL_TO_CATCH_KEY[s_lbl]
        raw_area = _num(row.get("Area"))
        if raw_area is None or raw_area <= 0:
            continue
        unit = str(row.get("Unit", "sq m")).strip().lower()
        area_sqm = raw_area * SQFT_TO_SQM if unit == "sq ft" else raw_area
        c_val = _num(row.get("C"))
        if c_val is None:
            c_val = CATCHMENT_LOOKUP[s_key]["C"]
        catchments.append({"surface_key": s_key, "area_sqm": area_sqm, "C": c_val})

    if not catchments:
        st.warning("Add at least one catchment row with a positive plan area.")
        return

    res = estimate_water_collection(
        catchments=catchments,
        annual_rainfall_mm=annual_mm,
        monthly_rainfall_mm=clim["monthly_mm"],
        eta=eta_val,
        storm_depth_mm=storm_mm,
        peak_intensity_mm_hr=peak_i,
        occupants=occupants,
        per_capita_lpd=per_capita,
        municipal_tariff_inr_per_kl=mun_tariff,
        tanker_price_inr_per_10kl=tanker_price,
        loss_breakdown=loss_bd,
    )

    api_request = {
        "location": {"lat": round(lat, 4), "lon": round(lon, 4), "city": selected.get("name", place)},
        "catchments": [{"surface_type": c["surface_key"], "area_sqm": round(c["area_sqm"], 2)} for c in catchments],
        "efficiency_inputs": {
            "first_flush_installed": bool(first_flush_on),
            "gutter_mesh_installed": bool(gutter_mesh_on),
            "roof_condition": roof_cond,
        },
        "usage": {
            "occupants": int(occupants),
            "per_capita_lpd": float(per_capita),
            "municipal_tariff_inr_per_kl": float(mun_tariff),
            "tanker_price_inr_per_10kl": float(tanker_price),
        },
    }
    api_response = {
        "rainfall_source": clim["source_name"] if not override_rain else f"User/Preset override ({annual_mm:,.0f} mm/yr)",
        "annual_rainfall_mm": res["annual_rainfall_mm"],
        "effective_area_sqm": res["effective_area_sqm"],
        "collection_efficiency_pct": res["collection_efficiency_pct"],
        "annual_harvest_litres": int(res["annual_harvest_L"]),
        "monthly_avg_litres": int(res["monthly_avg_L"]),
        "single_50mm_storm_litres": int(round(res["effective_area_sqm"] * 50.0 * res["eta"])),
        "savings": {
            "daily_demand_litres": res["daily_demand_L"],
            "days_covered_volumetric": res["days_covered"],
            "tanker_10kl_equivalents": res["tanker_10kl_equiv"],
            "annual_municipal_savings_inr": int(res["municipal_savings_inr"]),
            "annual_tanker_offset_inr": int(res["tanker_savings_inr"]),
        },
        "peak_runoff_m3_per_hr": res["peak_runoff_m3_hr"],
    }

    st.session_state["collection"] = {
        "place": place,
        **res,
        "rainfall_source": api_response["rainfall_source"],
        "is_fallback": clim["is_fallback"],
        "api_request": api_request,
        "api_response": api_response,
    }

    # KPI Row
    m = st.columns(5)
    _metric_card(m[0], "Annual Harvest", f"{res['annual_harvest_L']:,.0f} L", delta=f"{res['annual_harvest_L'] / 1000:,.1f} kL/yr", delta_color="off")
    _metric_card(m[1], "Monthly Average", f"{res['monthly_avg_L']:,.0f} L", delta=f"{res['monsoon_share_pct']:.0f}% Jun–Sep", delta_color="off")
    _metric_card(m[2], f"Single {storm_mm:g} mm Storm", f"{res['single_storm_L']:,.0f} L", delta=f"Peak Q: {res['peak_runoff_m3_hr']:.1f} m³/hr", delta_color="off")
    _metric_card(m[3], "Demand Offset", f"{res['days_covered']:.0f} days", delta=f"{res['tanker_10kl_equiv']:.1f} × 10kL tankers", delta_color="off")
    _metric_card(m[4], "Collection Efficiency", f"{res['collection_efficiency_pct']:.1f}%", delta=f"Eff. area {res['effective_area_sqm']:.1f} m²", delta_color="off")

    st.warning(
        f"**Monsoon-skew caveat:** ~**{res['monsoon_share_pct']:.0f}%** of annual rainfall falls during Jun–Sep. "
        f"Volumetric coverage (**{res['days_covered']:.0f} days**) does not guarantee year-round uninterrupted supply without dry-season storage. "
        f"Size storage tanks for at least **1 heavy storm day ({res['single_storm_L']:,.0f} L)** and route surplus overflow to groundwater recharge.",
        icon=":material/info:",
    )

    tabs = st.tabs([
        ":material/bar_chart: Monthly Yield & Monsoon",
        ":material/waterfall_chart: Efficiency Waterfall",
        ":material/savings: Savings & Benchmarks",
        ":material/code: Data & API Contract",
    ])

    with tabs[0]:
        mdf = res["monthly_df"]
        fig_m = go.Figure()
        bar_cols = ["#38bdf8" if s == "Monsoon" else "#64748b" for s in mdf["Season"]]
        fig_m.add_bar(
            x=mdf["Month"], y=mdf["Harvestable (L)"], name="Harvestable Water (L)",
            marker_color=bar_cols, text=[f"{v:,.0f}" if v >= 1000 else "" for v in mdf["Harvestable (L)"]],
            textposition="outside",
        )
        fig_m.add_trace(go.Scatter(
            x=mdf["Month"], y=mdf["Rainfall (mm)"], name="Rainfall (mm)",
            mode="lines+markers", line=dict(color="#f59e0b", width=2), yaxis="y2",
        ))
        fig_m.add_hline(y=res["monthly_avg_L"], line_dash="dot", line_color="#22c55e", annotation_text="Flat monthly avg")
        _style_fig(
            fig_m, title="Monthly Harvestable Water (L) vs Rainfall (mm)",
            height=390, yaxis_title="Harvestable Water (L)",
            yaxis2=dict(title="Rainfall (mm)", overlaying="y", side="right", showgrid=False),
        )
        st.plotly_chart(fig_m, width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            fig_vs = go.Figure(go.Bar(
                x=["Daily Demand", f"Single {storm_mm:g} mm Storm", "Clean Roof Storm", "10 kL Tanker"],
                y=[res["daily_demand_L"], res["single_storm_L"], res["clean_roof_storm_L"], 10000.0],
                marker_color=["#a78bfa", "#38bdf8", "#22c55e", "#f59e0b"],
                text=[f"{v:,.0f} L" for v in (res["daily_demand_L"], res["single_storm_L"], res["clean_roof_storm_L"], 10000.0)],
                textposition="outside",
            ))
            _style_fig(fig_vs, title="Event Yield vs Household Demand Benchmarks", yaxis_title="Litres", height=320)
            st.plotly_chart(fig_vs, width="stretch")
        with c2:
            st.markdown("**Catchment engineering breakdown**")
            st.dataframe(res["catchments_df"][["Surface", "Area (m²)", "C", "Effective Area (m²)", "Harvestable (L/yr)", "Clean Roof?"]], hide_index=True, width="stretch")

    with tabs[1]:
        fig_wf = go.Figure(go.Waterfall(
            orientation="v",
            measure=["absolute", "relative", "total", "relative", "relative", "relative", "total"],
            x=[
                "Gross Rain\non Plot", "Infiltration /\nSurface (1−C)", "Gross\nRunoff",
                "First-Flush\nDiversion", "Gutter Splash\n& Overflow", "Wetting &\nEvaporation", "Net Harvest\n(Usable)",
            ],
            y=[
                res["gross_rain_ann_L"], -res["surface_infiltration_L"], 0,
                -res["loss_first_flush_L"], -res["loss_gutter_L"], -res["loss_wetting_L"], 0,
            ],
            text=[
                f"{res['gross_rain_ann_L']:,.0f}", f"-{res['surface_infiltration_L']:,.0f}", f"{res['gross_runoff_ann_L']:,.0f}",
                f"-{res['loss_first_flush_L']:,.0f}", f"-{res['loss_gutter_L']:,.0f}", f"-{res['loss_wetting_L']:,.0f}", f"{res['annual_harvest_L']:,.0f}",
            ],
            textposition="outside",
            increasing=dict(marker=dict(color="#38bdf8")),
            decreasing=dict(marker=dict(color="#ef4444")),
            totals=dict(marker=dict(color="#22c55e")),
            connector=dict(line=dict(color="#94a3b8", width=1, dash="dot")),
        ))
        _style_fig(fig_wf, title="Annual Water Balance & Loss Waterfall (Litres/year)", yaxis_title="Litres / year", height=400)
        st.plotly_chart(fig_wf, width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            fig_pie = go.Figure(go.Pie(
                labels=res["catchments_df"]["Surface"],
                values=res["catchments_df"]["Harvestable (L/yr)"],
                hole=0.55, sort=False,
            ))
            _style_fig(fig_pie, title="Harvest Share by Catchment Surface", height=320)
            st.plotly_chart(fig_pie, width="stretch")
        with c2:
            st.markdown("**Loss component transparency (η)**")
            st.dataframe(
                pd.DataFrame({
                    "Component": ["First-flush diversion", "Gutter splash & overflow", "Surface wetting / evaporation", "Net Collection Efficiency (η)"],
                    "Rate": [
                        f"{loss_bd['first_flush_loss'] * 100:.1f}%",
                        f"{loss_bd['gutter_loss'] * 100:.1f}%",
                        f"{loss_bd['wetting_loss'] * 100:.1f}%",
                        f"{res['collection_efficiency_pct']:.1f}%",
                    ],
                    "Annual Volume (L)": [
                        f"-{res['loss_first_flush_L']:,.0f}",
                        f"-{res['loss_gutter_L']:,.0f}",
                        f"-{res['loss_wetting_L']:,.0f}",
                        f"{res['annual_harvest_L']:,.0f}",
                    ],
                }),
                hide_index=True, width="stretch",
            )
            st.caption("Typical engineering range: 75%–90%. Non-potable ground runoff should be filtered/recharged separately.")

    with tabs[2]:
        s_cols = st.columns(4)
        _metric_card(s_cols[0], "Daily Demand", f"{res['daily_demand_L']:,.0f} L/d", delta=f"{occupants} × {per_capita:g} L/d", delta_color="off")
        _metric_card(s_cols[1], "10 kL Tankers Avoided", f"{res['tanker_10kl_equiv']:.1f} /yr")
        _metric_card(s_cols[2], "Municipal Bill Savings", f"₹{res['municipal_savings_inr']:,.0f} /yr", delta=f"@ ₹{mun_tariff:g}/kL", delta_color="off")
        _metric_card(s_cols[3], "Tanker Offset Savings", f"₹{res['tanker_savings_inr']:,.0f} /yr", delta=f"@ ₹{tanker_price:,.0f}/10kL", delta_color="off")

        st.markdown("**Worked Benchmark Comparison (Spec Section 2.5 vs Your Site)**")
        bench_df = pd.DataFrame([
            {"Scenario": "Case A: Mumbai (100 m² RCC)", "Eff. Area (m²)": 85.0, "Annual Rain (mm)": 2200, "η (%)": 80.0, "Annual Harvest (L)": 149600, "50 mm Storm (L)": 3400, "Days (4 ppl)": 277.0, "10 kL Tankers": 15.0},
            {"Scenario": "Case B: Jaipur (100 m² RCC)", "Eff. Area (m²)": 85.0, "Annual Rain (mm)": 600, "η (%)": 80.0, "Annual Harvest (L)": 40800, "50 mm Storm (L)": 3400, "Days (4 ppl)": 75.6, "10 kL Tankers": 4.1},
            {"Scenario": "Case C: Mixed (Mumbai)", "Eff. Area (m²)": 127.5, "Annual Rain (mm)": 2200, "η (%)": 80.0, "Annual Harvest (L)": 224400, "50 mm Storm (L)": 5100, "Days (4 ppl)": 415.6, "10 kL Tankers": 22.4},
            {"Scenario": "Your Current Site", "Eff. Area (m²)": res["effective_area_sqm"], "Annual Rain (mm)": res["annual_rainfall_mm"], "η (%)": res["collection_efficiency_pct"], "Annual Harvest (L)": int(res["annual_harvest_L"]), "50 mm Storm (L)": int(round(res["effective_area_sqm"] * 50.0 * res["eta"])), "Days (4 ppl)": round(res["annual_harvest_L"] / 540.0, 1), "10 kL Tankers": round(res["tanker_10kl_equiv"], 1)},
        ])
        st.dataframe(bench_df, hide_index=True, width="stretch")

        # Tariff sensitivity chart
        prices = [500, 1000, 1500, 2000, 2500, 3000]
        fig_sens = go.Figure(go.Bar(
            x=[f"₹{p:,}" for p in prices],
            y=[round(res["tanker_10kl_equiv"] * p, 0) for p in prices],
            marker_color=["#22c55e" if abs(p - tanker_price) < 250 else "#38bdf8" for p in prices],
            text=[f"₹{res['tanker_10kl_equiv'] * p:,.0f}" for p in prices],
            textposition="outside",
        ))
        _style_fig(fig_sens, title="Annual Tanker Cost Savings Sensitivity (by 10 kL tanker price)", yaxis_title="INR / year", height=320)
        st.plotly_chart(fig_sens, width="stretch")

    with tabs[3]:
        c_dl1, c_dl2 = st.columns(2)
        c_dl1.download_button(
            "Download Monthly Harvest CSV", res["monthly_df"].to_csv(index=False),
            file_name="feature7_monthly_harvest.csv", mime="text/csv", icon=":material/download:", width="stretch",
        )
        c_dl2.download_button(
            "Download F7 JSON Payload (API Contract)", json.dumps({"request": api_request, "response": api_response}, indent=2),
            file_name="feature7_estimate_api.json", mime="application/json", icon=":material/code:", width="stretch",
        )
        with st.expander("Preview POST /api/v1/estimate Contract", expanded=True):
            c_req, c_res = st.columns(2)
            with c_req:
                st.caption("Request Payload")
                st.json(api_request)
            with c_res:
                st.caption("Response Payload")
                st.json(api_response)

        st.markdown("**Standard CGWB/CPWD Runoff Coefficient Lookup (C)**")
        st.dataframe(
            pd.DataFrame([
                {"Surface Type": v["label"], "Key": k, "C": v["C"], "Notes": v["notes"]}
                for k, v in CATCHMENT_LOOKUP.items()
            ]),
            hide_index=True, width="stretch",
        )

    st.divider()
    _render_handoff_banner(
        "Next in pipeline: Sustainable Stormwater Management Recommendations (Feature 8)",
        f"Annual harvest ({res['annual_harvest_L']:,.0f} L/yr), peak runoff ({res['peak_runoff_m3_hr']:.1f} m³/hr), "
        f"and impervious ratio ({res['impervious_ground_ratio'] * 100:.0f}%) are ready to rank and size all 5 stormwater interventions.",
        target_key="stormwater", target_label="Open Stormwater Recommendations",
    )


# ======================= Feature 8: Sustainable Stormwater Management =======================
SW_SOIL_TYPES = {
    "alluvial_permeable": {"label": "Alluvial / Permeable (Sand-Gravel)", "perm_score": 95.0, "drain_good": True},
    "sandy_loam": {"label": "Sandy Loam (Good Drainage)", "perm_score": 82.0, "drain_good": True},
    "moderate_mixed": {"label": "Mixed / Silty Loam (Moderate)", "perm_score": 60.0, "drain_good": True},
    "impervious_clay": {"label": "Impervious Clay / Hardpan Top Layer", "perm_score": 25.0, "drain_good": False},
    "rocky_low_perm": {"label": "Hard Rock / Very Low Permeability", "perm_score": 15.0, "drain_good": False},
}

SW_DEFAULT_WEIGHTS = {
    "Hydrology Match": 0.35,
    "Site Feasibility": 0.25,
    "Cost / ROI": 0.25,
    "Flood Mitigation Impact": 0.15,
}

SW_STATUS_COLORS = {
    "Primary Match": "#22c55e",
    "Companion": "#38bdf8",
    "Conditional": "#f59e0b",
    "Safety Caution": "#ef4444",
}


def _normalize_sw_weights(weights: dict) -> dict:
    clean = {k: max(0.0, float(weights.get(k, 0.0))) for k in SW_DEFAULT_WEIGHTS}
    total = sum(clean.values())
    if total <= 0:
        return dict(SW_DEFAULT_WEIGHTS)
    return {k: v / total for k, v in clean.items()}


def _recommend_concrete_channel_width(q_target_m3_s: float, depth_m: float, slope: float, n: float = 0.011) -> dict | None:
    """Find smallest standard rectangular concrete channel width handling q_target_m3_s cleanly."""
    if q_target_m3_s <= 0 or depth_m <= 0 or slope <= 0 or n <= 0:
        return None
    for b in [0.3, 0.45, 0.6, 0.75, 0.9, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]:
        cap = drain_capacity("Rectangular", b, depth_m, 0.0, slope, n, 0.0)
        if cap and cap["Q"] >= q_target_m3_s:
            return {"width_m": b, "depth_m": depth_m, **cap}
    return None


def recommend_stormwater_solutions(
    annual_harvest_L: float,
    single_storm_L: float,
    annual_rainfall_mm: float,
    roof_area_sqm: float,
    impervious_ground_ratio: float,
    impervious_ground_area_sqm: float,
    peak_runoff_m3_hr: float,
    soil_type: str = "alluvial_permeable",
    water_table_depth_m: float = 4.0,
    open_yard_area_sqm: float = 40.0,
    has_waterlogging_history: bool = False,
    has_active_water_demand: bool = True,
    limited_tank_space: bool = False,
    contamination_risk: str = "Low",
    step4_worst_dr: float | None = None,
    step5_shortfall_L: float = 0.0,
    drain_b_m: float = 0.45,
    drain_h_m: float = 0.60,
    drain_slope: float = 0.005,
    drain_n: float = 0.011,
    weights: dict | None = None,
) -> dict:
    """Deterministic multi-criteria recommendation & sizing engine across all 5 stormwater interventions."""
    w = _normalize_sw_weights(weights or SW_DEFAULT_WEIGHTS)
    soil = SW_SOIL_TYPES.get(soil_type, SW_SOIL_TYPES["alluvial_permeable"])
    wt = max(0.0, float(water_table_depth_m))
    roof_a = max(0.0, float(roof_area_sqm))
    imp_ratio = float(np.clip(impervious_ground_ratio, 0.0, 1.0))
    imp_area = max(0.0, float(impervious_ground_area_sqm))
    open_a = max(0.0, float(open_yard_area_sqm))
    q_m3_hr = max(0.0, float(peak_runoff_m3_hr))
    q_m3_s = q_m3_hr / 3600.0
    storm_L = max(0.0, float(single_storm_L))
    ann_L = max(0.0, float(annual_harvest_L))
    ann_mm = max(0.0, float(annual_rainfall_mm))
    contam = str(contamination_risk).strip().capitalize()

    # Check existing drain velocity & capacity using Manning's equation (n = 0.011 concrete default)
    existing_cap = drain_capacity("Rectangular", drain_b_m, drain_h_m, 0.0, drain_slope, drain_n, 0.0)
    manning_dr = (q_m3_s / existing_cap["Q"]) if (existing_cap and existing_cap["Q"] > 0) else (9.9 if q_m3_s > 0 else 0.0)
    manning_v = existing_cap["V"] if existing_cap else 0.0
    vel_ok = (0.6 <= manning_v <= 3.0)
    drain_overloaded = (manning_dr > 1.0) or (step4_worst_dr is not None and step4_worst_dr > 1.0)
    upgraded_ch = _recommend_concrete_channel_width(q_m3_s, max(0.6, drain_h_m), max(0.003, drain_slope), drain_n)

    def _fit(h: float, s: float, c: float, f: float) -> tuple[float, dict, dict]:
        sub = {
            "Hydrology Match": float(np.clip(h, 0, 100)),
            "Site Feasibility": float(np.clip(s, 0, 100)),
            "Cost / ROI": float(np.clip(c, 0, 100)),
            "Flood Mitigation Impact": float(np.clip(f, 0, 100)),
        }
        pts = {k: round(sub[k] * w[k], 2) for k in w}
        return round(sum(pts.values()), 1), sub, pts

    items: list[dict] = []

    # ---- 1. Rainwater Harvesting (RWH) System ----
    rwh_primary = (roof_a >= 30.0) and has_active_water_demand
    rwh_h = (92.0 if roof_a >= 30 else 35.0) + (8.0 if ann_L >= 50000 else 0.0)
    rwh_s = 90.0 if (roof_a >= 30 and not limited_tank_space) else (62.0 if roof_a >= 30 else 30.0)
    rwh_c = 95.0 if (has_active_water_demand and ann_L >= 40000) else (60.0 if has_active_water_demand else 30.0)
    rwh_f = 68.0 if storm_L >= 3000 else 50.0
    if limited_tank_space:
        rwh_f -= 12.0
    rwh_score, rwh_sub, rwh_pts = _fit(rwh_h, rwh_s, rwh_c, rwh_f)
    rec_tank_L = int(math.ceil(max(storm_L, step5_shortfall_L, 1000.0) / 500.0) * 500)
    n_tanks_5k = max(1, math.ceil(rec_tank_L / 5000))
    n_tanks_2k = max(1, math.ceil(rec_tank_L / 2000))
    rwh_status = "Primary Match" if rwh_primary else "Conditional"
    rwh_cautions = []
    if limited_tank_space:
        rwh_cautions.append("Space constrained: pair compact cistern with overflow recharge pit/trench.")
    if roof_a < 30:
        rwh_cautions.append("Small roof (<30 m²): direct barrel collection may be more economical.")
    items.append({
        "solution_id": "rwh_system",
        "name": "Rooftop Rainwater Harvesting (RWH) System",
        "short_name": "RWH System",
        "fit_score": rwh_score,
        "sub_scores": rwh_sub,
        "weighted_points": rwh_pts,
        "status": rwh_status,
        "best_trigger": "Roof >= 30 m² with active non-potable water demand or high water bills",
        "reason": (
            f"Clean {roof_a:,.0f} m² roof captures ~{ann_L / 1000:,.1f} kL/yr "
            f"({'active demand verified' if has_active_water_demand else 'limited demand noted'})."
        ),
        "suggested_spec": (
            f"Minimum {rec_tank_L:,.0f} L storage (≥1 heavy storm day"
            + (f", aligned with Step 5 shortfall {step5_shortfall_L:,.0f} L" if step5_shortfall_L > 0 else "")
            + f" — e.g. {n_tanks_5k}×5,000 L or {n_tanks_2k}×2,000 L tank) + gutter leaf screen + "
            "first-flush diverter + inline sand/carbon filter + overflow pipe to recharge pit."
        ),
        "capex_tier": "Low–Medium" if rec_tank_L <= 10000 else "Medium",
        "runoff_reduction_est": "35%–60% of clean roof storm volume" if not limited_tank_space else "15%–30% (limited tank)",
        "primary_benefit": "Direct potable/non-potable substitution, highest financial ROI",
        "key_risk": "Debris clogging, vector breeding in open vents",
        "maintenance_cadence": "Pre-monsoon gutter & first-flush cleaning; quarterly filter rinse; mosquito mesh check",
        "companion_solution": "Overflow to Recharge Pit / Trench",
        "cautions": rwh_cautions,
        "sizing_details": {"recommended_tank_L": rec_tank_L, "tanks_5kL": n_tanks_5k, "tanks_2kL": n_tanks_2k},
    })

    # ---- 2. Recharge Pits / Trenches / Wells ----
    shallow_wt_block = wt < 2.0
    contam_block = contam == "High"
    use_well = (soil_type in ("impervious_clay", "rocky_low_perm")) and (wt >= 25.0)
    use_trench = (not use_well) and (roof_a >= 200.0 or ann_L >= 150000.0)
    rp_trigger = (ann_L > 50000.0) or (roof_a >= 200.0) or limited_tank_space

    if use_well:
        rp_subtype = "Recharge Well (Deep Aquifer)"
        rp_spec = (
            "Top clay is impervious with deep aquifer (≥25 m): construct bored Recharge Well with "
            "silt-trapping filter chamber (bottom-to-top: boulders 5–20 cm, gravel 5–10 mm, coarse sand/morang 1.5–2 mm), "
            "casing pipe, and overflow bypass. Obtain CGWB/local groundwater approval."
        )
        trench_len_m = 0.0
    elif use_trench:
        rp_subtype = "Recharge Trench"
        trench_len_m = round(min(20.0, max(8.0, roof_a / 30.0)), 1)
        rp_spec = (
            f"Sized for large roof ({roof_a:,.0f} m²): Trench 0.5–1.0 m wide × 1.0–1.5 m deep × ~{trench_len_m:.1f} m long "
            "(UP GWD benchmark: 8–10 m for 200–300 m² roofs). Layered bottom-to-top: boulders (5–20 cm), "
            "gravel (5–10 mm), thick coarse sand/morang (1.5–2 mm) + overflow bypass."
        )
    else:
        rp_subtype = "Recharge Pit"
        trench_len_m = 0.0
        rp_spec = (
            "Permeable shallow strata (≤2–2.5 m): Circular or square Recharge Pit (1.5–2.0 m wide × 2.0–2.5 m deep). "
            "Layered bottom-to-top: boulders (5–20 cm), gravel (5–10 mm), coarse sand/morang (1.5–2 mm), "
            "with upstream silt chamber and overflow pipe."
        )

    rp_h = 92.0 if rp_trigger else 62.0
    rp_s = 15.0 if (shallow_wt_block or contam_block) else (
        85.0 if use_well else (soil["perm_score"] * (0.95 if wt >= 3.0 else 0.75))
    )
    rp_c = 86.0 if not use_well else 62.0
    rp_f = 88.0 if (rp_trigger and not shallow_wt_block) else 55.0
    rp_score, rp_sub, rp_pts = _fit(rp_h, rp_s, rp_c, rp_f)
    rp_cautions = []
    if shallow_wt_block:
        rp_cautions.append(f"SAFETY GATE: Water table ({wt:.1f} m) is < 2.0 m — avoid direct raw groundwater recharge.")
    if contam_block:
        rp_cautions.append("SAFETY GATE: High contamination risk — direct aquifer recharge prohibited without advanced treatment.")
    if not soil["drain_good"] and not use_well:
        rp_cautions.append("Low-permeability soil without deep aquifer (>=25 m): verify percolation test before excavation.")
    rp_cautions.append("Keep clear of septic tanks/sewage lines and clean top sand layer pre-monsoon.")
    rp_status = "Safety Caution" if (shallow_wt_block or contam_block) else ("Primary Match" if rp_trigger else "Companion")
    items.append({
        "solution_id": "recharge_pit",
        "name": f"Filter Chamber & {rp_subtype}",
        "short_name": rp_subtype,
        "fit_score": rp_score,
        "sub_scores": rp_sub,
        "weighted_points": rp_pts,
        "status": rp_status,
        "best_trigger": "Annual harvest > 50,000 L, roof >= 200 m², or limited tank space",
        "reason": (
            f"High monsoon surplus ({ann_L / 1000:,.1f} kL/yr) "
            + ("exceeds safe storage; deep clay + aquifer >=25 m favors a recharge well." if use_well else
               "benefits from shallow permeable strata recharge." if (soil["drain_good"] and not shallow_wt_block) else
               "flagged for site/safety constraints — verify bore log & water quality.")
        ),
        "suggested_spec": rp_spec,
        "capex_tier": "Medium–High" if use_well else "Low–Medium",
        "runoff_reduction_est": "40%–70% of monsoon overflow" if not (shallow_wt_block or contam_block) else "0% (restricted until mitigated)",
        "primary_benefit": "Replenishes aquifers, handles high monsoon surplus, compact footprint",
        "key_risk": "Sand layer clogging, contamination if industrial/sewage runoff enters",
        "maintenance_cadence": "Scrape & replace top sand layer before every monsoon; inspect silt trap twice yearly",
        "companion_solution": "Improved Drainage Overflow",
        "cautions": rp_cautions,
        "sizing_details": {"subtype": rp_subtype, "trench_length_m": trench_len_m, "wt_depth_m": wt},
    })

    # ---- 3. Permeable Pavements ----
    pp_trigger = imp_ratio >= 0.40 or imp_area >= 40.0
    # Stone reservoir depth sized for 1 storm over paved area at 40% void ratio (min 225 mm = 9 in)
    storm_m = max(0.05, (storm_L / max(1.0, (roof_a * 0.85 + imp_area * 0.70 + open_a * 0.15) * 0.80)) / 1000.0)
    res_depth_mm = int(max(225, math.ceil((storm_m * 0.70 / 0.40) * 1000.0 / 25.0) * 25))
    pp_h = 88.0 if imp_ratio >= 0.40 else (68.0 if imp_area >= 25.0 else 32.0)
    pp_s = 25.0 if contam_block else (soil["perm_score"] * (0.90 if wt >= 2.0 else 0.55))
    pp_c = 58.0 if imp_area >= 50.0 else 45.0
    pp_f = 86.0 if (has_waterlogging_history or imp_ratio >= 0.40) else 58.0
    pp_score, pp_sub, pp_pts = _fit(pp_h, pp_s, pp_c, pp_f)
    pp_cautions = [
        "Setbacks (per Minnesota Stormwater Manual / ACES): 3 ft vertical to bedrock/saturated soil, "
        "10 ft from building foundations, 35 ft from septic systems."
    ]
    if contam_block:
        pp_cautions.append("Avoid unlined infiltration on contaminated / fuel-spill surfaces.")
    pp_status = "Safety Caution" if contam_block else ("Primary Match" if pp_trigger else "Conditional")
    retrofit_m2 = round(max(imp_area, 0.0), 1)
    items.append({
        "solution_id": "permeable_pavement",
        "name": "Permeable Pavements (Interlocking / Pervious Concrete)",
        "short_name": "Permeable Pavement",
        "fit_score": pp_score,
        "sub_scores": pp_sub,
        "weighted_points": pp_pts,
        "status": pp_status,
        "best_trigger": "Impervious paved/parking ground ratio >= 40% (C >= 0.70)",
        "reason": (
            f"Site impervious ground share is {imp_ratio * 100:.0f}% (~{retrofit_m2:,.0f} m² paved). "
            "Replaces high-runoff concrete with an infiltrating stone sub-base reservoir."
        ),
        "suggested_spec": (
            f"Interlocking concrete pavers (min 3 in / 75 mm thick for vehicles, 8,000 psi, 5%–15% open area) "
            f"or pervious concrete (15%–35% void). Washed open-graded stone reservoir (~40% void ratio, "
            f"recommended depth ≥{res_depth_mm} mm / {res_depth_mm / 25.4:.1f} in) + non-woven geotextile liner "
            "+ optional 4–6 in perforated PVC underdrain."
        ),
        "capex_tier": "Medium–High",
        "runoff_reduction_est": "50%–80% reduction in driveway/courtyard peak runoff",
        "primary_benefit": "Turns hard concrete into infiltration storage, mitigates urban heat island",
        "key_risk": "Pore clogging by fine silt; unsuitable for steep slopes or contaminated soils",
        "maintenance_cadence": "Vacuum sweep surface 2–4×/year; replenish joint gravel as needed",
        "companion_solution": "Rain Garden at runoff edge",
        "cautions": pp_cautions,
        "sizing_details": {"retrofit_area_sqm": retrofit_m2, "reservoir_depth_mm": res_depth_mm},
    })

    # ---- 4. Rain Gardens (Bioretention) ----
    rg_trigger = (open_a >= 10.0) and soil["drain_good"]
    draining_imp = max(25.0, roof_a * 0.4 + imp_area)
    rg_area_m2 = round(min(max(open_a, 10.0), max(10.0, draining_imp * 0.15)), 1) if open_a >= 10.0 else round(max(10.0, draining_imp * 0.15), 1)
    rg_h = 84.0 if (ann_mm >= 600 and draining_imp >= 40) else 58.0
    rg_s = (92.0 if open_a >= 15.0 else 72.0) if (open_a >= 10.0 and soil["drain_good"]) else (35.0 if open_a < 10.0 else 50.0)
    rg_c = 82.0 if open_a >= 10.0 else 45.0
    rg_f = 64.0 if open_a >= 15.0 else 48.0
    rg_score, rg_sub, rg_pts = _fit(rg_h, rg_s, rg_c, rg_f)
    rg_cautions = []
    if open_a < 10.0:
        rg_cautions.append(f"Open yard ({open_a:.0f} m²) is below 10–15 m² typical minimum; consider planter boxes.")
    if not soil["drain_good"]:
        rg_cautions.append("Low-permeability soil: add engineered sandy-loam media + perforated underdrain to prevent standing water.")
    rg_status = "Primary Match" if rg_trigger else ("Companion" if open_a >= 10.0 else "Conditional")
    items.append({
        "solution_id": "rain_garden",
        "name": "Rain Garden (Bioretention Cell)",
        "short_name": "Rain Garden",
        "fit_score": rg_score,
        "sub_scores": rg_sub,
        "weighted_points": rg_pts,
        "status": rg_status,
        "best_trigger": "Open lawn/setback >= 10–15 m² with moderate-to-good soil drainage",
        "reason": (
            f"Available open yard ({open_a:,.0f} m²) "
            + (f"supports a ~{rg_area_m2:.0f} m² bioretention depression downslope of roof/parking runoff." if open_a >= 10 else
               "is compact; evaluate modular planter-box bioretention instead.")
        ),
        "suggested_spec": (
            f"Approx. {rg_area_m2:.0f} m² shallow landscaped depression (~15% of draining impervious area): "
            "curb/surface inlet, 150–300 mm ponding zone, native water-tolerant plants, organic mulch layer, "
            "450–600 mm engineered sandy-loam filter media, aggregate base reservoir, and optional underdrain."
        ),
        "capex_tier": "Low",
        "runoff_reduction_est": "30%–50% of small-to-medium storm runoff + pollutant capture",
        "primary_benefit": "Filters silt & urban pollutants biologically, boosts biodiversity & curb appeal",
        "key_risk": "Inlet trash blockage; prolonged ponding can breed mosquitoes if drainage fails",
        "maintenance_cadence": "Monthly weeding & inlet clearing during monsoon; annual mulch top-up",
        "companion_solution": "Bioswale inlet channel",
        "cautions": rg_cautions,
        "sizing_details": {"footprint_sqm": rg_area_m2},
    })

    # ---- 5. Improved Drainage Systems ----
    heavy_zone = ann_mm > 2000.0
    id_trigger = drain_overloaded or has_waterlogging_history or heavy_zone
    id_h = 94.0 if (drain_overloaded or has_waterlogging_history) else (78.0 if heavy_zone else 46.0)
    id_s = 82.0 if id_trigger else 68.0
    id_c = 60.0 if id_trigger else 45.0
    id_f = 98.0 if (drain_overloaded or has_waterlogging_history) else (80.0 if heavy_zone else 55.0)
    id_score, id_sub, id_pts = _fit(id_h, id_s, id_c, id_f)
    vel_note = (
        f"Velocity {manning_v:.2f} m/s is within 0.6–3.0 m/s self-cleansing target."
        if vel_ok else (
            f"Velocity {manning_v:.2f} m/s < 0.6 m/s (silting risk — steepen slope or add silt traps)."
            if manning_v < 0.6 else
            f"Velocity {manning_v:.2f} m/s > 3.0 m/s (erosion/scour risk — add drop structures/energy dissipators)."
        )
    )
    if upgraded_ch:
        ch_spec = (
            f"Manning's check (concrete n={drain_n:.3f}): existing {drain_b_m:.2f}×{drain_h_m:.2f} m @ S={drain_slope:.4f} "
            f"gives Q={existing_cap['Q']:.3f} m³/s (DR={manning_dr:.2f}, V={manning_v:.2f} m/s). "
            f"Recommended minimum section: {upgraded_ch['width_m']:.2f} m W × {upgraded_ch['depth_m']:.2f} m D "
            f"(Q={upgraded_ch['Q']:.3f} m³/s, V={upgraded_ch['V']:.2f} m/s) + silt traps, grates & bioswale overflow."
        )
    else:
        ch_spec = (
            f"Peak flow {q_m3_hr:.2f} m³/hr ({q_m3_s:.3f} m³/s) exceeds standard single 3.0 m box drain at "
            f"H={drain_h_m:.2f} m, S={drain_slope:.4f}. Consider twin box culverts, upstream detention, "
            "or RWH peak shaving + silt traps & grates."
        )
    id_cautions = [vel_note]
    if step4_worst_dr is not None and step4_worst_dr > 1.0:
        id_cautions.append(f"Step 4 Drainage Analysis flagged overload (worst DR = {step4_worst_dr:.2f} > 1.00).")
    id_status = "Primary Match" if id_trigger else "Companion"
    items.append({
        "solution_id": "improved_drainage",
        "name": "Improved Drainage Systems (Upgraded Channels & Silt Traps)",
        "short_name": "Improved Drainage",
        "fit_score": id_score,
        "sub_scores": id_sub,
        "weighted_points": id_pts,
        "status": id_status,
        "best_trigger": "Peak runoff > drain capacity (DR > 1), waterlogging history, or >2,000 mm/yr zone",
        "reason": (
            f"Peak design runoff is {q_m3_hr:.2f} m³/hr ({q_m3_s:.4f} m³/s)"
            + ("; waterlogging/overload risk flagged." if (drain_overloaded or has_waterlogging_history) else
               "; heavy monsoon zone (>2,000 mm/yr) warrants cloudburst overflow resilience." if heavy_zone else
               "; routine conveyance and silt-trap protection recommended.")
        ),
        "suggested_spec": ch_spec,
        "capex_tier": "Medium" if not drain_overloaded else "Medium–High",
        "runoff_reduction_est": "Conveys 100% of extreme cloudburst overflow (cuts ponding time)",
        "primary_benefit": "Prevents flash waterlogging when storage & recharge saturate",
        "key_risk": "Silting and plastic waste clogging grates during peak monsoon",
        "maintenance_cadence": "Pre-monsoon desilting; weekly grate clearance during heavy rain; annual slope check",
        "companion_solution": "Permeable Pavements + Recharge Overflow",
        "cautions": id_cautions,
        "sizing_details": {
            "existing_Q_m3_s": round(existing_cap["Q"], 4) if existing_cap else 0.0,
            "peak_Q_m3_s": round(q_m3_s, 4),
            "manning_dr": round(manning_dr, 2),
            "manning_v_m_s": round(manning_v, 2),
            "velocity_ok": vel_ok,
            "upgraded_width_m": upgraded_ch["width_m"] if upgraded_ch else None,
        },
    })

    # Rank strictly by Fit Score descending
    items.sort(key=lambda x: x["fit_score"], reverse=True)
    for idx, it in enumerate(items, start=1):
        it["rank"] = idx

    return {
        "recommended_solutions": items,
        "weights": w,
        "manning_check": {
            "existing_Q_m3_s": round(existing_cap["Q"], 4) if existing_cap else 0.0,
            "peak_Q_m3_s": round(q_m3_s, 4),
            "dr": round(manning_dr, 2),
            "velocity_m_s": round(manning_v, 2),
            "velocity_ok": vel_ok,
            "overloaded": drain_overloaded,
            "upgraded_channel": upgraded_ch,
        },
    }


def build_pipeline_html_report(place: str, snap: dict, f7: dict | None, f8: dict | None) -> str:
    """Build a clean, standalone printable HTML site assessment report covering F1–F8."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    f7_block = ""
    if f7:
        f7_block = f"""
        <h2>Feature 7: Potential Water Collection Estimation</h2>
        <div class="grid">
          <div class="card"><div class="k">Annual Harvest</div><div class="v">{f7['annual_harvest_L']:,.0f} L</div></div>
          <div class="card"><div class="k">Single {f7['storm_depth_mm']:g} mm Storm</div><div class="v">{f7['single_storm_L']:,.0f} L</div></div>
          <div class="card"><div class="k">Collection Efficiency</div><div class="v">{f7['collection_efficiency_pct']:.1f}%</div></div>
          <div class="card"><div class="k">Tankers Avoided (10 kL)</div><div class="v">{f7['tanker_10kl_equiv']:.1f}/yr</div></div>
          <div class="card"><div class="k">Est. Tanker Savings</div><div class="v">INR {f7['tanker_savings_inr']:,.0f}/yr</div></div>
          <div class="card"><div class="k">Peak Runoff Q</div><div class="v">{f7['peak_runoff_m3_hr']:.2f} m³/hr</div></div>
        </div>
        <p><strong>Rainfall Source:</strong> {f7['rainfall_source']} ({f7['annual_rainfall_mm']:,.0f} mm/yr) &nbsp;|&nbsp;
        <strong>Effective Area:</strong> {f7['effective_area_sqm']:.1f} m² &nbsp;|&nbsp;
        <strong>Monsoon Share (Jun–Sep):</strong> {f7['monsoon_share_pct']:.0f}%</p>
        <p><em>Caveat: Volumetric days covered ({f7['days_covered']:.0f} days) does not guarantee year-round uninterrupted supply without dry-season storage.</em></p>
        """
    f8_rows = ""
    if f8:
        for sol in f8["recommended_solutions"]:
            caut = ("<br><strong>Notes:</strong> " + " | ".join(sol["cautions"])) if sol["cautions"] else ""
            f8_rows += f"""
            <tr>
              <td>#{sol['rank']}</td>
              <td><strong>{sol['name']}</strong><br><span class="badge">{sol['status']}</span></td>
              <td><strong>{sol['fit_score']:.1f}/100</strong></td>
              <td>{sol['suggested_spec']}{caut}</td>
              <td>{sol['capex_tier']}</td>
              <td>{sol['maintenance_cadence']}</td>
            </tr>
            """
    f8_block = f"""
    <h2>Feature 8: Sustainable Stormwater Management Recommendations</h2>
    <table>
      <thead><tr><th>Rank</th><th>Solution</th><th>Fit Score</th><th>Engineering Sizing & Spec</th><th>CapEx</th><th>Maintenance</th></tr></thead>
      <tbody>{f8_rows}</tbody>
    </table>
    """ if f8 else ""

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Stormwater Assessment — {place}</title>
<style>
  body {{ font-family: Arial, sans-serif; color: #0f172a; margin: 32px; line-height: 1.45; }}
  h1 {{ color: #0369a1; margin-bottom: 4px; }}
  h2 {{ color: #0f172a; border-bottom: 2px solid #0284c7; padding-bottom: 4px; margin-top: 26px; }}
  .meta {{ color: #475569; font-size: 13px; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 14px 0; }}
  .card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; background: #f8fafc; }}
  .k {{ font-size: 11px; color: #475569; text-transform: uppercase; }}
  .v {{ font-size: 20px; font-weight: bold; color: #0369a1; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 12px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px; text-align: left; vertical-align: top; }}
  th {{ background: #0f172a; color: #ffffff; }}
  .badge {{ display: inline-block; background: #e0f2fe; color: #0369a1; padding: 2px 6px; border-radius: 4px; font-size: 11px; margin-top: 4px; }}
  .footer {{ margin-top: 32px; font-size: 11px; color: #64748b; border-top: 1px solid #cbd5e1; padding-top: 8px; }}
</style></head><body>
<h1>Urban Water Resilience & Stormwater Action Plan</h1>
<div class="meta">Site: <strong>{place}</strong> &nbsp;|&nbsp; Pipeline Readiness: <strong>{snap['done']}/8 modules</strong> &nbsp;|&nbsp; Generated: {ts}</div>
{f7_block}
{f8_block}
<h2>Seasonal Maintenance Calendar</h2>
<table>
  <thead><tr><th>Season</th><th>Checklist Actions</th></tr></thead>
  <tbody>
    <tr><td><strong>Pre-Monsoon (May)</strong></td><td>Clean roof gutters &amp; first-flush diverters; scrape &amp; replace top coarse sand layer in recharge pits; desilt storm drains and clear plastic waste grates; vacuum-sweep permeable pavers.</td></tr>
    <tr><td><strong>Monsoon (Jun–Sep)</strong></td><td>Inspect tank overflow bypass routes after heavy storms; check rain garden inlets for blockage &amp; ponding duration (&lt;48 hrs); verify mosquito mesh on tank vents; keep road grates clear weekly.</td></tr>
    <tr><td><strong>Post-Monsoon (Oct–Nov)</strong></td><td>Flush sediment traps &amp; inline filters; inspect drain channel slopes and plaster cracks; top up organic mulch in rain gardens; log annual tanker/bill savings vs baseline.</td></tr>
  </tbody>
</table>
<div class="footer">Screening-level engineering estimate generated from Rainfall &amp; Terrain Analysis Pipeline (Features 1–8). Reference basis: CGWB 2007, CPWD 2002, UP GWD, Indian Storm Water Drainage Manual, Minnesota Stormwater Manual &amp; ACES. Verify geotechnical soil strata, aquifer depth, contamination risk, and municipal permits prior to construction.</div>
</body></html>"""


def render_stormwater(selected: dict, demo: bool) -> None:
    sb = st.sidebar
    sb.subheader(":material/eco: Stormwater Settings")
    place = label(selected)

    f7 = _stored("collection", place)
    terrain = _stored("terrain", place)
    drainage = _stored("drainage", place)
    storage = _stored("storage", place)
    rwh = _stored("rwh_locations", place)

    # Smart defaults from upstream pipeline stages F2–F7
    def_ann_harvest = float(f7["annual_harvest_L"]) if f7 else 224400.0
    def_storm_L = float(f7["single_storm_L"]) if f7 else 5100.0
    def_ann_mm = float(f7["annual_rainfall_mm"]) if f7 else 2200.0
    def_roof_a = float(f7["clean_roof_area_sqm"]) if f7 else 100.0
    def_imp_ratio_pct = int(round(float(f7["impervious_ground_ratio"]) * 100)) if f7 else 45
    def_imp_area = float(f7["impervious_ground_area_sqm"]) if f7 else 50.0
    def_open_yard = float(f7["open_yard_area_sqm"]) if f7 else 40.0
    def_peak_q = float(f7["peak_runoff_m3_hr"]) if f7 else 12.0
    def_wl_hist = bool(
        (drainage and (drainage.get("worst_dr", 0) > 1.0 or drainage.get("zone_gap")))
        or (terrain and terrain.get("sink_count", 0) > 0)
    )
    def_step4_dr = float(drainage["worst_dr"]) if drainage else None
    def_step5_short = float(storage["A"]) if storage else 0.0

    # Safety contamination/shallow-WT hint from Feature 6 if present
    f6_contam_hint = False
    if rwh and rwh.get("df") is not None and not rwh["df"].empty:
        f6_contam_hint = bool((rwh["df"]["quality_risk"] == "High").any())

    with sb.expander("Site geotechnical & demand inputs", expanded=True):
        soil_key = st.selectbox(
            "Soil strata",
            list(SW_SOIL_TYPES.keys()),
            format_func=lambda k: SW_SOIL_TYPES[k]["label"],
            key="f8_soil",
        )
        wt_depth = st.number_input("Groundwater table depth (m)", 0.2, 80.0, 4.0, 0.5, key="f8_wt")
        open_yard = st.number_input("Available open yard / setback (m²)", 0.0, 50000.0, def_open_yard, 5.0, key="f8_open")
        contam_risk = st.selectbox("Surface runoff contamination risk", ["Low", "Moderate", "High"], index=0, key="f8_contam")
        has_demand = st.checkbox("Active non-potable water demand", value=True, key="f8_demand")
        has_wl = st.checkbox("Waterlogging / flood history", value=def_wl_hist, key="f8_wl")
        lim_tank = st.checkbox("Limited space for storage tanks", value=False, key="f8_lim_tank")

    with sb.expander("Fit-score weights (0–100)", expanded=False):
        raw_w = {}
        for k, dv in SW_DEFAULT_WEIGHTS.items():
            raw_w[k] = st.slider(k, 0.0, 0.60, float(dv), 0.05, key=f"f8_w_{k}")
        norm_w = _normalize_sw_weights(raw_w)
        st.caption(f"Normalized sum = 1.00 (raw: {sum(raw_w.values()):.2f})")

    _render_module_header(
        "Sustainable Stormwater Management (Feature 8)",
        "Deterministic Fit-Score engine ranking and sizing all 5 stormwater interventions using pipeline outputs.",
        demo,
    )

    if f7:
        st.success(
            f"Linked to Feature 7 (**{f7['annual_harvest_L']:,.0f} L/yr**, **{f7['single_storm_L']:,.0f} L** storm, "
            f"roof **{f7['clean_roof_area_sqm']:,.0f} m²**, peak Q **{f7['peak_runoff_m3_hr']:.2f} m³/hr**)."
            + (f" Step 4 worst DR = **{def_step4_dr:.2f}**." if def_step4_dr is not None else "")
            + (f" Step 5 shortfall = **{def_step5_short:,.0f} L**." if def_step5_short > 0 else ""),
            icon=":material/link:",
        )
    else:
        st.info(
            "Feature 7 has not been run yet for this site. Default illustrative site inputs are shown below — "
            "run **Water Collection Estimation** to auto-populate, or edit the fields directly.",
            icon=":material/edit:",
        )

    if f6_contam_hint and contam_risk != "High":
        st.warning(
            "Feature 6 flagged one or more high-contamination candidate site(s) in this area. "
            "Verify runoff quality before selecting direct groundwater recharge.",
            icon=":material/warning:",
        )

    with st.expander("Hydrology inputs from Feature 7 (editable overrides)", expanded=f7 is None):
        c1, c2, c3, c4 = st.columns(4)
        ann_harvest = c1.number_input("Annual harvest (L/yr)", 0.0, 1e9, def_ann_harvest, 5000.0, key="f8_ann_l")
        storm_l = c2.number_input("Single heavy storm yield (L)", 0.0, 1e8, def_storm_L, 500.0, key="f8_stm_l")
        roof_a = c3.number_input("Clean roof area (m²)", 0.0, 1e6, def_roof_a, 10.0, key="f8_roof_a")
        peak_q = c4.number_input("Peak runoff Q (m³/hr)", 0.0, 1e5, def_peak_q, 1.0, key="f8_peak_q")
        c5, c6, c7 = st.columns(3)
        ann_mm = c5.number_input("Annual rainfall (mm/yr)", 0.0, 10000.0, def_ann_mm, 50.0, key="f8_ann_mm")
        imp_pct = c6.slider("Impervious ground ratio (%)", 0, 100, def_imp_ratio_pct, 5, key="f8_imp_pct")
        imp_area = c7.number_input("Paved ground area (m²)", 0.0, 1e6, def_imp_area, 10.0, key="f8_imp_a")

    with st.expander("Existing drain geometry for Manning's velocity check (concrete n = 0.011)", expanded=False):
        dc1, dc2, dc3, dc4 = st.columns(4)
        drain_b = dc1.number_input("Drain width b (m)", 0.15, 5.0, 0.45, 0.05, key="f8_db")
        drain_h = dc2.number_input("Drain depth H (m)", 0.20, 4.0, 0.60, 0.05, key="f8_dh")
        drain_s = dc3.number_input("Bed slope S (m/m)", 0.0005, 0.10, 0.005, 0.001, format="%.4f", key="f8_ds")
        drain_n = dc4.number_input("Manning's n (concrete 0.011)", 0.009, 0.04, 0.011, 0.001, format="%.3f", key="f8_dn")

    f8_res = recommend_stormwater_solutions(
        annual_harvest_L=ann_harvest,
        single_storm_L=storm_l,
        annual_rainfall_mm=ann_mm,
        roof_area_sqm=roof_a,
        impervious_ground_ratio=imp_pct / 100.0,
        impervious_ground_area_sqm=imp_area,
        peak_runoff_m3_hr=peak_q,
        soil_type=soil_key,
        water_table_depth_m=wt_depth,
        open_yard_area_sqm=open_yard,
        has_waterlogging_history=has_wl,
        has_active_water_demand=has_demand,
        limited_tank_space=lim_tank,
        contamination_risk=contam_risk,
        step4_worst_dr=def_step4_dr,
        step5_shortfall_L=def_step5_short,
        drain_b_m=drain_b,
        drain_h_m=drain_h,
        drain_slope=drain_s,
        drain_n=drain_n,
        weights=norm_w,
    )
    sols = f8_res["recommended_solutions"]
    mc = f8_res["manning_check"]

    api_f8_req = {
        "estimation_summary": {
            "annual_harvest_litres": round(ann_harvest, 0),
            "single_50mm_storm_litres": round(storm_l, 0),
            "roof_area_sqm": round(roof_a, 1),
            "impervious_ground_ratio": round(imp_pct / 100.0, 2),
            "peak_runoff_m3_per_hr": round(peak_q, 2),
        },
        "site_conditions": {
            "soil_type": soil_key,
            "water_table_depth_m": round(wt_depth, 1),
            "open_yard_area_sqm": round(open_yard, 1),
            "has_waterlogging_history": bool(has_wl),
            "has_active_water_demand": bool(has_demand),
        },
    }
    api_f8_res = {
        "recommended_solutions": [
            {
                "rank": s["rank"],
                "solution_id": s["solution_id"],
                "name": s["name"],
                "fit_score": s["fit_score"],
                "status": s["status"],
                "reason": s["reason"],
                "suggested_spec": s["suggested_spec"],
            }
            for s in sols
        ]
    }

    st.session_state["stormwater"] = {
        "place": place,
        "recommended_solutions": sols,
        "top_solution": sols[0]["name"] if sols else "",
        "top_score": sols[0]["fit_score"] if sols else 0.0,
        "manning_check": mc,
        "api_request": api_f8_req,
        "api_response": api_f8_res,
    }

    # KPI Row
    m = st.columns(5)
    _metric_card(m[0], "Top Recommendation", sols[0]["short_name"], delta=f"Fit Score {sols[0]['fit_score']:.1f}/100", delta_color="off")
    _metric_card(m[1], "#2 Companion", sols[1]["short_name"], delta=f"Fit Score {sols[1]['fit_score']:.1f}/100", delta_color="off")
    _metric_card(m[2], "#3 Priority", sols[2]["short_name"], delta=f"Fit Score {sols[2]['fit_score']:.1f}/100", delta_color="off")
    n_caution = sum(1 for s in sols if s["status"] == "Safety Caution")
    _metric_card(m[3], "Safety Cautions", str(n_caution), delta="Check setbacks/WT" if n_caution else "All clear", delta_color="off")
    _metric_card(
        m[4], "Manning's Velocity", f"{mc['velocity_m_s']:.2f} m/s",
        delta="In 0.6–3.0 m/s range" if mc["velocity_ok"] else "Out of range",
        delta_color="off",
    )

    tabs = st.tabs([
        ":material/recommend: Top Ranked Solutions",
        ":material/grid_view: Fit-Score Matrix & Comparison",
        ":material/engineering: Sizing & Manning's Check",
        ":material/description: Action Plan & Report Export",
    ])

    with tabs[0]:
        st.markdown("**Top 3 Recommended Stormwater Interventions**")
        for s in sols[:3]:
            b_color = {"Primary Match": "green", "Companion": "blue", "Conditional": "orange", "Safety Caution": "red"}.get(s["status"], "blue")
            with st.container(border=True):
                c_hdr, c_sc = st.columns([4.5, 1.5], vertical_alignment="center")
                with c_hdr:
                    st.markdown(f"### #{s['rank']} — {s['name']}")
                    _badge(s["status"], color=b_color)
                with c_sc:
                    st.metric("Fit Score", f"{s['fit_score']:.1f} / 100", delta=f"CapEx: {s['capex_tier']}", delta_color="off")
                st.write(f"**Why recommended:** {s['reason']}")
                st.write(f"**Engineering spec & sizing:** {s['suggested_spec']}")
                cc1, cc2, cc3 = st.columns(3)
                cc1.caption(f"**Runoff reduction:** {s['runoff_reduction_est']}")
                cc2.caption(f"**Companion:** {s['companion_solution']}")
                cc3.caption(f"**Maintenance:** {s['maintenance_cadence']}")
                for cau in s["cautions"]:
                    st.caption(f"⚠ {cau}")

        with st.expander("View remaining 2 evaluated solutions (#4 & #5)", expanded=False):
            for s in sols[3:]:
                with st.container(border=True):
                    st.markdown(f"**#{s['rank']} — {s['name']}** (`{s['status']}`, Fit Score: **{s['fit_score']:.1f}/100**, CapEx: {s['capex_tier']})")
                    st.caption(f"Why: {s['reason']}")
                    st.caption(f"Spec: {s['suggested_spec']}")
                    st.caption(f"Maintenance: {s['maintenance_cadence']}")
                    for cau in s["cautions"]:
                        st.caption(f"⚠ {cau}")

    with tabs[1]:
        c1, c2 = st.columns([3, 2])
        with c1:
            fig_stk = go.Figure()
            dim_colors = {"Hydrology Match": "#38bdf8", "Site Feasibility": "#22c55e", "Cost / ROI": "#f59e0b", "Flood Mitigation Impact": "#a78bfa"}
            y_names = [f"#{s['rank']} {s['short_name']}" for s in sols]
            for dim, col_hex in dim_colors.items():
                fig_stk.add_bar(
                    name=dim, y=y_names, x=[s["weighted_points"][dim] for s in sols],
                    orientation="h", marker_color=col_hex,
                )
            _style_fig(
                fig_stk, title="Weighted Fit-Score Breakdown (0–100)",
                xaxis_title="Weighted Points", height=360, barmode="stack",
                yaxis=dict(autorange="reversed", gridcolor=_GRID_COLOR),
                xaxis=dict(range=[0, 105], gridcolor=_GRID_COLOR),
            )
            st.plotly_chart(fig_stk, width="stretch")

        with c2:
            dims = list(SW_DEFAULT_WEIGHTS.keys())
            fig_rad = go.Figure()
            rad_cols = ["#22c55e", "#38bdf8", "#f59e0b"]
            for idx, s in enumerate(sols[:3]):
                vals = [s["sub_scores"][d] for d in dims]
                fig_rad.add_trace(go.Scatterpolar(
                    r=vals + [vals[0]], theta=dims + [dims[0]],
                    fill="toself", name=s["short_name"], line=dict(color=rad_cols[idx]),
                ))
            fig_rad.update_layout(
                template="plotly_dark",
                title=dict(text="Top 3 Profile Comparison", font=dict(size=14, color="#f1f5f9")),
                polar=dict(radialaxis=dict(visible=True, range=[0, 100], gridcolor=_GRID_COLOR), bgcolor=_PLOT_BG),
                paper_bgcolor="rgba(0,0,0,0)",
                height=360,
                legend=dict(orientation="h", yanchor="bottom", y=-0.2, x=0.0),
                margin=dict(l=35, r=35, t=44, b=45),
            )
            st.plotly_chart(fig_rad, width="stretch")

        st.markdown("**Complete 5-Solution Engineering Comparison Matrix**")
        comp_df = pd.DataFrame([
            {
                "Rank": s["rank"], "Solution": s["short_name"], "Fit Score": s["fit_score"],
                "Status": s["status"], "CapEx": s["capex_tier"], "Best Trigger": s["best_trigger"],
                "Runoff Reduction": s["runoff_reduction_est"], "Primary Benefit": s["primary_benefit"],
                "Key Risk": s["key_risk"], "Maintenance": s["maintenance_cadence"],
            }
            for s in sols
        ])
        st.dataframe(comp_df, hide_index=True, width="stretch")

    with tabs[2]:
        sc1, sc2 = st.columns(2)
        with sc1.container(border=True):
            st.markdown("**Drainage Channel — Manning's Velocity & Capacity Check**")
            st.caption(f"V = (1/n) × R^(2/3) × S^(1/2)  |  Concrete n = {drain_n:.3f}")
            m_sub = st.columns(3)
            _metric_card(m_sub[0], "Peak Flow Q", f"{mc['peak_Q_m3_s']:.3f} m³/s")
            _metric_card(m_sub[1], "Channel Cap Q", f"{mc['existing_Q_m3_s']:.3f} m³/s", delta=f"DR = {mc['dr']:.2f}", delta_color="off")
            _metric_card(m_sub[2], "Flow Velocity V", f"{mc['velocity_m_s']:.2f} m/s")

            fig_v = go.Figure(go.Indicator(
                mode="gauge+number",
                value=min(4.0, mc["velocity_m_s"]),
                title={"text": "Self-Cleansing Velocity (m/s)"},
                gauge={
                    "axis": {"range": [0, 4.0]},
                    "bar": {"color": "#38bdf8"},
                    "steps": [
                        {"range": [0, 0.6], "color": "rgba(239,68,68,0.35)"},
                        {"range": [0.6, 0.8], "color": "rgba(245,158,11,0.35)"},
                        {"range": [0.8, 3.0], "color": "rgba(34,197,94,0.35)"},
                        {"range": [3.0, 4.0], "color": "rgba(239,68,68,0.35)"},
                    ],
                    "threshold": {"line": {"color": "#f8fafc", "width": 3}, "value": 0.6},
                },
            ))
            fig_v.update_layout(height=270, paper_bgcolor="rgba(0,0,0,0)", font=dict(color=_TEXT_COLOR), margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(fig_v, width="stretch")
            if mc["upgraded_channel"]:
                up = mc["upgraded_channel"]
                st.caption(f"Suggested concrete section: **{up['width_m']:.2f} m W × {up['depth_m']:.2f} m D** (Q = {up['Q']:.3f} m³/s, V = {up['V']:.2f} m/s).")

        with sc2.container(border=True):
            st.markdown("**Quick Rough-Sizing Summary (All 5 Interventions)**")
            sol_by_id = {s["solution_id"]: s for s in sols}
            rwh_sd = sol_by_id["rwh_system"]["sizing_details"]
            rp_sd = sol_by_id["recharge_pit"]["sizing_details"]
            pp_sd = sol_by_id["permeable_pavement"]["sizing_details"]
            rg_sd = sol_by_id["rain_garden"]["sizing_details"]
            id_sd = sol_by_id["improved_drainage"]["sizing_details"]
            st.dataframe(
                pd.DataFrame([
                    {"Intervention": "RWH Storage Tank", "Key Dimension / Spec": f"{rwh_sd['recommended_tank_L']:,.0f} L ({rwh_sd['tanks_5kL']}×5kL or {rwh_sd['tanks_2kL']}×2kL)"},
                    {"Intervention": rp_sd["subtype"], "Key Dimension / Spec": (f"0.5–1 m W × 1–1.5 m D × ~{rp_sd['trench_length_m']:.1f} m L" if rp_sd["trench_length_m"] > 0 else "Pit 1.5–2 m × 2–2.5 m D (boulder/gravel/sand)")},
                    {"Intervention": "Permeable Pavement", "Key Dimension / Spec": f"~{pp_sd['retrofit_area_sqm']:,.0f} m², stone base ≥{pp_sd['reservoir_depth_mm']} mm (40% void)"},
                    {"Intervention": "Rain Garden", "Key Dimension / Spec": f"~{rg_sd['footprint_sqm']:,.0f} m² footprint, 150–300 mm ponding zone"},
                    {"Intervention": "Improved Drain", "Key Dimension / Spec": (f"Box drain {id_sd['upgraded_width_m']:.2f} m W × {drain_h:.2f} m D + silt traps" if id_sd["upgraded_width_m"] else "Twin box culvert / detention + RWH shaving")},
                ]),
                hide_index=True, width="stretch",
            )
            st.caption(
                "**Filter media layering (bottom → top):** Boulders (5–20 cm) → Gravel (5–10 mm) → Coarse sand/morang (1.5–2 mm). "
                "**Permeable pavement setbacks:** 3 ft to bedrock/WT, 10 ft to foundations, 35 ft to septic."
            )

    with tabs[3]:
        st.markdown("**Seasonal Maintenance Calendar**")
        st.dataframe(
            pd.DataFrame([
                {"Phase": "Pre-Monsoon (May)", "Key Actions": "Clean roof gutters & first-flush diverters; replace top sand layer in recharge pits; desilt storm drains & grates; vacuum-sweep permeable pavers."},
                {"Phase": "Monsoon (Jun–Sep)", "Key Actions": "Inspect overflow bypasses after heavy storms; confirm rain gardens drain promptly (<48 hrs); check mosquito mesh on tank vents; clear plastic debris weekly."},
                {"Phase": "Post-Monsoon (Oct–Nov)", "Key Actions": "Flush silt chambers & inline filters; inspect drain masonry/slopes; replenish organic mulch in rain gardens; log actual water & tanker savings."},
            ]),
            hide_index=True, width="stretch",
        )

        snap = _pipeline_snapshot(place)
        html_report = build_pipeline_html_report(place, snap, f7, st.session_state["stormwater"])
        combined_json = {
            "site": place,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "pipeline_completion": f"{snap['done']}/8",
            "feature_7_estimate": f7["api_response"] if f7 else None,
            "feature_8_recommendations": api_f8_res,
        }

        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "Download Recommendations CSV", comp_df.to_csv(index=False),
            file_name="feature8_stormwater_recommendations.csv", mime="text/csv", icon=":material/download:", width="stretch",
        )
        d2.download_button(
            "Download Combined F7+F8 JSON", json.dumps(combined_json, indent=2),
            file_name="stormwater_pipeline_f7_f8.json", mime="application/json", icon=":material/code:", width="stretch",
        )
        d3.download_button(
            "Download Printable HTML Report", html_report,
            file_name="stormwater_site_action_plan.html", mime="text/html", icon=":material/description:", width="stretch",
        )

        with st.expander("Preview POST /api/v1/recommendations Contract", expanded=False):
            c_rq, c_rs = st.columns(2)
            with c_rq:
                st.caption("Request Payload")
                st.json(api_f8_req)
            with c_rs:
                st.caption("Response Payload")
                st.json(api_f8_res)


# ======================= Overview Executive Hub =======================
def _pipeline_snapshot(place: str | None) -> dict:
    if not place:
        return {
            "done": 0, "rain": None, "terrain": None, "surface": None,
            "drainage": None, "storage": None, "rwh": None,
            "collection": None, "stormwater": None,
        }
    rain = st.session_state.get("assessment") if st.session_state.get("assessment_place") == place else None
    terrain = _stored("terrain", place)
    surface = _stored("surface", place)
    drainage = _stored("drainage", place)
    storage = _stored("storage", place)
    rwh = _stored("rwh_locations", place)
    collection = _stored("collection", place)
    stormwater = _stored("stormwater", place)
    done = sum(x is not None for x in (rain, terrain, surface, drainage, storage, rwh, collection, stormwater))
    return {
        "done": done, "rain": rain, "terrain": terrain, "surface": surface,
        "drainage": drainage, "storage": storage, "rwh": rwh,
        "collection": collection, "stormwater": stormwater,
    }


def render_overview(selected: dict | None, demo: bool) -> None:
    st.title("Rainfall & Terrain Analysis")
    st.caption("End-to-end 8-stage urban water resilience & sustainable stormwater screening pipeline.")
    if not selected:
        _render_site_required("the 8-stage analysis pipeline")
        return

    place = label(selected)
    snap = _pipeline_snapshot(place)
    st.progress(float(snap["done"] / 8.0))
    st.caption(f"Pipeline completion: **{snap['done']} of 8 stages** ready for **{place}**.")

    pages = st.session_state.get("_nav_pages", {})
    stages = [
        ("1. Rainfall Forecast", "rainfall", snap["rain"],
         f"{snap['rain']['basis_mm']} mm ({snap['rain']['category']})" if snap["rain"] else "Pending"),
        ("2. Elevation Analysis", "elevation", snap["terrain"],
         f"{snap['terrain']['sink_count']} sink(s) · {snap['terrain']['mean_slope']:.1f}° slope" if snap["terrain"] else "Pending"),
        ("3. Surface Analysis", "surface", snap["surface"],
         f"C = {snap['surface']['c_comp']:.3f} · {snap['surface']['total_runoff_L']:,.0f} L" if snap["surface"] else "Pending"),
        ("4. Drainage Check", "drainage", snap["drainage"],
         f"Worst DR = {snap['drainage']['worst_dr']:.2f}" if snap["drainage"] else "Pending"),
        ("5. Storage Capacity", "storage", snap["storage"],
         f"Shortfall: {snap['storage']['A']:,.0f} L · U = {snap['storage']['U']:.0f}%" if snap["storage"] else "Pending"),
        ("6. RWH Locations", "rwh", snap["rwh"],
         f"{snap['rwh']['highly_suitable']} highly suitable / {snap['rwh']['total_candidates']}" if snap["rwh"] else "Pending"),
        ("7. Water Collection", "collection", snap["collection"],
         f"{snap['collection']['annual_harvest_L']:,.0f} L/yr · η={snap['collection']['collection_efficiency_pct']:.0f}%" if snap["collection"] else "Pending"),
        ("8. Stormwater Plan", "stormwater", snap["stormwater"],
         f"Top: {snap['stormwater']['top_solution']} ({snap['stormwater']['top_score']:.0f}/100)" if snap["stormwater"] else "Pending"),
    ]

    for row_start in (0, 4):
        cols = st.columns(4)
        for offset in range(4):
            title_s, key_s, obj, val_txt = stages[row_start + offset]
            with cols[offset].container(border=True):
                _badge("Ready" if obj is not None else "Pending", color="green" if obj is not None else "gray")
                st.markdown(f"**{title_s}**")
                st.caption(val_txt)
                if key_s in pages:
                    st.page_link(pages[key_s], label="Open", icon=":material/arrow_forward:")

    with st.expander("End-to-End Pipeline Flowchart (Features 1–8)", expanded=False):
        st.markdown(
            "1. **Rainfall Forecast** → hourly precipitation & heavy-rain alerts  \n"
            "2. **Elevation Analysis** → DEM slope, low-lying basins, D8 sinks  \n"
            "3. **Surface Characteristics** → land cover, composite `C`, event runoff  \n"
            "4. **Drainage Infrastructure** → Rational peak `Q`, Manning's capacity & DR, RWH peak shaving  \n"
            "5. **Water Storage Capacity** → tank balance, utilization %, additional shortfall `A`  \n"
            "6. **RWH Location Identification** → MCDA-ranked rooftops/open spaces/recharge + safety gates  \n"
            "7. **Water Collection Estimation** → multi-year rainfall, `A × R × C × η`, loss waterfall, tanker & INR savings  \n"
            "8. **Stormwater Management Plan** → Fit-Score ranking & sizing for all 5 interventions + Manning's velocity check + HTML/JSON/CSV report"
        )


# ======================= Router =======================
st.set_page_config(page_title="Rainfall & Terrain Analysis", page_icon=":material/water_drop:", layout="wide", initial_sidebar_state="expanded")


def _active_context() -> tuple[dict | None, bool]:
    demo = bool(st.session_state.get("demo_mode", False))
    if demo:
        selected = DEMO_PLACE
        st.session_state["location"] = selected
    else:
        selected = st.session_state.get("_real_location")
        if selected is None:
            curr = st.session_state.get("location")
            selected = curr if (curr and curr.get("name") != DEMO_PLACE["name"]) else None
        st.session_state["location"] = selected
    return selected, demo


p_overview = st.Page(lambda: render_overview(*_active_context()), title="Overview", icon=":material/dashboard:", url_path="overview", default=True)
p_rainfall = st.Page(lambda: (render_rainfall(*_active_context()) if _active_context()[0] else _render_site_required("Rainfall Forecast")), title="Rainfall Forecast", icon=":material/water_drop:", url_path="rainfall")
p_elevation = st.Page(lambda: (render_elevation(*_active_context()) if _active_context()[0] else _render_site_required("Elevation Analysis")), title="Elevation Analysis", icon=":material/terrain:", url_path="elevation")
p_surface = st.Page(lambda: (render_surface(*_active_context()) if _active_context()[0] else _render_site_required("Surface Characteristics")), title="Surface Characteristics", icon=":material/layers:", url_path="surface")
p_drainage = st.Page(lambda: (render_drainage(*_active_context()) if _active_context()[0] else _render_site_required("Drainage Infrastructure")), title="Drainage Infrastructure", icon=":material/waves:", url_path="drainage")
p_storage = st.Page(lambda: (render_storage(*_active_context()) if _active_context()[0] else _render_site_required("Water Storage Capacity")), title="Water Storage Capacity", icon=":material/water:", url_path="storage")
p_rwh = st.Page(lambda: (render_rwh_locations(*_active_context()) if _active_context()[0] else _render_site_required("RWH Locations")), title="RWH Locations", icon=":material/pin_drop:", url_path="rwh-locations")
p_collection = st.Page(lambda: (render_collection(*_active_context()) if _active_context()[0] else _render_site_required("Water Collection Estimation")), title="Water Collection (F7)", icon=":material/analytics:", url_path="collection")
p_stormwater = st.Page(lambda: (render_stormwater(*_active_context()) if _active_context()[0] else _render_site_required("Stormwater Recommendations")), title="Stormwater Plan (F8)", icon=":material/eco:", url_path="stormwater")

st.session_state["_nav_pages"] = {
    "overview": p_overview,
    "rainfall": p_rainfall,
    "elevation": p_elevation,
    "surface": p_surface,
    "drainage": p_drainage,
    "storage": p_storage,
    "rwh": p_rwh,
    "collection": p_collection,
    "stormwater": p_stormwater,
}

nav = st.navigation({
    "Workspace": [p_overview],
    "Analysis Pipeline": [p_rainfall, p_elevation, p_surface, p_drainage, p_storage, p_rwh, p_collection, p_stormwater],
})

with st.sidebar:
    st.markdown("### :material/water_drop: HydroPulse GIS")
    st.toggle("Demo mode (synthetic data)", key="demo_mode", help="Run all 8 modules offline using sample city data.")
    sidebar_status_slot = st.empty()
    st.divider()

_sel, _demo = _active_context()
_render_active_site_bar(_sel, _demo)
nav.run()

with sidebar_status_slot.container():
    if _sel:
        _snap = _pipeline_snapshot(label(_sel))
        st.caption(f"Pipeline readiness: {_snap['done']} / 8 complete")
        st.progress(float(_snap["done"] / 8.0))
    else:
        st.caption("Pipeline readiness: select a site")








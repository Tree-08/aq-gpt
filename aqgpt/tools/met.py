"""Meteorological data queries."""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"

_met_df = None


def _load():
    global _met_df
    if _met_df is None:
        _met_df = pd.read_parquet(DATA_DIR / "met.parquet")
        _met_df["time"] = pd.to_datetime(_met_df["time"])
    return _met_df


def get_met(t0: str, t1: str) -> pd.DataFrame:
    """Get met data for a time range."""
    df = _load()
    return df[(df["time"] >= pd.Timestamp(t0)) & (df["time"] <= pd.Timestamp(t1))].copy()


def dominant_wind(t0: str, t1: str) -> dict:
    """Get mean wind direction, speed, and components for a period."""
    df = get_met(t0, t1)
    if df.empty:
        return {"u": 0, "v": 0, "speed": 0, "direction": 0}
    u_mean = df["u10"].mean()
    v_mean = df["v10"].mean()
    speed = np.sqrt(u_mean**2 + v_mean**2)
    direction = np.degrees(np.arctan2(-u_mean, -v_mean)) % 360
    return {
        "u": round(u_mean, 2),
        "v": round(v_mean, 2),
        "speed": round(speed, 2),
        "direction": round(direction, 1),
        "direction_label": _wind_dir_label(direction),
    }


def get_blh_summary(t0: str, t1: str) -> dict:
    """Get boundary layer height summary."""
    df = get_met(t0, t1)
    if df.empty:
        return {}
    return {
        "mean_blh_m": round(df["blh"].mean(), 0),
        "min_blh_m": round(df["blh"].min(), 0),
        "max_blh_m": round(df["blh"].max(), 0),
        "low_blh_hours": int((df["blh"] < 500).sum()),
        "total_hours": len(df),
    }


def get_conditions_summary(t0: str, t1: str) -> dict:
    """Full meteorological conditions summary."""
    df = get_met(t0, t1)
    if df.empty:
        return {}
    wind = dominant_wind(t0, t1)
    blh = get_blh_summary(t0, t1)
    return {
        "wind": wind,
        "blh": blh,
        "temperature": {
            "mean": round(df["t2m"].mean(), 1),
            "min": round(df["t2m"].min(), 1),
            "max": round(df["t2m"].max(), 1),
        },
        "humidity": {
            "mean": round(df["rh"].mean(), 1),
        },
        "calm_wind_hours": int((df["wind_speed"] < 1.5).sum()),
        "stagnation_risk": "high" if df["wind_speed"].mean() < 2 and df["blh"].mean() < 600 else "moderate" if df["wind_speed"].mean() < 3 else "low",
    }


def _wind_dir_label(deg: float) -> str:
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    idx = int((deg + 11.25) / 22.5) % 16
    return dirs[idx]

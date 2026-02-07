"""Air quality station data queries."""

import pandas as pd
import numpy as np
from pathlib import Path
from shapely.geometry import Point

DATA_DIR = Path(__file__).parent.parent / "data"

_aq_df = None


def _load():
    global _aq_df
    if _aq_df is None:
        _aq_df = pd.read_parquet(DATA_DIR / "aq_stations.parquet")
        _aq_df["time"] = pd.to_datetime(_aq_df["time"])
    return _aq_df


def spatial_filter(df: pd.DataFrame, lat: float, lon: float, radius_km: float) -> pd.DataFrame:
    """Filter stations within radius_km of (lat, lon)."""
    # Approximate: 1 degree lat ~ 111 km, 1 degree lon ~ 111*cos(lat) km
    cos_lat = np.cos(np.radians(lat))
    df = df.copy()
    df["_dist_km"] = np.sqrt(
        ((df["lat"] - lat) * 111) ** 2 + ((df["lon"] - lon) * 111 * cos_lat) ** 2
    )
    return df[df["_dist_km"] <= radius_km].drop(columns=["_dist_km"])


def get_stations(lat: float, lon: float, radius_km: float) -> pd.DataFrame:
    """Get unique stations within radius."""
    df = _load()
    filtered = spatial_filter(df, lat, lon, radius_km)
    return filtered[["station_id", "station_name", "lat", "lon", "station_type"]].drop_duplicates()


def get_aq(lat: float, lon: float, radius_km: float, pollutant: str,
           t0: str, t1: str) -> pd.DataFrame:
    """Get AQ data for stations within radius, for a pollutant and time range."""
    df = _load()
    df = df[(df["time"] >= pd.Timestamp(t0)) & (df["time"] <= pd.Timestamp(t1))]
    df = spatial_filter(df, lat, lon, radius_km)
    if df.empty:
        return df
    return df[["station_id", "station_name", "time", pollutant]].copy()


def get_aq_summary(lat: float, lon: float, radius_km: float, pollutant: str,
                   t0: str, t1: str) -> pd.DataFrame:
    """Get mean, max, min of pollutant per station in time range."""
    df = get_aq(lat, lon, radius_km, pollutant, t0, t1)
    if df.empty:
        return df
    return df.groupby(["station_id", "station_name"])[pollutant].agg(["mean", "max", "min"]).round(1).reset_index()


def get_aq_timeseries(lat: float, lon: float, radius_km: float, pollutant: str,
                      t0: str, t1: str) -> pd.DataFrame:
    """Get hourly average across all stations in radius."""
    df = get_aq(lat, lon, radius_km, pollutant, t0, t1)
    if df.empty:
        return df
    return df.groupby("time")[pollutant].mean().round(1).reset_index()


def compare_periods(lat: float, lon: float, radius_km: float, pollutant: str,
                    t0_a: str, t1_a: str, t0_b: str, t1_b: str) -> dict:
    """Compare mean pollutant between two time periods."""
    df = _load()
    df = spatial_filter(df, lat, lon, radius_km)
    period_a = df[(df["time"] >= pd.Timestamp(t0_a)) & (df["time"] <= pd.Timestamp(t1_a))][pollutant].mean()
    period_b = df[(df["time"] >= pd.Timestamp(t0_b)) & (df["time"] <= pd.Timestamp(t1_b))][pollutant].mean()
    return {
        "period_a_mean": round(period_a, 1) if not np.isnan(period_a) else None,
        "period_b_mean": round(period_b, 1) if not np.isnan(period_b) else None,
        "change_pct": round((period_b - period_a) / period_a * 100, 1) if period_a > 0 else None,
    }

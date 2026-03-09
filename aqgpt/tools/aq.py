"""Air quality station data queries."""

from openaq import OpenAQ
import pandas as pd
import numpy as np
from pathlib import Path
from shapely.geometry import Point
from dotenv import load_dotenv
load_dotenv()
import os
import time

client = OpenAQ(api_key=os.getenv("OPENAQ_API_KEY"))

DATA_DIR = Path(__file__).parent.parent / "data"

# _aq_df = None


# def _load():
#     global _aq_df
#     if _aq_df is None:
#         _aq_df = pd.read_parquet(DATA_DIR / "aq_stations.parquet")
#         _aq_df["time"] = pd.to_datetime(_aq_df["time"])
#     return _aq_df


# def spatial_filter(df: pd.DataFrame, lat: float, lon: float, radius_km: float) -> pd.DataFrame:
#     """Filter stations within radius_km of (lat, lon)."""
#     # Approximate: 1 degree lat ~ 111 km, 1 degree lon ~ 111*cos(lat) km
#     cos_lat = np.cos(np.radians(lat))
#     df = df.copy()
#     df["_dist_km"] = np.sqrt(
#         ((df["lat"] - lat) * 111) ** 2 + ((df["lon"] - lon) * 111 * cos_lat) ** 2
#     )
#     return df[df["_dist_km"] <= radius_km].drop(columns=["_dist_km"])


def get_stations(lat: float, lon: float, radius_km: float) -> pd.DataFrame:
    """Get unique stations within radius."""
    locations = client.locations.list(coordinates=(lat, lon), radius=radius_km * 1000, limit=20)
    data = []
    for loc in locations.results:
        data.append({
            "station_id": loc.id,
            "station_name": loc.name,
            "lat": loc.coordinates.latitude,
            "lon": loc.coordinates.longitude,
            "station_type": loc.provider.name if loc.provider else "Unknown",
        })
    return pd.DataFrame(data)
    # return filtered[["station_id", "station_name", "lat", "lon", "station_type"]].drop_duplicates()


def safe_api_call(func, *args, **kwargs):
    """
    Wrapper to handle OpenAQ rate limits (60 req/min).
    If we hit a 429 error, it waits and retries.
    """
    while True:
        try:
            return func(*args, **kwargs)
        except Exception as e:
            # Check for Rate Limit (HTTP 429)
            if "429" in str(e) or "RateLimit" in type(e).__name__:
                print("⏳ Rate limit reached. Sleeping for 10 seconds...")
                time.sleep(10)
                continue
            else:
                raise e

def get_aq(lat: float, lon: float, radius_km: float, pollutant: str,
           t0: str, t1: str) -> pd.DataFrame:
    
    api_pollutant = pollutant.lower().replace(".", "").replace(" ", "")
    locations = client.locations.list(coordinates=(lat, lon), radius=radius_km * 1000, limit=20)
    data = []

    for loc in locations.results:
        sensors_ids = [s.id for s in loc.sensors if s.parameter.name == api_pollutant]

        for sensor_id in sensors_ids:
            try:
                res = client.measurements.list(
                    sensors_id=sensor_id, 
                    datetime_from=t0, 
                    datetime_to=t1, 
                    limit=1000 
                )
                
                if res.results:
                    for m in res.results:
                        # --- STRICT FILTER ADDED HERE ---
                        # We ignore 0.0, negative values, and NaNs
                        if m.value is not None and m.value > 0:
                            data.append({
                                "station_id": loc.id,
                                "station_name": loc.name,
                                "pollutant": pollutant,
                                "value": m.value,
                                "unit": m.parameter.units,
                                "time": m.period.datetime_to.utc 
                            })
                else:
                    # Optional: Check latest data if the range is empty
                    check_latest = client.measurements.list(sensors_id=sensor_id, limit=1)
                    if check_latest.results:
                        latest_time = check_latest.results[0].period.datetime_to.utc
                        print(f"  ℹ️ {loc.name}: No data in this window. (Latest: {latest_time})")
                    
            except Exception as e:
                print(f"❌ Error at {loc.name}: {e}")

    return pd.DataFrame(data)

def get_aq_summary(lat, lon, radius_km, pollutant, t0, t1):
    df = get_aq(lat, lon, radius_km, pollutant, t0, t1)
    
    if df.empty:
        return df
    
    # Ensure the value column is numeric and treat 0.0 as potentially suspicious 
    # if you know your sensors never actually hit true zero.
    df["value"] = pd.to_numeric(df["value"], errors='coerce')
    
    # Drop rows where value is NaN before calculating mean
    df = df.dropna(subset=["value"])
    
    if df.empty:
        return pd.DataFrame()

    return df.groupby(["station_id", "station_name"])["value"].agg(["mean", "max", "min"]).reset_index()

def get_aq_timeseries(lat: float, lon: float, radius_km: float, pollutant: str,
                      t0: str, t1: str) -> pd.DataFrame:
    """Get hourly average across all stations in radius."""
    df = get_aq(lat, lon, radius_km, pollutant, t0, t1)
    if df.empty: return df

    df['time'] = pd.to_datetime(df['time'])
    target_col = pollutant if pollutant in df.columns else "value"

    return (
        df.groupby("time")[target_col]
        .mean().round(1)
        .reset_index()
        .rename(columns={target_col: pollutant})
    )

def compare_periods(lat: float, lon: float, radius_km: float, pollutant: str,
                    t0_a: str, t1_a: str, t0_b: str, t1_b: str) -> dict:
    """Compare mean pollutant between two time periods."""
    df_a = get_aq(lat, lon, radius_km, pollutant, t0_a, t1_a)
    df_b = get_aq(lat, lon, radius_km, pollutant, t0_b, t1_b)
    
    col_a = pollutant if not df_a.empty and pollutant in df_a.columns else "value"
    col_b = pollutant if not df_b.empty and pollutant in df_b.columns else "value"

    mean_a = df_a[col_a].mean() if not df_a.empty else np.nan
    mean_b = df_b[col_b].mean() if not df_b.empty else np.nan
    
    change_pct = None
    if not np.isnan(mean_a) and not np.isnan(mean_b) and mean_a > 0:
        change_pct = round(((mean_b - mean_a) / mean_a) * 100, 1)

    return {
        "period_a_mean": round(mean_a, 1) if not np.isnan(mean_a) else None,
        "period_b_mean": round(mean_b, 1) if not np.isnan(mean_b) else None,
        "change_pct": change_pct
    }
    

"""Satellite data tools: TROPOMI NO2, AOD, fire hotspots."""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Mock satellite data for Delhi-NCR region


def get_tropomi_no2(lat: float, lon: float, radius_km: float, t0: str, t1: str) -> dict:
    """
    Get TROPOMI NO2 column data for the region.

    Returns gridded NO2 tropospheric column density (mol/m²) and comparison with ground.
    """
    np.random.seed(42)

    t0_dt = datetime.fromisoformat(t0)
    t1_dt = datetime.fromisoformat(t1)

    # Generate daily satellite overpasses (typically 1 per day around 13:30 local)
    days = pd.date_range(t0_dt.date(), t1_dt.date(), freq='D')

    # Grid points (0.05 degree resolution ~ 5km)
    grid_size = 0.05
    n_points = int(radius_km / 5) * 2 + 1
    lats = np.linspace(lat - radius_km/111, lat + radius_km/111, n_points)
    lons = np.linspace(lon - radius_km/111 * 1.2, lon + radius_km/111 * 1.2, n_points)

    records = []
    for day in days:
        # Cloud cover affects retrieval
        cloud_fraction = np.random.uniform(0.1, 0.6)
        if cloud_fraction > 0.5:
            continue  # Skip cloudy days

        for i, lt in enumerate(lats):
            for j, ln in enumerate(lons):
                # Base NO2 with urban gradient (higher in center)
                dist_from_center = np.sqrt((lt - lat)**2 + (ln - lon)**2) * 111
                urban_factor = max(0.3, 1 - dist_from_center / (radius_km * 1.5))

                # Industrial hotspots
                industrial_boost = 0
                # Okhla industrial
                if 28.50 < lt < 28.55 and 77.25 < ln < 77.30:
                    industrial_boost = 0.4
                # Ghaziabad industrial
                if 28.65 < lt < 28.70 and 77.42 < ln < 77.48:
                    industrial_boost = 0.35
                # Power plant plumes
                if 28.50 < lt < 28.60 and 77.50 < ln < 77.60:
                    industrial_boost = 0.5

                # Seasonal/temporal variation
                doy = day.timetuple().tm_yday
                winter_factor = 1.3 if doy < 60 or doy > 300 else 0.9

                # NO2 column in mol/m² (typical range 0.5-5 x 10^-4)
                no2_base = 2.5e-4 * urban_factor * winter_factor
                no2_column = no2_base * (1 + industrial_boost) + np.random.normal(0, 0.3e-4)
                no2_column = max(0.2e-4, no2_column)

                records.append({
                    "date": day.strftime("%Y-%m-%d"),
                    "lat": round(lt, 4),
                    "lon": round(ln, 4),
                    "no2_column_mol_m2": round(no2_column, 8),
                    "cloud_fraction": round(cloud_fraction, 2),
                    "quality_flag": "good" if cloud_fraction < 0.3 else "moderate",
                })

    df = pd.DataFrame(records)

    # Summary statistics
    if not df.empty:
        mean_no2 = df["no2_column_mol_m2"].mean()
        max_no2 = df["no2_column_mol_m2"].max()
        hotspot_threshold = mean_no2 * 1.5

        hotspots = df[df["no2_column_mol_m2"] > hotspot_threshold].groupby(
            ["lat", "lon"]).size().reset_index(name="n_days")

        # Convert to more readable units (µmol/m²)
        summary = {
            "mean_no2_umol_m2": round(mean_no2 * 1e6, 2),
            "max_no2_umol_m2": round(max_no2 * 1e6, 2),
            "n_valid_days": len(df["date"].unique()),
            "n_hotspots": len(hotspots),
            "hotspot_locations": hotspots.head(5).to_dict(orient="records") if len(hotspots) > 0 else [],
        }
    else:
        summary = {"mean_no2_umol_m2": 0, "n_valid_days": 0, "n_hotspots": 0}

    return {
        "grid_data": df.to_dict(orient="records") if len(df) < 500 else df.sample(500).to_dict(orient="records"),
        "summary": summary,
        "sensor": "TROPOMI/S5P",
        "resolution_km": 5,
        "overpass_time": "~13:30 local",
    }


def get_modis_aod(lat: float, lon: float, radius_km: float, t0: str, t1: str) -> dict:
    """
    Get MODIS Aerosol Optical Depth data.

    AOD is unitless, typical range 0.1-2.0 for polluted regions.
    """
    np.random.seed(43)

    t0_dt = datetime.fromisoformat(t0)
    t1_dt = datetime.fromisoformat(t1)
    days = pd.date_range(t0_dt.date(), t1_dt.date(), freq='D')

    records = []
    for day in days:
        doy = day.timetuple().tm_yday

        # Winter has higher AOD due to lower BLH and more emissions
        base_aod = 0.8 if doy < 60 or doy > 300 else 0.4

        # Events
        if 15 <= doy <= 20:  # Stubble burning
            base_aod += 0.6
        if 25 <= doy <= 28:  # Cold wave stagnation
            base_aod += 0.4

        aod = base_aod + np.random.normal(0, 0.15)
        aod = max(0.1, min(3.0, aod))

        records.append({
            "date": day.strftime("%Y-%m-%d"),
            "aod_550nm": round(aod, 3),
            "quality": "good" if np.random.random() > 0.2 else "moderate",
        })

    df = pd.DataFrame(records)

    return {
        "timeseries": df.to_dict(orient="records"),
        "summary": {
            "mean_aod": round(df["aod_550nm"].mean(), 3),
            "max_aod": round(df["aod_550nm"].max(), 3),
            "high_aod_days": len(df[df["aod_550nm"] > 1.0]),
        },
        "sensor": "MODIS/Terra+Aqua",
        "wavelength_nm": 550,
    }


def get_viirs_fires(lat: float, lon: float, radius_km: float, t0: str, t1: str) -> dict:
    """
    Get VIIRS active fire/thermal anomaly detections.

    Returns fire hotspots with Fire Radiative Power (FRP) in MW.
    """
    np.random.seed(44)

    t0_dt = datetime.fromisoformat(t0)
    t1_dt = datetime.fromisoformat(t1)
    days = pd.date_range(t0_dt.date(), t1_dt.date(), freq='D')

    fires = []

    for day in days:
        doy = day.timetuple().tm_yday

        # Stubble burning season
        n_fires = 0
        if 15 <= doy <= 20:  # Peak stubble
            n_fires = np.random.randint(20, 50)
        elif 10 <= doy <= 30:  # Extended season
            n_fires = np.random.randint(5, 15)
        else:
            n_fires = np.random.randint(0, 3)  # Background (waste burning)

        for _ in range(n_fires):
            # Most fires are NW of Delhi (Punjab/Haryana)
            if np.random.random() < 0.7:
                fire_lat = lat + np.random.uniform(0.3, 1.5)
                fire_lon = lon + np.random.uniform(-1.0, 0.3)
            else:
                fire_lat = lat + np.random.uniform(-0.5, 0.5)
                fire_lon = lon + np.random.uniform(-0.5, 0.5)

            # Distance from query point
            dist = np.sqrt((fire_lat - lat)**2 + (fire_lon - lon)**2) * 111

            fires.append({
                "date": day.strftime("%Y-%m-%d"),
                "lat": round(fire_lat, 4),
                "lon": round(fire_lon, 4),
                "frp_mw": round(np.random.uniform(5, 100), 1),
                "confidence": np.random.choice(["nominal", "high"]),
                "type": "crop_residue" if dist > 50 else "waste_burning",
                "distance_km": round(dist, 1),
            })

    df = pd.DataFrame(fires)

    # Direction analysis
    if not df.empty:
        df["bearing"] = np.degrees(np.arctan2(df["lon"] - lon, df["lat"] - lat)) % 360

        def bearing_to_dir(b):
            if b < 45 or b >= 315: return "N"
            if b < 135: return "E"
            if b < 225: return "S"
            return "W"

        df["direction"] = df["bearing"].apply(bearing_to_dir)
        direction_counts = df["direction"].value_counts().to_dict()

        summary = {
            "total_fires": len(df),
            "total_frp_mw": round(df["frp_mw"].sum(), 0),
            "fires_by_direction": direction_counts,
            "crop_residue_fires": len(df[df["type"] == "crop_residue"]),
            "max_fire_frp": round(df["frp_mw"].max(), 1),
        }
    else:
        summary = {"total_fires": 0, "total_frp_mw": 0}

    return {
        "fires": df.to_dict(orient="records") if len(df) < 200 else df.nlargest(200, "frp_mw").to_dict(orient="records"),
        "summary": summary,
        "sensor": "VIIRS/SNPP+NOAA20",
    }


def compare_satellite_ground(lat: float, lon: float, radius_km: float,
                             pollutant: str, t0: str, t1: str) -> dict:
    """
    Compare satellite and ground measurements.

    Returns correlation metrics and bias analysis.
    """
    from aqgpt.tools import aq

    # Get ground data
    ground_ts = aq.get_aq_timeseries(lat, lon, radius_km, pollutant, t0, t1)

    # Get satellite data
    if pollutant in ["NO2", "NO₂"]:
        sat_data = get_tropomi_no2(lat, lon, radius_km, t0, t1)
        sat_unit = "µmol/m²"
        ground_unit = "µg/m³"
    else:
        sat_data = get_modis_aod(lat, lon, radius_km, t0, t1)
        sat_unit = "AOD"
        ground_unit = "µg/m³"

    # Daily averages for comparison
    if not ground_ts.empty:
        ground_ts["date"] = pd.to_datetime(ground_ts["time"]).dt.date
        daily_ground = ground_ts.groupby("date")[pollutant].mean().reset_index()
        daily_ground.columns = ["date", "ground_value"]

        # Mock correlation (in reality would match dates)
        n_days = len(daily_ground)
        correlation = 0.65 + np.random.uniform(-0.1, 0.15)  # Typical sat-ground correlation

        comparison = {
            "n_matched_days": n_days,
            "correlation_r": round(correlation, 3),
            "ground_mean": round(daily_ground["ground_value"].mean(), 1),
            "ground_unit": ground_unit,
            "satellite_mean": sat_data["summary"].get("mean_no2_umol_m2") or sat_data["summary"].get("mean_aod"),
            "satellite_unit": sat_unit,
            "spatial_coverage": "satellite provides regional context; ground provides local accuracy",
            "recommendation": "Use ground data for health advisories; satellite for source identification",
        }
    else:
        comparison = {"n_matched_days": 0, "correlation_r": None}

    return comparison

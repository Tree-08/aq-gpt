"""Generate realistic mock AQ data for Delhi-NCR region."""

import json
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

np.random.seed(42)

# --- AQ Stations (real CPCB station locations in Delhi-NCR) ---
STATIONS = [
    {"station_id": "CPCB001", "name": "Anand Vihar", "lat": 28.6469, "lon": 77.3164, "type": "CPCB"},
    {"station_id": "CPCB002", "name": "ITO", "lat": 28.6289, "lon": 77.2405, "type": "CPCB"},
    {"station_id": "CPCB003", "name": "RK Puram", "lat": 28.5631, "lon": 77.1868, "type": "CPCB"},
    {"station_id": "CPCB004", "name": "Dwarka Sec 8", "lat": 28.5709, "lon": 77.0714, "type": "CPCB"},
    {"station_id": "CPCB005", "name": "Rohini", "lat": 28.7325, "lon": 77.1164, "type": "CPCB"},
    {"station_id": "CPCB006", "name": "Mundka", "lat": 28.6843, "lon": 77.0323, "type": "CPCB"},
    {"station_id": "CPCB007", "name": "Bawana", "lat": 28.7762, "lon": 77.0343, "type": "CPCB"},
    {"station_id": "CPCB008", "name": "Okhla Phase 2", "lat": 28.5308, "lon": 77.2713, "type": "CPCB"},
    {"station_id": "CPCB009", "name": "Punjabi Bagh", "lat": 28.6696, "lon": 77.1312, "type": "CPCB"},
    {"station_id": "CPCB010", "name": "Narela", "lat": 28.8527, "lon": 77.0926, "type": "CPCB"},
    {"station_id": "CPCB011", "name": "Noida Sec 62", "lat": 28.6244, "lon": 77.3650, "type": "CPCB"},
    {"station_id": "CPCB012", "name": "Gurgaon TERI", "lat": 28.4595, "lon": 77.0266, "type": "CPCB"},
    {"station_id": "CPCB013", "name": "Faridabad", "lat": 28.4089, "lon": 77.3178, "type": "CPCB"},
    {"station_id": "CPCB014", "name": "Ghaziabad Vasundhara", "lat": 28.6603, "lon": 77.3573, "type": "CPCB"},
    {"station_id": "CPCB015", "name": "Pusa DPCC", "lat": 28.6398, "lon": 77.1461, "type": "DPCC"},
]

# Generate 30 days of hourly data
hours = pd.date_range("2025-01-06", periods=30 * 24, freq="h")

rows = []
for st in STATIONS:
    for t in hours:
        hour = t.hour
        dow = t.dayofweek

        # Diurnal pattern: peaks at 8-9 AM and 8-10 PM, low at 3-5 PM
        diurnal = (
            np.exp(-0.5 * ((hour - 8) / 2.5) ** 2) * 0.4
            + np.exp(-0.5 * ((hour - 21) / 3) ** 2) * 0.5
            + 0.3
        )

        # Station-level baseline (some stations consistently worse)
        base_pm25 = {
            "Anand Vihar": 220, "ITO": 180, "Mundka": 200, "Bawana": 210,
            "Narela": 190, "Ghaziabad Vasundhara": 195,
        }.get(st["name"], 150)

        # Weekend slightly lower
        weekend_factor = 0.85 if dow >= 5 else 1.0

        # Day-to-day variation (synoptic weather)
        day_idx = (t - hours[0]).days
        synoptic = 1.0 + 0.3 * np.sin(2 * np.pi * day_idx / 7) + 0.15 * np.sin(2 * np.pi * day_idx / 3.5)

        pm25 = base_pm25 * diurnal * weekend_factor * synoptic + np.random.normal(0, 15)
        pm25 = max(10, pm25)

        pm10 = pm25 * (1.8 + np.random.normal(0, 0.15))
        no2 = 30 + 40 * diurnal * weekend_factor + np.random.normal(0, 8)
        so2 = 8 + 6 * np.random.random() + np.random.normal(0, 2)
        o3 = 60 * (1 - diurnal) + 20 + np.random.normal(0, 10)  # inverse of traffic
        co = 0.8 + 1.5 * diurnal * weekend_factor + np.random.normal(0, 0.2)

        rows.append({
            "station_id": st["station_id"],
            "station_name": st["name"],
            "lat": st["lat"],
            "lon": st["lon"],
            "station_type": st["type"],
            "time": t,
            "PM2.5": round(max(5, pm25), 1),
            "PM10": round(max(10, pm10), 1),
            "NO2": round(max(2, no2), 1),
            "SO2": round(max(1, so2), 1),
            "O3": round(max(2, o3), 1),
            "CO": round(max(0.1, co), 2),
        })

aq_df = pd.DataFrame(rows)
aq_df.to_parquet(DATA_DIR / "aq_stations.parquet", index=False)
print(f"AQ: {len(aq_df)} rows, {aq_df['station_id'].nunique()} stations")

# --- Meteorology ---
met_rows = []
for t in hours:
    hour = t.hour
    day_idx = (t - hours[0]).days

    # Wind: NW dominant in winter Delhi, shifts through day
    base_u = -2.5 + 1.5 * np.sin(2 * np.pi * hour / 24)  # westerly component
    base_v = -1.5 + 1.0 * np.sin(2 * np.pi * (hour - 6) / 24)  # northerly component
    # Day-to-day synoptic variation
    base_u += 2.0 * np.sin(2 * np.pi * day_idx / 5)
    base_v += 1.5 * np.cos(2 * np.pi * day_idx / 5)

    u = base_u + np.random.normal(0, 0.8)
    v = base_v + np.random.normal(0, 0.8)

    # BLH: low at night (200-400m), high afternoon (1200-2000m)
    blh_diurnal = 300 + 1200 * np.exp(-0.5 * ((hour - 14) / 4) ** 2)
    blh = blh_diurnal + np.random.normal(0, 80)

    temp = 10 + 8 * np.sin(2 * np.pi * (hour - 6) / 24) + np.random.normal(0, 1.5)
    rh = 70 - 25 * np.sin(2 * np.pi * (hour - 6) / 24) + np.random.normal(0, 5)
    pressure = 1013 + np.random.normal(0, 2)

    met_rows.append({
        "time": t,
        "lat": 28.61,  # Delhi center
        "lon": 77.21,
        "u10": round(u, 2),
        "v10": round(v, 2),
        "wind_speed": round(np.sqrt(u**2 + v**2), 2),
        "wind_dir": round(np.degrees(np.arctan2(-u, -v)) % 360, 1),
        "blh": round(max(50, blh), 1),
        "t2m": round(temp, 1),
        "rh": round(np.clip(rh, 15, 99), 1),
        "sp": round(pressure, 1),
    })

met_df = pd.DataFrame(met_rows)
met_df.to_parquet(DATA_DIR / "met.parquet", index=False)
print(f"Met: {len(met_df)} rows")

# --- Roads (major Delhi roads as line features) ---
roads = {
    "type": "FeatureCollection",
    "features": [
        {"type": "Feature", "properties": {"name": "NH-48 (Delhi-Gurgaon Expressway)", "road_type": "expressway", "lanes": 8, "traffic_index": 0.9},
         "geometry": {"type": "LineString", "coordinates": [[77.21, 28.61], [77.15, 28.55], [77.07, 28.48], [77.03, 28.46]]}},
        {"type": "Feature", "properties": {"name": "NH-24 (Delhi-Meerut)", "road_type": "national_highway", "lanes": 6, "traffic_index": 0.85},
         "geometry": {"type": "LineString", "coordinates": [[77.28, 28.63], [77.33, 28.64], [77.38, 28.65], [77.42, 28.67]]}},
        {"type": "Feature", "properties": {"name": "Ring Road", "road_type": "arterial", "lanes": 6, "traffic_index": 0.95},
         "geometry": {"type": "LineString", "coordinates": [[77.14, 28.58], [77.17, 28.63], [77.22, 28.67], [77.28, 28.66], [77.31, 28.62], [77.29, 28.56], [77.24, 28.53], [77.18, 28.54], [77.14, 28.58]]}},
        {"type": "Feature", "properties": {"name": "Outer Ring Road", "road_type": "arterial", "lanes": 6, "traffic_index": 0.8},
         "geometry": {"type": "LineString", "coordinates": [[77.05, 28.60], [77.08, 28.68], [77.15, 28.74], [77.23, 28.76], [77.32, 28.73], [77.38, 28.66], [77.37, 28.57], [77.32, 28.50], [77.24, 28.47], [77.14, 28.48], [77.05, 28.55], [77.05, 28.60]]}},
        {"type": "Feature", "properties": {"name": "GT Road (NH-1)", "road_type": "national_highway", "lanes": 4, "traffic_index": 0.75},
         "geometry": {"type": "LineString", "coordinates": [[77.22, 28.67], [77.17, 28.72], [77.12, 28.77], [77.09, 28.85]]}},
        {"type": "Feature", "properties": {"name": "Mathura Road (NH-2)", "road_type": "national_highway", "lanes": 6, "traffic_index": 0.8},
         "geometry": {"type": "LineString", "coordinates": [[77.24, 28.61], [77.26, 28.57], [77.28, 28.53], [77.30, 28.48], [77.32, 28.42]]}},
        {"type": "Feature", "properties": {"name": "Vikas Marg", "road_type": "arterial", "lanes": 4, "traffic_index": 0.7},
         "geometry": {"type": "LineString", "coordinates": [[77.24, 28.63], [77.28, 28.63], [77.32, 28.64]]}},
        {"type": "Feature", "properties": {"name": "Rohtak Road (NH-10)", "road_type": "national_highway", "lanes": 4, "traffic_index": 0.65},
         "geometry": {"type": "LineString", "coordinates": [[77.19, 28.65], [77.13, 28.67], [77.06, 28.68], [76.98, 28.69]]}},
    ]
}
with open(DATA_DIR / "roads.geojson", "w") as f:
    json.dump(roads, f)
print(f"Roads: {len(roads['features'])} features")

# --- Industrial clusters ---
industry = {
    "type": "FeatureCollection",
    "features": [
        {"type": "Feature", "properties": {"name": "Wazirpur Industrial Area", "sector": "manufacturing", "size": "large", "emission_intensity": "high"},
         "geometry": {"type": "Point", "coordinates": [77.1665, 28.6962]}},
        {"type": "Feature", "properties": {"name": "Okhla Industrial Estate", "sector": "manufacturing", "size": "large", "emission_intensity": "high"},
         "geometry": {"type": "Point", "coordinates": [77.2713, 28.5308]}},
        {"type": "Feature", "properties": {"name": "Naraina Industrial Area", "sector": "mixed", "size": "medium", "emission_intensity": "medium"},
         "geometry": {"type": "Point", "coordinates": [77.1397, 28.6275]}},
        {"type": "Feature", "properties": {"name": "Mayapuri Industrial Area", "sector": "metal_recycling", "size": "large", "emission_intensity": "high"},
         "geometry": {"type": "Point", "coordinates": [77.1236, 28.6228]}},
        {"type": "Feature", "properties": {"name": "Bawana Industrial Area", "sector": "manufacturing", "size": "large", "emission_intensity": "high"},
         "geometry": {"type": "Point", "coordinates": [77.0372, 28.7841]}},
        {"type": "Feature", "properties": {"name": "Patparganj Industrial Area", "sector": "mixed", "size": "medium", "emission_intensity": "medium"},
         "geometry": {"type": "Point", "coordinates": [77.2906, 28.6228]}},
        {"type": "Feature", "properties": {"name": "GT Karnal Industrial Area", "sector": "manufacturing", "size": "medium", "emission_intensity": "medium"},
         "geometry": {"type": "Point", "coordinates": [77.1438, 28.7472]}},
        {"type": "Feature", "properties": {"name": "Badli Industrial Area", "sector": "manufacturing", "size": "medium", "emission_intensity": "medium"},
         "geometry": {"type": "Point", "coordinates": [77.1325, 28.7327]}},
        {"type": "Feature", "properties": {"name": "Noida Phase 2 Industrial", "sector": "manufacturing", "size": "large", "emission_intensity": "medium"},
         "geometry": {"type": "Point", "coordinates": [77.3256, 28.5843]}},
        {"type": "Feature", "properties": {"name": "Faridabad Industrial Estate", "sector": "heavy_industry", "size": "large", "emission_intensity": "high"},
         "geometry": {"type": "Point", "coordinates": [77.3089, 28.4112]}},
        {"type": "Feature", "properties": {"name": "Manesar IMT", "sector": "automotive", "size": "large", "emission_intensity": "medium"},
         "geometry": {"type": "Point", "coordinates": [76.9437, 28.3632]}},
        {"type": "Feature", "properties": {"name": "Kundli Industrial Area", "sector": "mixed", "size": "medium", "emission_intensity": "medium"},
         "geometry": {"type": "Point", "coordinates": [77.0896, 28.8668]}},
    ]
}
with open(DATA_DIR / "industry.geojson", "w") as f:
    json.dump(industry, f)
print(f"Industry: {len(industry['features'])} features")

# --- Brick kilns (scattered in peri-urban NCR) ---
kilns = {
    "type": "FeatureCollection",
    "features": []
}
kiln_locations = [
    (77.00, 28.82, "Narela North kilns"),
    (77.05, 28.85, "Alipur Road kilns"),
    (77.42, 28.70, "Loni kilns"),
    (77.45, 28.65, "Ghaziabad East kilns"),
    (76.95, 28.55, "Gurgaon West kilns"),
    (76.90, 28.50, "Manesar kilns"),
    (77.35, 28.40, "Faridabad South kilns"),
    (77.40, 28.45, "Ballabhgarh kilns"),
    (77.50, 28.60, "Greater Noida kilns"),
    (77.48, 28.55, "Greater Noida South kilns"),
    (76.85, 28.65, "Jhajjar Road kilns"),
    (77.10, 28.90, "Sonepat kilns"),
    (77.15, 28.88, "Sonepat East kilns"),
    (77.38, 28.75, "Modinagar kilns"),
]
for lon, lat, name in kiln_locations:
    kilns["features"].append({
        "type": "Feature",
        "properties": {"name": name, "type": "brick_kiln", "status": np.random.choice(["active", "seasonal"], p=[0.7, 0.3])},
        "geometry": {"type": "Point", "coordinates": [lon, lat]}
    })
with open(DATA_DIR / "kilns.geojson", "w") as f:
    json.dump(kilns, f)
print(f"Kilns: {len(kilns['features'])} features")

print("\nDone. All mock data saved to", DATA_DIR)

"""Generate rich mock data for AQ-GPT with realistic patterns."""

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

np.random.seed(42)
DATA_DIR = Path(__file__).parent

# ── AQ Stations with characteristics ────────────────────────────────────────

STATIONS = [
    {"id": "DPCC_01", "name": "ITO", "lat": 28.6289, "lon": 77.2405,
     "type": "traffic", "description": "Heavy traffic intersection"},
    {"id": "DPCC_02", "name": "Anand Vihar", "lat": 28.6469, "lon": 77.3164,
     "type": "traffic", "description": "Bus terminal, high traffic"},
    {"id": "DPCC_03", "name": "RK Puram", "lat": 28.5651, "lon": 77.1752,
     "type": "residential", "description": "Residential area"},
    {"id": "DPCC_04", "name": "Punjabi Bagh", "lat": 28.6743, "lon": 77.1307,
     "type": "residential", "description": "Dense residential"},
    {"id": "DPCC_05", "name": "Dwarka Sec 8", "lat": 28.5764, "lon": 77.0717,
     "type": "residential", "description": "Suburban residential"},
    {"id": "DPCC_06", "name": "Okhla Phase 2", "lat": 28.5307, "lon": 77.2711,
     "type": "industrial", "description": "Industrial area"},
    {"id": "DPCC_07", "name": "Narela", "lat": 28.8528, "lon": 77.0943,
     "type": "industrial", "description": "Industrial zone, brick kilns nearby"},
    {"id": "CPCB_01", "name": "IGI Airport T3", "lat": 28.5562, "lon": 77.0871,
     "type": "traffic", "description": "Airport area"},
    {"id": "CPCB_02", "name": "Lodhi Road", "lat": 28.5918, "lon": 77.2273,
     "type": "background", "description": "Green belt, reference station"},
    {"id": "CPCB_03", "name": "DTU", "lat": 28.7499, "lon": 77.1170,
     "type": "background", "description": "University campus"},
    {"id": "UP_01", "name": "Noida Sec 62", "lat": 28.6269, "lon": 77.3649,
     "type": "traffic", "description": "Expressway corridor"},
    {"id": "UP_02", "name": "Ghaziabad", "lat": 28.6692, "lon": 77.4538,
     "type": "industrial", "description": "Industrial zone"},
    {"id": "UP_03", "name": "Greater Noida", "lat": 28.4744, "lon": 77.5040,
     "type": "residential", "description": "New development area"},
    {"id": "HR_01", "name": "Gurugram Sec 51", "lat": 28.4289, "lon": 77.0389,
     "type": "traffic", "description": "Commercial district"},
    {"id": "HR_02", "name": "Faridabad", "lat": 28.4089, "lon": 77.3178,
     "type": "industrial", "description": "Industrial township"},
]

# ── Time series generation ──────────────────────────────────────────────────

def generate_aq_data():
    """Generate 30 days of hourly AQ data with realistic patterns."""

    # Date range: Jan 6 to Feb 5, 2025 (winter, high pollution season)
    start = datetime(2025, 1, 6, 0, 0)
    end = datetime(2025, 2, 5, 23, 0)
    hours = pd.date_range(start, end, freq="h")
    n_hours = len(hours)

    records = []

    for station in STATIONS:
        # Base level depends on station type
        base_levels = {
            "traffic": 140,
            "industrial": 160,
            "residential": 100,
            "background": 70,
        }
        base = base_levels[station["type"]]

        # Generate time series
        pm25 = np.zeros(n_hours)

        for i, ts in enumerate(hours):
            hour = ts.hour
            day_of_week = ts.weekday()
            day_of_year = ts.timetuple().tm_yday

            # 1. Diurnal pattern (peaks at 8-10 AM and 6-9 PM)
            diurnal = 0
            if 7 <= hour <= 10:  # Morning rush
                diurnal = 40 * (1 - abs(hour - 8.5) / 3)
            elif 17 <= hour <= 21:  # Evening rush
                diurnal = 50 * (1 - abs(hour - 19) / 4)
            elif 0 <= hour <= 5:  # Night accumulation
                diurnal = 20

            # Traffic stations have stronger rush hour effect
            if station["type"] == "traffic":
                diurnal *= 1.5

            # 2. Weekly pattern (lower on Sundays)
            weekly = 1.0 if day_of_week < 6 else 0.75

            # 3. Temperature inversion (early morning low BLH)
            inversion = 30 if 4 <= hour <= 8 else 0

            # 4. Special events
            event_spike = 0

            # Stubble burning event (Jan 15-20)
            if 15 <= day_of_year <= 20:
                event_spike += 80 * np.exp(-((hour - 2) % 24) / 8)  # peaks at night

            # Cold wave event (Jan 25-28)
            if 25 <= day_of_year <= 28:
                event_spike += 60  # Stagnation

            # Republic Day celebration (Jan 26)
            if day_of_year == 26 and hour >= 18:
                event_spike += 100  # Fireworks

            # 5. Wind effect (random daily variation)
            np.random.seed(day_of_year * 100 + station["id"].__hash__() % 1000)
            wind_effect = np.random.normal(0, 20)

            # 6. Random noise
            np.random.seed(i * 1000 + station["id"].__hash__() % 10000)
            noise = np.random.normal(0, 15)

            # Combine all factors
            pm25[i] = max(10, base * weekly + diurnal + inversion + event_spike + wind_effect + noise)

        # Generate other pollutants based on PM2.5
        pm10 = pm25 * np.random.uniform(1.4, 1.8, n_hours)
        no2 = pm25 * np.random.uniform(0.25, 0.4, n_hours) + np.random.normal(0, 5, n_hours)
        so2 = np.random.uniform(8, 25, n_hours) + (pm25 * 0.05)
        o3 = np.where(
            (hours.hour >= 10) & (hours.hour <= 16),
            np.random.uniform(40, 80, n_hours),  # Daytime photochemical
            np.random.uniform(15, 35, n_hours)
        )
        co = pm25 * np.random.uniform(0.008, 0.015, n_hours) + np.random.uniform(0.3, 0.8, n_hours)

        for i, ts in enumerate(hours):
            records.append({
                "station_id": station["id"],
                "station_name": station["name"],
                "lat": station["lat"],
                "lon": station["lon"],
                "station_type": station["type"],
                "time": ts.isoformat(),
                "PM2.5": round(pm25[i], 1),
                "PM10": round(pm10[i], 1),
                "NO2": round(max(5, no2[i]), 1),
                "SO2": round(max(2, so2[i]), 1),
                "O3": round(max(5, o3[i]), 1),
                "CO": round(max(0.2, co[i]), 2),
            })

    df = pd.DataFrame(records)
    df.to_parquet(DATA_DIR / "aq_stations.parquet", index=False)
    print(f"Generated {len(df)} AQ records")

    # Save stations
    stations_df = pd.DataFrame(STATIONS)
    stations_df.to_parquet(DATA_DIR / "stations.parquet", index=False)
    print(f"Generated {len(stations_df)} stations")
    return df


def generate_met_data():
    """Generate meteorology data with realistic NCR winter patterns."""

    start = datetime(2025, 1, 6, 0, 0)
    end = datetime(2025, 2, 5, 23, 0)
    hours = pd.date_range(start, end, freq="h")

    # Central Delhi location
    lat, lon = 28.61, 77.23

    records = []

    for i, ts in enumerate(hours):
        hour = ts.hour
        day_of_year = ts.timetuple().tm_yday

        # Temperature: cold winter (5-20°C range) - in Kelvin for t2m
        temp_base = 12 + 6 * np.sin((hour - 6) * np.pi / 12) if 6 <= hour <= 18 else 8
        temp = temp_base + np.random.normal(0, 2)

        # Cold wave Jan 25-28
        if 25 <= day_of_year <= 28:
            temp -= 5

        t2m = temp + 273.15  # Convert to Kelvin

        # Humidity: high in morning, lower midday (as percentage)
        rh_base = 85 - 25 * np.sin((hour - 6) * np.pi / 12) if 6 <= hour <= 18 else 90
        rh = min(100, max(30, rh_base + np.random.normal(0, 10)))

        # Wind: predominantly NW in winter, calm at night
        np.random.seed(day_of_year * 10 + hour)
        base_dir = 315 + np.random.normal(0, 30)  # NW with variation

        # Some days have different patterns
        if day_of_year % 7 == 0:  # Western disturbance
            base_dir = 270 + np.random.normal(0, 20)  # W
        elif day_of_year % 5 == 0:
            base_dir = 45 + np.random.normal(0, 25)  # NE

        wind_dir = base_dir % 360

        # Wind speed: lower at night, higher midday
        wind_base = 1.5 + 2.5 * np.sin((hour - 6) * np.pi / 12) if 6 <= hour <= 18 else 1.0
        wind_speed = max(0.3, wind_base + np.random.normal(0, 0.8))

        # Calm during cold wave
        if 25 <= day_of_year <= 28:
            wind_speed *= 0.4

        # Convert wind to u10, v10 components (meteorological convention)
        wind_dir_rad = np.radians(wind_dir)
        u10 = -wind_speed * np.sin(wind_dir_rad)
        v10 = -wind_speed * np.cos(wind_dir_rad)

        # Boundary Layer Height
        if 8 <= hour <= 16:
            blh = 800 + 400 * np.sin((hour - 8) * np.pi / 8) + np.random.normal(0, 100)
        else:
            blh = 200 + np.random.normal(0, 50)

        # Very low during cold wave
        if 25 <= day_of_year <= 28:
            blh *= 0.5

        blh = max(50, blh)

        # Surface pressure (Pa)
        sp = (1015 + np.random.normal(0, 3)) * 100

        records.append({
            "time": ts.isoformat(),
            "lat": lat,
            "lon": lon,
            "u10": round(u10, 2),
            "v10": round(v10, 2),
            "wind_speed": round(wind_speed, 1),
            "wind_dir": round(wind_dir, 0),
            "blh": round(blh, 0),
            "t2m": round(t2m, 1),
            "rh": round(rh, 0),
            "sp": round(sp, 0),
        })

    df = pd.DataFrame(records)
    df.to_parquet(DATA_DIR / "met.parquet", index=False)
    print(f"Generated {len(df)} met records")
    return df


def generate_sources():
    """Generate source geodatabases."""

    # Roads (major arteries)
    roads = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"name": "Ring Road (Inner)", "type": "arterial", "traffic_index": 0.95, "length_km": 48},
             "geometry": {"type": "LineString", "coordinates": [[77.15, 28.58], [77.20, 28.55], [77.28, 28.58], [77.30, 28.65], [77.25, 28.70], [77.18, 28.68], [77.15, 28.58]]}},
            {"type": "Feature", "properties": {"name": "NH-48 (Delhi-Gurgaon)", "type": "highway", "traffic_index": 0.92, "length_km": 25},
             "geometry": {"type": "LineString", "coordinates": [[77.18, 28.58], [77.10, 28.52], [77.02, 28.45], [76.95, 28.40]]}},
            {"type": "Feature", "properties": {"name": "NH-24 (Delhi-Meerut)", "type": "highway", "traffic_index": 0.88, "length_km": 30},
             "geometry": {"type": "LineString", "coordinates": [[77.28, 28.63], [77.35, 28.65], [77.45, 28.68], [77.55, 28.70]]}},
            {"type": "Feature", "properties": {"name": "GT Road (Karnal)", "type": "highway", "traffic_index": 0.85, "length_km": 35},
             "geometry": {"type": "LineString", "coordinates": [[77.22, 28.72], [77.18, 28.80], [77.15, 28.88], [77.12, 28.95]]}},
            {"type": "Feature", "properties": {"name": "Mathura Road", "type": "arterial", "traffic_index": 0.82, "length_km": 20},
             "geometry": {"type": "LineString", "coordinates": [[77.25, 28.60], [77.28, 28.55], [77.30, 28.48], [77.32, 28.42]]}},
            {"type": "Feature", "properties": {"name": "Outer Ring Road", "type": "arterial", "traffic_index": 0.78, "length_km": 65},
             "geometry": {"type": "LineString", "coordinates": [[77.08, 28.60], [77.05, 28.68], [77.10, 28.78], [77.22, 28.82], [77.35, 28.78], [77.40, 28.65], [77.35, 28.55], [77.25, 28.48], [77.12, 28.50], [77.08, 28.60]]}},
            {"type": "Feature", "properties": {"name": "Yamuna Expressway", "type": "expressway", "traffic_index": 0.75, "length_km": 40},
             "geometry": {"type": "LineString", "coordinates": [[77.32, 28.55], [77.40, 28.48], [77.48, 28.42], [77.55, 28.35]]}},
            {"type": "Feature", "properties": {"name": "DND Flyway", "type": "expressway", "traffic_index": 0.90, "length_km": 9},
             "geometry": {"type": "LineString", "coordinates": [[77.25, 28.60], [77.32, 28.58], [77.36, 28.58]]}},
        ]
    }

    # Industries
    industries = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"name": "Okhla Industrial Area", "sector": "mixed", "emission_intensity": "high", "n_units": 450},
             "geometry": {"type": "Point", "coordinates": [77.271, 28.531]}},
            {"type": "Feature", "properties": {"name": "Mayapuri Industrial Area", "sector": "metal", "emission_intensity": "high", "n_units": 320},
             "geometry": {"type": "Point", "coordinates": [77.133, 28.627]}},
            {"type": "Feature", "properties": {"name": "Wazirpur Industrial Area", "sector": "steel", "emission_intensity": "high", "n_units": 280},
             "geometry": {"type": "Point", "coordinates": [77.168, 28.697]}},
            {"type": "Feature", "properties": {"name": "Bawana Industrial Area", "sector": "manufacturing", "emission_intensity": "medium", "n_units": 200},
             "geometry": {"type": "Point", "coordinates": [77.051, 28.798]}},
            {"type": "Feature", "properties": {"name": "Narela Industrial Area", "sector": "mixed", "emission_intensity": "medium", "n_units": 180},
             "geometry": {"type": "Point", "coordinates": [77.094, 28.853]}},
            {"type": "Feature", "properties": {"name": "Patparganj Industrial Area", "sector": "electronics", "emission_intensity": "low", "n_units": 150},
             "geometry": {"type": "Point", "coordinates": [77.288, 28.623]}},
            {"type": "Feature", "properties": {"name": "Noida Sector 63", "sector": "IT", "emission_intensity": "low", "n_units": 400},
             "geometry": {"type": "Point", "coordinates": [77.375, 28.627]}},
            {"type": "Feature", "properties": {"name": "Ghaziabad Industrial Area", "sector": "mixed", "emission_intensity": "high", "n_units": 350},
             "geometry": {"type": "Point", "coordinates": [77.454, 28.669]}},
            {"type": "Feature", "properties": {"name": "Faridabad Industrial Area", "sector": "automotive", "emission_intensity": "high", "n_units": 420},
             "geometry": {"type": "Point", "coordinates": [77.318, 28.408]}},
            {"type": "Feature", "properties": {"name": "IMT Manesar", "sector": "automotive", "emission_intensity": "medium", "n_units": 280},
             "geometry": {"type": "Point", "coordinates": [76.938, 28.358]}},
        ]
    }

    # Brick kilns (seasonal, active Oct-Mar)
    kilns = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"name": "Kiln Cluster - Narela", "n_kilns": 25, "status": "active", "technology": "fixed_chimney"},
             "geometry": {"type": "Point", "coordinates": [77.08, 28.88]}},
            {"type": "Feature", "properties": {"name": "Kiln Cluster - Bawana", "n_kilns": 18, "status": "active", "technology": "fixed_chimney"},
             "geometry": {"type": "Point", "coordinates": [77.02, 28.82]}},
            {"type": "Feature", "properties": {"name": "Kiln Cluster - Sonipat Border", "n_kilns": 30, "status": "active", "technology": "btk"},
             "geometry": {"type": "Point", "coordinates": [77.05, 28.92]}},
            {"type": "Feature", "properties": {"name": "Kiln Cluster - Greater Noida", "n_kilns": 22, "status": "active", "technology": "zigzag"},
             "geometry": {"type": "Point", "coordinates": [77.52, 28.45]}},
            {"type": "Feature", "properties": {"name": "Kiln Cluster - Ghaziabad East", "n_kilns": 15, "status": "active", "technology": "fixed_chimney"},
             "geometry": {"type": "Point", "coordinates": [77.52, 28.70]}},
            {"type": "Feature", "properties": {"name": "Kiln Cluster - Faridabad South", "n_kilns": 20, "status": "active", "technology": "btk"},
             "geometry": {"type": "Point", "coordinates": [77.35, 28.35]}},
            {"type": "Feature", "properties": {"name": "Kiln Cluster - Ballabgarh", "n_kilns": 28, "status": "active", "technology": "btk"},
             "geometry": {"type": "Point", "coordinates": [77.32, 28.32]}},
            {"type": "Feature", "properties": {"name": "Kiln Cluster - Jhajjar", "n_kilns": 35, "status": "active", "technology": "btk"},
             "geometry": {"type": "Point", "coordinates": [76.85, 28.58]}},
        ]
    }

    # Power plants (major thermal)
    power_plants = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature",
             "properties": {"name": "Dadri Thermal Power Station", "type": "coal", "capacity_mw": 1820, "operator": "NTPC",
                           "lat": 28.5547, "lon": 77.5542, "bbox": {"south": 28.5497, "north": 28.5597, "west": 77.5472, "east": 77.5612},
                           "detection_confidence": 0.95, "stack_height_m": 275, "emission_rate_tph": 180},
             "geometry": {"type": "Point", "coordinates": [77.5542, 28.5547]}},
            {"type": "Feature",
             "properties": {"name": "Badarpur Thermal Power Station", "type": "coal", "capacity_mw": 705, "operator": "NTPC",
                           "lat": 28.5089, "lon": 77.3033, "bbox": {"south": 28.5039, "north": 28.5139, "west": 77.2963, "east": 77.3103},
                           "detection_confidence": 0.92, "stack_height_m": 220, "emission_rate_tph": 85, "status": "decommissioned"},
             "geometry": {"type": "Point", "coordinates": [77.3033, 28.5089]}},
            {"type": "Feature",
             "properties": {"name": "Indira Gandhi Super Thermal Power Project", "type": "coal", "capacity_mw": 2100, "operator": "Aravali Power",
                           "lat": 28.2833, "lon": 76.3167, "bbox": {"south": 28.2733, "north": 28.2933, "west": 76.3017, "east": 76.3317},
                           "detection_confidence": 0.97, "stack_height_m": 275, "emission_rate_tph": 220},
             "geometry": {"type": "Point", "coordinates": [76.3167, 28.2833]}},
            {"type": "Feature",
             "properties": {"name": "Pragati Power Station (Gas)", "type": "gas", "capacity_mw": 1371, "operator": "Pragati Power Corp",
                           "lat": 28.6197, "lon": 77.2028, "bbox": {"south": 28.6157, "north": 28.6237, "west": 77.1968, "east": 77.2088},
                           "detection_confidence": 0.89, "stack_height_m": 60, "emission_rate_tph": 25},
             "geometry": {"type": "Point", "coordinates": [77.2028, 28.6197]}},
            {"type": "Feature",
             "properties": {"name": "Rajghat Power House", "type": "coal", "capacity_mw": 135, "operator": "IPGCL",
                           "lat": 28.6406, "lon": 77.2453, "bbox": {"south": 28.6376, "north": 28.6436, "west": 77.2413, "east": 77.2493},
                           "detection_confidence": 0.85, "stack_height_m": 150, "emission_rate_tph": 18, "status": "decommissioned"},
             "geometry": {"type": "Point", "coordinates": [77.2453, 28.6406]}},
            {"type": "Feature",
             "properties": {"name": "Faridabad Gas Power Station", "type": "gas", "capacity_mw": 432, "operator": "HPGCL",
                           "lat": 28.3844, "lon": 77.3178, "bbox": {"south": 28.3804, "north": 28.3884, "west": 77.3128, "east": 77.3228},
                           "detection_confidence": 0.91, "stack_height_m": 55, "emission_rate_tph": 12},
             "geometry": {"type": "Point", "coordinates": [77.3178, 28.3844]}},
            {"type": "Feature",
             "properties": {"name": "Aravali Power Station (Jhajjar)", "type": "coal", "capacity_mw": 1500, "operator": "Aravali Power",
                           "lat": 28.2608, "lon": 76.3056, "bbox": {"south": 28.2508, "north": 28.2708, "west": 76.2906, "east": 76.3206},
                           "detection_confidence": 0.94, "stack_height_m": 275, "emission_rate_tph": 160},
             "geometry": {"type": "Point", "coordinates": [76.3056, 28.2608]}},
        ]
    }

    # Construction sites
    construction = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"name": "Central Vista Project", "area_sqm": 300000, "dust_control": "partial"},
             "geometry": {"type": "Point", "coordinates": [77.2100, 28.6150]}},
            {"type": "Feature", "properties": {"name": "Dwarka Expressway Construction", "area_sqm": 500000, "dust_control": "minimal"},
             "geometry": {"type": "Point", "coordinates": [76.9800, 28.5800]}},
            {"type": "Feature", "properties": {"name": "Jewar Airport Site", "area_sqm": 1200000, "dust_control": "partial"},
             "geometry": {"type": "Point", "coordinates": [77.5800, 28.1800]}},
            {"type": "Feature", "properties": {"name": "Metro Phase 4 - Various", "area_sqm": 200000, "dust_control": "good"},
             "geometry": {"type": "Point", "coordinates": [77.2500, 28.6500]}},
        ]
    }

    # Waste burning hotspots
    waste_burning = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"name": "Ghazipur Landfill", "type": "landfill", "fires_per_month": 8},
             "geometry": {"type": "Point", "coordinates": [77.3267, 28.6200]}},
            {"type": "Feature", "properties": {"name": "Bhalswa Landfill", "type": "landfill", "fires_per_month": 6},
             "geometry": {"type": "Point", "coordinates": [77.1550, 28.7400]}},
            {"type": "Feature", "properties": {"name": "Okhla Landfill", "type": "landfill", "fires_per_month": 4},
             "geometry": {"type": "Point", "coordinates": [77.2680, 28.5150]}},
        ]
    }

    # Save all
    with open(DATA_DIR / "roads.geojson", "w") as f:
        json.dump(roads, f, indent=2)
    with open(DATA_DIR / "industry.geojson", "w") as f:
        json.dump(industries, f, indent=2)
    with open(DATA_DIR / "kilns.geojson", "w") as f:
        json.dump(kilns, f, indent=2)
    with open(DATA_DIR / "power_plants.geojson", "w") as f:
        json.dump(power_plants, f, indent=2)
    with open(DATA_DIR / "construction.geojson", "w") as f:
        json.dump(construction, f, indent=2)
    with open(DATA_DIR / "waste_burning.geojson", "w") as f:
        json.dump(waste_burning, f, indent=2)

    print("Generated source geodatabases")


if __name__ == "__main__":
    generate_aq_data()
    generate_met_data()
    generate_sources()
    print("Done!")

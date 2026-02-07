"""Source geodatabase queries: roads, industries, kilns."""

import json
import numpy as np
from pathlib import Path
from shapely.geometry import Point, shape
from shapely.ops import transform

DATA_DIR = Path(__file__).parent.parent / "data"

_roads = None
_industry = None
_kilns = None
_power_plants = None


def _load_geojson(name):
    with open(DATA_DIR / f"{name}.geojson") as f:
        return json.load(f)


def _load_all():
    global _roads, _industry, _kilns, _power_plants
    if _roads is None:
        _roads = _load_geojson("roads")
    if _industry is None:
        _industry = _load_geojson("industry")
    if _kilns is None:
        _kilns = _load_geojson("kilns")
    if _power_plants is None:
        _power_plants = _load_geojson("power_plants")


def _distance_km(lat1, lon1, lat2, lon2):
    """Approximate distance in km using equirectangular projection."""
    cos_lat = np.cos(np.radians((lat1 + lat2) / 2))
    dx = (lon2 - lon1) * 111 * cos_lat
    dy = (lat2 - lat1) * 111
    return np.sqrt(dx**2 + dy**2)


def _point_to_line_distance_km(lat, lon, coords):
    """Approximate min distance from point to a line (list of [lon, lat] coords)."""
    min_dist = float("inf")
    for c in coords:
        d = _distance_km(lat, lon, c[1], c[0])
        if d < min_dist:
            min_dist = d
    return min_dist


def get_roads(lat: float, lon: float, radius_km: float) -> list[dict]:
    """Get roads within radius_km of point."""
    _load_all()
    results = []
    for feat in _roads["features"]:
        coords = feat["geometry"]["coordinates"]
        dist = _point_to_line_distance_km(lat, lon, coords)
        if dist <= radius_km:
            props = feat["properties"].copy()
            props["distance_km"] = round(dist, 2)
            # Approximate length within radius (simplified)
            seg_len = 0
            for i in range(len(coords) - 1):
                seg_len += _distance_km(coords[i][1], coords[i][0], coords[i+1][1], coords[i+1][0])
            props["approx_length_km"] = round(seg_len, 2)
            results.append(props)
    return sorted(results, key=lambda x: x["distance_km"])


def get_industries(lat: float, lon: float, radius_km: float) -> list[dict]:
    """Get industrial areas within radius_km of point."""
    _load_all()
    results = []
    for feat in _industry["features"]:
        coords = feat["geometry"]["coordinates"]
        dist = _distance_km(lat, lon, coords[1], coords[0])
        if dist <= radius_km:
            props = feat["properties"].copy()
            props["distance_km"] = round(dist, 2)
            props["lat"] = coords[1]
            props["lon"] = coords[0]
            results.append(props)
    return sorted(results, key=lambda x: x["distance_km"])


def get_kilns(lat: float, lon: float, radius_km: float) -> list[dict]:
    """Get brick kilns within radius_km of point."""
    _load_all()
    results = []
    for feat in _kilns["features"]:
        coords = feat["geometry"]["coordinates"]
        dist = _distance_km(lat, lon, coords[1], coords[0])
        if dist <= radius_km:
            props = feat["properties"].copy()
            props["distance_km"] = round(dist, 2)
            props["lat"] = coords[1]
            props["lon"] = coords[0]
            results.append(props)
    return sorted(results, key=lambda x: x["distance_km"])


def get_power_plants(lat: float, lon: float, radius_km: float) -> list[dict]:
    """Get power plants within radius_km of point, with bounding boxes."""
    _load_all()
    results = []
    for feat in _power_plants["features"]:
        props = feat["properties"]
        center_lat = props["lat"]
        center_lon = props["lon"]
        dist = _distance_km(lat, lon, center_lat, center_lon)
        if dist <= radius_km:
            result = props.copy()
            result["distance_km"] = round(dist, 2)
            # Include bounding box for satellite overlay
            result["bbox"] = props.get("bbox", {})
            results.append(result)
    return sorted(results, key=lambda x: x["distance_km"])


def get_all_sources(lat: float, lon: float, radius_km: float) -> dict:
    """Get all sources within radius with summary counts."""
    roads = get_roads(lat, lon, radius_km)
    industries = get_industries(lat, lon, radius_km)
    kilns = get_kilns(lat, lon, radius_km)
    power_plants = get_power_plants(lat, lon, radius_km)

    total_road_km = sum(r.get("approx_length_km", 0) for r in roads)
    high_traffic_roads = [r for r in roads if r.get("traffic_index", 0) >= 0.8]

    return {
        "roads": roads,
        "industries": industries,
        "kilns": kilns,
        "power_plants": power_plants,
        "summary": {
            "n_roads": len(roads),
            "total_road_km": round(total_road_km, 1),
            "n_high_traffic_roads": len(high_traffic_roads),
            "n_industries": len(industries),
            "n_high_emission_industries": len([i for i in industries if i.get("emission_intensity") == "high"]),
            "n_kilns": len(kilns),
            "n_active_kilns": len([k for k in kilns if k.get("status") == "active"]),
            "n_power_plants": len(power_plants),
            "total_capacity_mw": sum(p.get("capacity_mw", 0) for p in power_plants),
        },
    }


def get_sources_geojson(lat: float, lon: float, radius_km: float) -> dict:
    """Return all source features within radius as GeoJSON for map display."""
    _load_all()
    features = []

    for feat in _roads["features"]:
        coords = feat["geometry"]["coordinates"]
        dist = _point_to_line_distance_km(lat, lon, coords)
        if dist <= radius_km:
            f = {**feat, "properties": {**feat["properties"], "source_type": "road"}}
            features.append(f)

    for feat in _industry["features"]:
        coords = feat["geometry"]["coordinates"]
        dist = _distance_km(lat, lon, coords[1], coords[0])
        if dist <= radius_km:
            f = {**feat, "properties": {**feat["properties"], "source_type": "industry"}}
            features.append(f)

    for feat in _kilns["features"]:
        coords = feat["geometry"]["coordinates"]
        dist = _distance_km(lat, lon, coords[1], coords[0])
        if dist <= radius_km:
            f = {**feat, "properties": {**feat["properties"], "source_type": "kiln"}}
            features.append(f)

    return {"type": "FeatureCollection", "features": features}

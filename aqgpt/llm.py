"""Gemini LLM wrapper with tool-calling for AQ analysis."""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from google import genai

from aqgpt.tools import aq, met, sources, attribution, satellite

SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "system.txt").read_text()
load_dotenv()

def _get_client():
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def _call_tool(func, args: dict, name: str) -> tuple[any, dict]:
    """Call a tool function and return (result, trace_entry)."""
    t0 = time.time()
    result = func(**args)
    elapsed = round(time.time() - t0, 3)
    # Summarize result size
    if hasattr(result, '__len__'):
        size = len(result)
    elif isinstance(result, dict):
        size = len(result)
    else:
        size = 1
    trace = {
        "function": name,
        "args": {k: str(v)[:80] for k, v in args.items()},
        "time_ms": int(elapsed * 1000),
        "result_size": size,
    }
    return result, trace


def build_context(lat: float, lon: float, radius_km: float, pollutant: str,
                  t0: str, t1: str, viz_type: str = "conditions") -> tuple[dict, list[dict], dict]:
    """
    Gather tool outputs based on question type.

    viz_type determines which tools are called:
    - conditions: AQ summary, met basics
    - attribution: AQ + sources + attribution
    - spatial: AQ stations + sources
    - wind: Met data + sources
    - health: AQ summary only
    - why_bad: AQ + met + attribution
    - intervention: AQ + sources + attribution
    - trends: AQ timeseries
    - satellite: Minimal (satellite data loaded separately)
    - power_plants: Sources only

    Returns: (context, tool_calls_trace, confidence)
    """
    tool_calls = []
    context = {
        "location": {"lat": lat, "lon": lon, "radius_km": radius_km},
        "time_range": {"start": t0, "end": t1},
        "pollutant": pollutant,
    }

    # Define which tools each viz_type needs
    needs_aq_summary = viz_type in ["conditions", "attribution", "spatial", "health", "why_bad", "intervention", "trends"]
    needs_aq_ts = viz_type in ["conditions", "trends", "why_bad", "intervention"]
    needs_stations = viz_type in ["conditions", "spatial"]
    needs_met = viz_type in ["conditions", "wind", "why_bad", "attribution", "intervention"]
    needs_sources = viz_type in ["attribution", "spatial", "wind", "power_plants", "intervention", "why_bad"]
    needs_attribution = viz_type in ["attribution", "why_bad", "intervention"]
    needs_satellite = viz_type in ["satellite"]

    # AQ data
    aq_summary = None
    aq_ts = None
    stations = None

    if needs_aq_summary:
        aq_summary, tc = _call_tool(
            aq.get_aq_summary,
            dict(lat=lat, lon=lon, radius_km=radius_km, pollutant=pollutant, t0=t0, t1=t1),
            "aq.get_aq_summary"
        )
        tool_calls.append(tc)
        context["aq_summary"] = aq_summary.to_dict(orient="records") if not aq_summary.empty else []

    if needs_aq_ts:
        aq_ts, tc = _call_tool(
            aq.get_aq_timeseries,
            dict(lat=lat, lon=lon, radius_km=radius_km, pollutant=pollutant, t0=t0, t1=t1),
            "aq.get_aq_timeseries"
        )
        tool_calls.append(tc)
        context["aq_timeseries_last_5"] = aq_ts.tail(5).to_dict(orient="records") if not aq_ts.empty else []

    if needs_stations:
        stations, tc = _call_tool(
            aq.get_stations,
            dict(lat=lat, lon=lon, radius_km=radius_km),
            "aq.get_stations"
        )
        tool_calls.append(tc)
        context["stations_found"] = len(stations)

    # Meteorology
    wind = {}
    blh = {}
    conditions = {}

    if needs_met:
        wind, tc = _call_tool(met.dominant_wind, dict(t0=t0, t1=t1), "met.dominant_wind")
        tool_calls.append(tc)

        blh, tc = _call_tool(met.get_blh_summary, dict(t0=t0, t1=t1), "met.get_blh_summary")
        tool_calls.append(tc)

        conditions, tc = _call_tool(met.get_conditions_summary, dict(t0=t0, t1=t1), "met.get_conditions_summary")
        tool_calls.append(tc)
        context["meteorology"] = conditions

    # Sources
    all_sources = {"summary": {}, "roads": [], "industries": [], "kilns": [], "power_plants": []}

    if needs_sources:
        src_radius = max(radius_km, 80) if viz_type == "power_plants" else radius_km
        all_sources, tc = _call_tool(
            sources.get_all_sources,
            dict(lat=lat, lon=lon, radius_km=src_radius),
            "sources.get_all_sources"
        )
        tool_calls.append(tc)
        context["sources"] = {
            "summary": all_sources["summary"],
            "roads": all_sources["roads"][:5],
            "industries": all_sources["industries"][:5],
            "kilns": all_sources["kilns"][:5],
            "power_plants": all_sources.get("power_plants", [])[:5],
        }

    # Attribution
    attr = {}
    if needs_attribution:
        mean_level = 0
        if aq_summary is not None and not aq_summary.empty:
            mean_level = aq_summary[pollutant if pollutant in aq_summary.columns else "mean"].mean()

        t1_dt = datetime.fromisoformat(t1) if isinstance(t1, str) else t1
        hour = t1_dt.hour
        month = t1_dt.month
        is_winter = month in (10, 11, 12, 1, 2, 3)

        attr, tc = _call_tool(
            attribution.rank_sources,
            dict(sources_summary=all_sources["summary"], wind=wind, aq_level=mean_level, hour=hour, is_winter=is_winter),
            "attribution.rank_sources"
        )
        tool_calls.append(tc)

        attr_explanation = attribution.explain_attribution(attr, wind, mean_level, blh)
        context["attribution"] = attr
        context["attribution_explanation"] = attr_explanation

    # Satellite data
    if needs_satellite:
        tropomi, tc = _call_tool(
            satellite.get_tropomi_no2,
            dict(lat=lat, lon=lon, radius_km=radius_km, t0=t0, t1=t1),
            "satellite.get_tropomi_no2"
        )
        tool_calls.append(tc)
        context["tropomi_no2"] = tropomi["summary"]

        aod, tc = _call_tool(
            satellite.get_modis_aod,
            dict(lat=lat, lon=lon, radius_km=radius_km, t0=t0, t1=t1),
            "satellite.get_modis_aod"
        )
        tool_calls.append(tc)
        context["modis_aod"] = aod["summary"]

        fires, tc = _call_tool(
            satellite.get_viirs_fires,
            dict(lat=lat, lon=lon, radius_km=max(radius_km, 150), t0=t0, t1=t1),
            "satellite.get_viirs_fires"
        )
        tool_calls.append(tc)
        context["viirs_fires"] = fires["summary"]

    # Compute overall confidence
    confidence = _compute_confidence(context, attr)

    return context, tool_calls, confidence


def _compute_confidence(context: dict, attr: dict) -> dict:
    """Assess confidence based on data availability and attribution spread."""
    n_stations = context.get("stations_found", 0)
    has_met = bool(context.get("meteorology", {}).get("wind"))
    sources_data = context.get("sources", {}).get("summary", {})
    n_sources = sum([
        sources_data.get("n_roads", 0),
        sources_data.get("n_industries", 0),
        sources_data.get("n_kilns", 0),
    ])

    # Station coverage
    if n_stations >= 5:
        station_conf = "high"
    elif n_stations >= 2:
        station_conf = "moderate"
    elif n_stations >= 1:
        station_conf = "low"
    else:
        station_conf = "none"

    # Attribution confidence: based on how spread-out the scores are
    if attr:
        contributions = [v["contribution"] for v in attr.values()]
        top = max(contributions)
        # If top source is >50%, more confident in ranking
        if top > 0.4:
            attr_conf = "moderate"
        else:
            attr_conf = "low"
    else:
        attr_conf = "none"

    # Overall
    scores = {"high": 3, "moderate": 2, "low": 1, "none": 0}
    components = {
        "station_coverage": station_conf,
        "meteorology": "high" if has_met else "none",
        "source_data": "high" if n_sources > 5 else "moderate" if n_sources > 0 else "none",
        "attribution": attr_conf,
    }
    avg_score = sum(scores[v] for v in components.values()) / len(components)
    if avg_score >= 2.5:
        overall = "high"
    elif avg_score >= 1.5:
        overall = "moderate"
    elif avg_score >= 0.5:
        overall = "low"
    else:
        overall = "insufficient data"

    return {"overall": overall, "components": components}


def query(user_query: str, lat: float, lon: float, radius_km: float,
          pollutant: str, t0: str, t1: str, viz_type: str = "conditions") -> tuple[str, list[dict], dict]:
    """
    Run a user query through the LLM with tool context.

    Returns: (answer_text, tool_calls_trace, confidence)
    """
    context, tool_calls, confidence = build_context(lat, lon, radius_km, pollutant, t0, t1, viz_type)

    prompt = f"""{SYSTEM_PROMPT}

## Tool outputs (evidence)

```json
{json.dumps(context, indent=2, default=str)}
```

## User query

{user_query}

Respond using only the evidence above. If the evidence is insufficient, say so.
"""

    client = _get_client()
    if client is None:
        return _fallback_response(context, user_query), tool_calls, confidence

    t_start = time.time()
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        llm_time = int((time.time() - t_start) * 1000)
        tool_calls.append({
            "function": "gemini-2.5-flash",
            "args": {"prompt_length": f"{len(prompt)} chars"},
            "time_ms": llm_time,
            "result_size": len(response.text),
        })
        return response.text, tool_calls, confidence
    except Exception as e:
        fallback = _fallback_response(context, user_query)
        return f"LLM error: {e}\n\n{fallback}", tool_calls, confidence


def _fallback_response(context: dict, user_query: str) -> str:
    """Generate a structured response without LLM (template-based)."""
    lines = []
    lines.append("## Air Quality Analysis\n")
    lines.append(f"**Location:** ({context['location']['lat']}, {context['location']['lon']}), "
                 f"radius {context['location']['radius_km']} km")
    lines.append(f"**Period:** {context['time_range']['start']} to {context['time_range']['end']}")
    lines.append(f"**Pollutant:** {context['pollutant']}")
    lines.append(f"**Stations found:** {context['stations_found']}\n")

    if context["aq_summary"]:
        lines.append("### Station-wise summary\n")
        lines.append("| Station | Mean | Max | Min |")
        lines.append("|---------|------|-----|-----|")
        for row in context["aq_summary"]:
            lines.append(f"| {row.get('station_name', '?')} | {row.get('mean', '?')} | {row.get('max', '?')} | {row.get('min', '?')} |")
        lines.append("")

    met_info = context.get("meteorology", {})
    wind = met_info.get("wind", {})
    lines.append("### Meteorology\n")
    lines.append(f"- Wind: {wind.get('direction_label', '?')} at {wind.get('speed', '?')} m/s")
    lines.append(f"- Stagnation risk: {met_info.get('stagnation_risk', '?')}")
    blh = met_info.get("blh", {})
    if blh:
        lines.append(f"- BLH: mean {blh.get('mean_blh_m', '?')}m, low-BLH hours: {blh.get('low_blh_hours', '?')}/{blh.get('total_hours', '?')}")
    lines.append("")

    lines.append("### Source Attribution\n")
    lines.append(context.get("attribution_explanation", "No attribution available."))
    lines.append("")

    src = context.get("sources", {}).get("summary", {})
    lines.append("### Nearby Sources\n")
    lines.append(f"- Roads: {src.get('n_roads', 0)} ({src.get('total_road_km', 0)} km total)")
    lines.append(f"- Industrial areas: {src.get('n_industries', 0)} ({src.get('n_high_emission_industries', 0)} high-emission)")
    lines.append(f"- Brick kilns: {src.get('n_kilns', 0)} ({src.get('n_active_kilns', 0)} active)")

    lines.append("\n---\n*Set GEMINI_API_KEY for LLM-powered analysis.*")

    return "\n".join(lines)
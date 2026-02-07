"""Simple heuristic source attribution (v1 = honest heuristics, no ML)."""

import numpy as np


def rank_sources(sources_summary: dict, wind: dict, aq_level: float,
                 hour: int | None = None, is_winter: bool = True) -> dict:
    """
    Rank pollution sources using heuristics.

    Returns dict with source names -> score (0-1) and confidence ranges.
    No ML. Honest about uncertainty.
    """
    scores = {}

    # Traffic: based on road density and traffic index
    road_score = min(1.0, sources_summary.get("total_road_km", 0) / 30)
    high_traffic_boost = sources_summary.get("n_high_traffic_roads", 0) * 0.1
    # Rush hour boost
    if hour is not None and hour in (7, 8, 9, 17, 18, 19, 20):
        road_score *= 1.3
    scores["traffic"] = min(1.0, road_score + high_traffic_boost)

    # Industry: based on count and emission intensity
    n_ind = sources_summary.get("n_industries", 0)
    n_high = sources_summary.get("n_high_emission_industries", 0)
    scores["industry"] = min(1.0, n_ind * 0.1 + n_high * 0.15)

    # Brick kilns: seasonal (winter active)
    n_kilns = sources_summary.get("n_active_kilns", 0)
    kiln_score = n_kilns * 0.12 if is_winter else n_kilns * 0.03
    scores["brick_kilns"] = min(1.0, kiln_score)

    # Road dust: proportional to roads, boosted by dry/low-wind
    dust_score = road_score * 0.6
    if wind.get("speed", 0) > 4:
        dust_score *= 1.3  # wind-blown dust
    scores["road_dust"] = min(1.0, dust_score)

    # Biomass / residential: winter heating boost
    if is_winter:
        scores["residential_biomass"] = 0.25
    else:
        scores["residential_biomass"] = 0.05

    # Normalize to sum to 1
    total = sum(scores.values())
    if total > 0:
        scores = {k: round(v / total, 3) for k, v in scores.items()}

    # Add confidence ranges (wider = less certain)
    result = {}
    for src, score in sorted(scores.items(), key=lambda x: -x[1]):
        # Uncertainty is +-30% of score, minimum 0.02
        margin = max(0.02, score * 0.3)
        result[src] = {
            "contribution": score,
            "range_low": round(max(0, score - margin), 3),
            "range_high": round(min(1, score + margin), 3),
            "confidence": "low" if score < 0.1 else "moderate" if score < 0.3 else "moderate-high",
        }

    return result


def explain_attribution(attribution: dict, wind: dict, aq_level: float, blh: dict | None = None) -> str:
    """Generate a human-readable explanation of attribution results."""
    lines = []

    # Sort by contribution
    ranked = sorted(attribution.items(), key=lambda x: -x[1]["contribution"])
    top = ranked[0]

    lines.append(f"**Top contributor: {top[0].replace('_', ' ').title()}** "
                 f"(estimated {top[1]['contribution']*100:.0f}%, "
                 f"range {top[1]['range_low']*100:.0f}-{top[1]['range_high']*100:.0f}%)")

    lines.append("\n**All sources (ranked):**")
    for name, info in ranked:
        pct = info["contribution"] * 100
        lo = info["range_low"] * 100
        hi = info["range_high"] * 100
        lines.append(f"- {name.replace('_', ' ').title()}: {pct:.0f}% ({lo:.0f}-{hi:.0f}%), confidence: {info['confidence']}")

    # Meteorological context
    lines.append(f"\n**Wind:** {wind.get('direction_label', '?')} at {wind.get('speed', 0):.1f} m/s")
    if blh:
        lines.append(f"**Boundary layer:** mean {blh.get('mean_blh_m', '?')}m, "
                     f"low-BLH hours: {blh.get('low_blh_hours', '?')}/{blh.get('total_hours', '?')}")
        if blh.get("mean_blh_m", 1000) < 500:
            lines.append("*Low boundary layer trapping pollutants near surface.*")

    if wind.get("speed", 0) < 1.5:
        lines.append("*Calm winds limiting dispersion.*")

    lines.append("\n*Note: These are heuristic estimates, not chemical transport model outputs. "
                 "Actual contributions may differ.*")

    return "\n".join(lines)

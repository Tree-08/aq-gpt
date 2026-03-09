"""AQ-GPT: Air Quality Analysis Assistant — Streamlit UI."""

from datetime import datetime, timedelta
import folium
from folium.plugins import HeatMap
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.interpolate import griddata
import streamlit as st
from streamlit_folium import st_folium

from aqgpt.tools import aq, met, sources, attribution, satellite
from aqgpt import llm

st.set_page_config(page_title="AQ-GPT Delhi-NCR", layout="wide", initial_sidebar_state="expanded")

# ── CSS ──────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Main layout */
    .block-container { padding: 1.5rem 2.5rem; max-width: 1200px; }

    /* Sidebar dark theme */
    section[data-testid="stSidebar"] {
        width: 340px !important;
        background-color: #0f172a !important;
    }
    section[data-testid="stSidebar"] > div {
        padding: 1rem 1.2rem;
        background-color: #0f172a !important;
    }

    /* Sidebar text */
    section[data-testid="stSidebar"] h4 {
        color: #e2e8f0 !important;
        font-size: 0.9rem !important;
        font-weight: 600 !important;
        margin-bottom: 10px !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #1e293b !important;
        margin: 16px 0 !important;
    }

    /* Expanders in sidebar */
    section[data-testid="stSidebar"] [data-testid="stExpander"] {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        margin-bottom: 8px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        padding: 10px 12px !important;
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
        color: #60a5fa !important;
    }

    /* Buttons inside expanders */
    section[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stVerticalBlock"] button {
        font-size: 0.78rem !important;
        text-align: left !important;
        padding: 8px 12px !important;
        margin: 3px 0 !important;
        border-radius: 6px !important;
        background: #0f172a !important;
        border: 1px solid #334155 !important;
        color: #94a3b8 !important;
        width: 100% !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stVerticalBlock"] button:hover {
        background: #1e3a5f !important;
        border-color: #60a5fa !important;
        color: #e2e8f0 !important;
    }

    /* Primary button (Ask) */
    section[data-testid="stSidebar"] button[kind="primary"] {
        background: #3b82f6 !important;
        border: none !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] button[kind="primary"]:hover {
        background: #2563eb !important;
    }

    /* Input fields in sidebar */
    section[data-testid="stSidebar"] input {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] input:focus {
        border-color: #60a5fa !important;
    }

    /* AQI card */
    .aqi-card {
        border-radius: 16px; padding: 24px; margin: 12px 0;
        background: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155; box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    .aqi-value { font-size: 4rem; font-weight: 800; line-height: 1; letter-spacing: -2px; }
    .aqi-good { color: #22c55e; }
    .aqi-satisfactory { color: #84cc16; }
    .aqi-moderate { color: #eab308; }
    .aqi-poor { color: #f97316; }
    .aqi-verypoor { color: #ef4444; }
    .aqi-severe { color: #b91c1c; }

    /* Health cards */
    .health-card {
        border-radius: 12px; padding: 20px; margin: 10px 0;
        border-left: 5px solid;
    }
    .health-safe { background: linear-gradient(90deg, #052e16 0%, #0f172a 100%); border-color: #22c55e; }
    .health-caution { background: linear-gradient(90deg, #422006 0%, #0f172a 100%); border-color: #f59e0b; }
    .health-warning { background: linear-gradient(90deg, #450a0a 0%, #0f172a 100%); border-color: #ef4444; }

    /* Data source badges */
    .data-badge {
        display: inline-flex; align-items: center; gap: 6px;
        padding: 4px 10px; border-radius: 6px; font-size: 0.7rem;
        font-weight: 500; margin: 3px;
    }
    .badge-ground { background: #1e3a5f; color: #60a5fa; }
    .badge-satellite { background: #3f1f5c; color: #c084fc; }
    .badge-met { background: #1f3d2f; color: #4ade80; }

    /* Event badges */
    .event-badge {
        display: inline-block; padding: 3px 10px; border-radius: 4px;
        font-size: 0.72rem; font-weight: 600; margin: 3px;
    }
    .event-stubble { background: #713f12; color: #fcd34d; }
    .event-fireworks { background: #581c87; color: #d8b4fe; }
    .event-coldwave { background: #164e63; color: #67e8f9; }

    /* Evidence table */
    .trace-tbl { font-size: 0.72rem; width: 100%; border-collapse: collapse; }
    .trace-tbl th { color: #64748b; padding: 6px 8px; text-align: left; font-weight: 500; border-bottom: 1px solid #334155; }
    .trace-tbl td { padding: 4px 8px; font-family: 'SF Mono', monospace; font-size: 0.7rem; border-bottom: 1px solid #1e293b; }

    /* Section headers */
    .section-header {
        font-size: 0.75rem; color: #64748b; text-transform: uppercase;
        letter-spacing: 0.08em; font-weight: 600; margin: 20px 0 12px 0;
        display: flex; align-items: center; gap: 8px;
    }
    .section-header::after {
        content: ''; flex: 1; height: 1px; background: #1e293b;
    }

    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Tile layers ──────────────────────────────────────────────────────────────

TILES = {
    "Satellite (Esri)": {"tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", "attr": "Esri"},
    "Satellite (Google)": {"tiles": "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}", "attr": "Google"},
    "OpenStreetMap": {"tiles": "https://tile.openstreetmap.org/{z}/{x}/{y}.png", "attr": "OSM"},
    "CartoDB Dark": {"tiles": "https://cartodb-basemaps-a.global.ssl.fastly.net/dark_all/{z}/{x}/{y}.png", "attr": "CartoDB"},
}

# ── Helper functions ─────────────────────────────────────────────────────────

def get_aqi_category(pm25):
    """India NAAQS PM2.5 categories."""
    if pm25 <= 30: return "Good", "aqi-good"
    if pm25 <= 60: return "Satisfactory", "aqi-satisfactory"
    if pm25 <= 90: return "Moderate", "aqi-moderate"
    if pm25 <= 120: return "Poor", "aqi-poor"
    if pm25 <= 250: return "Very Poor", "aqi-verypoor"
    return "Severe", "aqi-severe"


def detect_events(t0, t1):
    """Detect special events in the time range."""
    events = []
    t0_dt = datetime.fromisoformat(t0)
    t1_dt = datetime.fromisoformat(t1)

    # Check for stubble burning season (Oct 15 - Nov 30)
    for dt in pd.date_range(t0_dt, t1_dt, freq='D'):
        doy = dt.timetuple().tm_yday
        if 15 <= doy <= 20:  # Jan 15-20 stubble event in mock data
            events.append(("Stubble Burning Episode", "event-stubble", "High biomass burning detected from Punjab/Haryana"))
            break

    # Check for cold wave (Jan 25-28)
    for dt in pd.date_range(t0_dt, t1_dt, freq='D'):
        doy = dt.timetuple().tm_yday
        if 25 <= doy <= 28:
            events.append(("Cold Wave", "event-coldwave", "Temperature inversion trapping pollutants"))
            break

    # Check for Republic Day
    for dt in pd.date_range(t0_dt, t1_dt, freq='D'):
        if dt.month == 1 and dt.day == 26:
            events.append(("Republic Day Fireworks", "event-fireworks", "Fireworks emissions detected"))
            break

    return events


# ── Specialized Visualizations ───────────────────────────────────────────────

def render_current_conditions(lat, lon, radius_km, pollutant, t0, t1):
    """Rich current conditions view with AQI card, trend, comparison."""
    aq_summary = aq.get_aq_summary(lat, lon, radius_km, pollutant, t0, t1)
    
    # 1. Clean the data immediately
    if not aq_summary.empty:
        # Filter out NaNs and Zeros (offline sensors)
        aq_summary = aq_summary.dropna(subset=["mean"])
        aq_summary = aq_summary[aq_summary["mean"] > 0]

    # 2. Check if we have ANY data at all for the UI cards
    if aq_summary.empty:
        st.warning("No data available for this location and time range.")
        return

    # 3. Inform about heatmap limitations ONLY if relevant (e.g., in spatial views)
    # In this specific function, we don't render a heatmap, so you might not 
    # even need this check here. But if you keep it:
    if len(aq_summary) < 3:
        st.info("Note: Limited number of active stations detected.")
    
    aq_ts = aq.get_aq_timeseries(lat, lon, radius_km, pollutant, t0, t1)
    wind = met.dominant_wind(t0, t1)
    blh = met.get_blh_summary(t0, t1)
    events = detect_events(t0, t1)

    if aq_summary.empty:
        st.warning("No data available for this location and time range.")
        return

    current_mean = aq_summary["mean"].mean()
    current_max = aq_summary["max"].max()
    category, css_class = get_aqi_category(current_mean)

    # AQI Card
    col1, col2, col3 = st.columns([1.2, 1, 1])

    with col1:
        st.markdown(f"""
        <div class="aqi-card">
            <div style="font-size: 0.8rem; color: #94a3b8; margin-bottom: 8px;">Current {pollutant} Level</div>
            <div class="aqi-value {css_class}">{current_mean:.0f}</div>
            <div style="font-size: 1rem; color: #e2e8f0; margin-top: 4px;">µg/m³</div>
            <div style="margin-top: 12px; padding: 8px 0; border-top: 1px solid #334155;">
                <span style="font-size: 1.1rem; font-weight: 600;" class="{css_class}">{category}</span>
                <span style="color: #64748b; font-size: 0.85rem;"> · Peak: {current_max:.0f}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("**Conditions**")
        st.markdown(f"🌬️ Wind: **{wind.get('direction_label', '?')}** @ {wind.get('speed', 0):.1f} m/s")
        st.markdown(f"📊 BLH: **{blh.get('mean_blh_m', '?')}** m")
        stag = blh.get('stagnation_risk', 'unknown')
        stag_icon = "🔴" if stag == "high" else "🟡" if stag == "moderate" else "🟢"
        st.markdown(f"{stag_icon} Stagnation: **{stag}**")

        if events:
            st.markdown("**Active Events**")
            for name, cls, _ in events:
                st.markdown(f'<span class="event-badge {cls}">{name}</span>', unsafe_allow_html=True)

    with col3:
        # Yesterday comparison (if we have enough data)
        if not aq_ts.empty and len(aq_ts) >= 48:
            aq_ts["time"] = pd.to_datetime(aq_ts["time"])
            last_24h = aq_ts[aq_ts["time"] >= aq_ts["time"].max() - timedelta(hours=24)]
            prev_24h = aq_ts[(aq_ts["time"] >= aq_ts["time"].max() - timedelta(hours=48)) &
                            (aq_ts["time"] < aq_ts["time"].max() - timedelta(hours=24))]

            if not prev_24h.empty:
                today_avg = last_24h[pollutant].mean()
                yesterday_avg = prev_24h[pollutant].mean()
                delta = today_avg - yesterday_avg
                delta_pct = (delta / yesterday_avg * 100) if yesterday_avg > 0 else 0

                st.metric(
                    "vs Yesterday",
                    f"{today_avg:.0f}",
                    f"{delta:+.0f} ({delta_pct:+.0f}%)",
                    delta_color="inverse"
                )

    # Sparkline trend
    if not aq_ts.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=aq_ts["time"], y=aq_ts[pollutant],
            mode="lines", fill="tozeroy",
            line=dict(color="#60a5fa", width=2),
            fillcolor="rgba(96,165,250,0.15)",
        ))

        # AQI threshold lines
        for thresh, color, label in [(60, "#84cc16", "Satisfactory"), (120, "#f97316", "Poor"), (250, "#ef4444", "V.Poor")]:
            fig.add_hline(y=thresh, line_dash="dot", line_color=color, opacity=0.5,
                         annotation_text=label, annotation_position="right")

        fig.update_layout(
            height=200, margin=dict(l=0, r=0, t=10, b=0),
            xaxis=dict(showgrid=False, showticklabels=True),
            yaxis=dict(showgrid=True, gridcolor="#1e293b", title=f"{pollutant} (µg/m³)"),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8", size=10),
        )
        st.plotly_chart(fig, use_container_width=True)


def render_source_attribution(lat, lon, radius_km, pollutant, t0, t1):
    """Detailed source attribution with Sankey-style visualization."""
    aq_ts = aq.get_aq_timeseries(lat, lon, radius_km, pollutant, t0, t1)
    wind = met.dominant_wind(t0, t1)
    all_src = sources.get_all_sources(lat, lon, radius_km)

    mean_level = aq_ts[pollutant].mean() if not aq_ts.empty else 0
    t1_dt = datetime.fromisoformat(t1)
    attr = attribution.rank_sources(
        all_src["summary"], wind, mean_level,
        hour=t1_dt.hour, is_winter=t1_dt.month in (10, 11, 12, 1, 2, 3)
    )

    if not attr:
        st.warning("Insufficient data for attribution.")
        return

    # Prepare data
    attr_df = pd.DataFrame([
        {"Source": k.replace("_", " ").title(),
         "Contribution": v["contribution"],
         "Low": v["range_low"],
         "High": v["range_high"],
         "Estimated µg/m³": v["contribution"] * mean_level}
        for k, v in attr.items()
    ]).sort_values("Contribution", ascending=False)

    col1, col2 = st.columns([1.5, 1])

    with col1:
        # Waterfall-style bar chart
        colors = {"Traffic": "#3b82f6", "Industry": "#8b5cf6", "Dust": "#f59e0b",
                  "Power Plants": "#ef4444", "Biomass": "#10b981", "Residential": "#ec4899"}

        fig = go.Figure()

        for i, row in attr_df.iterrows():
            color = colors.get(row["Source"], "#64748b")
            fig.add_trace(go.Bar(
                x=[row["Contribution"]],
                y=[row["Source"]],
                orientation="h",
                marker_color=color,
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=[row["High"] - row["Contribution"]],
                    arrayminus=[row["Contribution"] - row["Low"]],
                    color="#475569", thickness=2,
                ),
                text=f"{row['Contribution']:.0%}",
                textposition="outside",
                hovertemplate=f"{row['Source']}: {row['Contribution']:.1%} ({row['Estimated µg/m³']:.0f} µg/m³)<extra></extra>",
                showlegend=False,
            ))

        fig.update_layout(
            height=300, margin=dict(l=0, r=60, t=20, b=20),
            xaxis=dict(tickformat=".0%", range=[0, max(attr_df["High"].max() * 1.1, 0.5)],
                      gridcolor="#1e293b", title="Contribution"),
            yaxis=dict(autorange="reversed"),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8"),
            barmode="overlay",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**Breakdown**")
        total_ug = mean_level
        for _, row in attr_df.iterrows():
            contrib_ug = row["Contribution"] * total_ug
            st.markdown(f"""
            <div style="margin: 8px 0; padding: 8px; background: #1e293b; border-radius: 6px;">
                <div style="font-weight: 600; color: #e2e8f0;">{row['Source']}</div>
                <div style="font-size: 0.85rem; color: #94a3b8;">
                    {row['Contribution']:.0%} ({row['Low']:.0%}-{row['High']:.0%})
                    · ~{contrib_ug:.0f} µg/m³
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.caption("⚠️ Attribution is heuristic. Ranges show uncertainty.")


def render_power_plants_map(lat, lon, radius_km, tile_choice):
    """Satellite map focused on power plants with detailed info."""
    # Extend radius to capture more power plants
    extended_radius = max(radius_km, 80)
    all_src = sources.get_all_sources(lat, lon, extended_radius)
    power_plants = all_src.get("power_plants", [])

    if not power_plants:
        st.info("No power plants found within the search radius.")
        return

    tile_info = TILES.get(tile_choice, TILES["Satellite (Esri)"])
    m = folium.Map(location=[lat, lon], zoom_start=9, tiles=tile_info["tiles"], attr=tile_info["attr"])

    # Add power plants with prominent styling
    total_capacity = 0
    coal_capacity = 0

    for pp in power_plants:
        bbox = pp.get("bbox", {})
        is_coal = pp.get("type") == "coal"
        color = "#ff3333" if is_coal else "#22c55e"
        capacity = pp.get("capacity_mw", 0)
        total_capacity += capacity
        if is_coal:
            coal_capacity += capacity

        if bbox:
            bounds = [[bbox["south"], bbox["west"]], [bbox["north"], bbox["east"]]]

            # Bounding box
            folium.Rectangle(
                bounds=bounds,
                color=color,
                weight=5,
                fill=True,
                fill_color=color,
                fill_opacity=0.25,
                popup=folium.Popup(f"""
                    <div style="font-family: system-ui; min-width: 220px;">
                        <h4 style="margin: 0 0 10px 0; color: {color};">⚡ {pp['name']}</h4>
                        <table style="font-size: 12px; width: 100%;">
                            <tr><td><b>Type:</b></td><td>{pp.get('type', 'unknown').upper()}</td></tr>
                            <tr><td><b>Capacity:</b></td><td>{capacity} MW</td></tr>
                            <tr><td><b>Operator:</b></td><td>{pp.get('operator', '?')}</td></tr>
                            <tr><td><b>Stack Height:</b></td><td>{pp.get('stack_height_m', '?')} m</td></tr>
                            <tr><td><b>Emissions:</b></td><td>~{pp.get('emission_rate_tph', '?')} t/hr</td></tr>
                            <tr><td><b>Status:</b></td><td>{pp.get('status', 'operational').title()}</td></tr>
                            <tr><td><b>Distance:</b></td><td>{pp.get('distance_km', 0):.1f} km</td></tr>
                        </table>
                    </div>
                """, max_width=300),
            ).add_to(m)

            # Label
            folium.Marker(
                location=[pp["lat"], pp["lon"]],
                icon=folium.DivIcon(
                    html=f'<div style="font-size: 11px; font-weight: bold; color: white; '
                         f'background: {color}; padding: 3px 8px; border-radius: 4px; '
                         f'white-space: nowrap; box-shadow: 0 2px 4px rgba(0,0,0,0.5);">'
                         f'{capacity} MW ({pp.get("type", "?")[0].upper()})</div>',
                    icon_size=(100, 25), icon_anchor=(50, 12),
                ),
            ).add_to(m)

    # Query center
    folium.CircleMarker(
        location=[lat, lon], radius=10,
        color="white", weight=3, fill=True, fill_color="#3b82f6", fill_opacity=0.9,
        tooltip="Query location",
    ).add_to(m)

    # Search radius
    folium.Circle(
        location=[lat, lon], radius=extended_radius * 1000,
        color="#60a5fa", weight=2, fill=False, dash_array="5, 5", opacity=0.5,
    ).add_to(m)

    folium.LayerControl().add_to(m)

    # Legend
    legend_html = f"""
    <div style="position: fixed; bottom: 30px; left: 10px; z-index: 1000;
                background: rgba(15,23,42,0.95); padding: 14px 18px; border-radius: 8px;
                font-size: 11px; color: #e2e8f0; font-family: system-ui;
                box-shadow: 0 4px 12px rgba(0,0,0,0.4); border: 1px solid #334155;">
        <div style="font-weight: 700; margin-bottom: 10px; color: #f8fafc;">Power Plants in Region</div>
        <div style="display: flex; align-items: center; margin: 5px 0;">
            <span style="width: 20px; height: 14px; background: #ff3333; margin-right: 10px; border-radius: 2px;"></span>
            Coal ({coal_capacity} MW)
        </div>
        <div style="display: flex; align-items: center; margin: 5px 0;">
            <span style="width: 20px; height: 14px; background: #22c55e; margin-right: 10px; border-radius: 2px;"></span>
            Gas ({total_capacity - coal_capacity} MW)
        </div>
        <div style="margin-top: 10px; padding-top: 8px; border-top: 1px solid #334155; font-size: 10px; color: #94a3b8;">
            Total: {total_capacity} MW from {len(power_plants)} plants
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    st_folium(m, width=None, height=550, returned_objects=[])

    # Summary below map
    st.markdown(f"""
    **Summary:** Found {len(power_plants)} power plants within {extended_radius} km.
    Total capacity: **{total_capacity} MW** ({coal_capacity} MW coal, {total_capacity - coal_capacity} MW gas).
    """)


def render_wind_transport(lat, lon, radius_km, pollutant, t0, t1, tile_choice):
    """Wind analysis with direction-weighted sources."""
    wind = met.dominant_wind(t0, t1)
    met_data = met.get_met(t0, t1)
    all_src = sources.get_all_sources(lat, lon, radius_km)

    tile_info = TILES.get(tile_choice, TILES["Satellite (Esri)"])
    m = folium.Map(location=[lat, lon], zoom_start=11, tiles=tile_info["tiles"], attr=tile_info["attr"])

    w_dir = wind.get("direction", 315)  # Default NW
    upwind_dir = (w_dir + 180) % 360

    # Wind quiver field
    if wind.get("speed", 0) > 0.3:
        w_speed = wind["speed"]
        w_rad = np.radians(w_dir)

        # Draw wind arrows
        n_arrows = 5
        spacing = radius_km * 0.4 / 111

        for i in range(-n_arrows//2, n_arrows//2 + 1):
            for j in range(-n_arrows//2, n_arrows//2 + 1):
                if abs(i) + abs(j) > n_arrows//2 + 1:
                    continue

                arrow_lat = lat + i * spacing
                arrow_lon = lon + j * spacing * 1.2
                arrow_len = 0.012 * min(w_speed, 10)
                dx = arrow_len * np.sin(w_rad)
                dy = arrow_len * np.cos(w_rad)
                end_lat = arrow_lat + dy
                end_lon = arrow_lon + dx

                folium.PolyLine(
                    locations=[[arrow_lat, arrow_lon], [end_lat, end_lon]],
                    color="#60a5fa", weight=3, opacity=0.7,
                ).add_to(m)

                # Arrowhead
                head_size = arrow_len * 0.35
                for angle_offset in [150, 210]:
                    angle = w_rad + np.radians(angle_offset)
                    head = [end_lat + head_size * np.cos(angle), end_lon + head_size * np.sin(angle)]
                    folium.PolyLine([[end_lat, end_lon], head], color="#60a5fa", weight=3, opacity=0.7).add_to(m)

        # Upwind sector cone (where pollution comes FROM)
        cone_len = radius_km * 1.5 / 111
        cone_angle = 45  # degrees width
        upwind_rad = np.radians(upwind_dir)

        cone_points = [[lat, lon]]
        for angle in range(-cone_angle, cone_angle + 1, 5):
            rad = upwind_rad + np.radians(angle)
            cone_points.append([
                lat + cone_len * np.cos(rad),
                lon + cone_len * np.sin(rad)
            ])
        cone_points.append([lat, lon])

        folium.Polygon(
            locations=cone_points,
            color="#f59e0b", weight=2, fill=True,
            fill_color="#f59e0b", fill_opacity=0.15,
            popup="Upwind sector (pollution source direction)",
        ).add_to(m)

    # Sources colored by upwind/downwind
    for ind in all_src.get("industries", [])[:10]:
        src_dir = np.degrees(np.arctan2(ind["lon"] - lon, ind["lat"] - lat)) % 360
        is_upwind = abs((src_dir - upwind_dir + 180) % 360 - 180) < 60
        color = "#ef4444" if is_upwind else "#3b82f6"

        folium.CircleMarker(
            location=[ind["lat"], ind["lon"]], radius=10,
            color=color, weight=2, fill=True, fill_color=color, fill_opacity=0.7,
            popup=f"<b>{ind['name']}</b><br>{'UPWIND' if is_upwind else 'Downwind'}",
            tooltip=f"🏭 {ind['name']} {'⬆️ UPWIND' if is_upwind else ''}",
        ).add_to(m)

    # Query center
    folium.CircleMarker(
        location=[lat, lon], radius=12,
        color="white", weight=3, fill=True, fill_color="#000", fill_opacity=0.8,
        tooltip="Query center",
    ).add_to(m)

    folium.LayerControl().add_to(m)

    # Wind info box
    legend_html = f"""
    <div style="position: fixed; bottom: 30px; left: 10px; z-index: 1000;
                background: rgba(15,23,42,0.95); padding: 14px 18px; border-radius: 8px;
                font-size: 11px; color: #e2e8f0; font-family: system-ui;
                box-shadow: 0 4px 12px rgba(0,0,0,0.4); border: 1px solid #334155;">
        <div style="font-weight: 700; margin-bottom: 8px;">Wind & Transport</div>
        <div>Wind: <b>{wind.get('direction_label', '?')}</b> @ {wind.get('speed', 0):.1f} m/s</div>
        <div>Pollution from: <b>{['N','NE','E','SE','S','SW','W','NW'][int(((upwind_dir + 22.5) % 360) / 45)]}</b></div>
        <div style="margin-top: 8px; padding-top: 8px; border-top: 1px solid #334155;">
            <span style="color: #ef4444;">●</span> Upwind sources
            <span style="color: #3b82f6; margin-left: 10px;">●</span> Other
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    st_folium(m, width=None, height=500, returned_objects=[])

    # Wind rose
    if not met_data.empty:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Wind Rose (24h)**")
            bins = np.arange(0, 361, 22.5)
            labels = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                     "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
            met_data["wind_bin"] = pd.cut(met_data["wind_dir"], bins=bins, labels=labels, include_lowest=True)
            wind_counts = met_data["wind_bin"].value_counts().reindex(labels, fill_value=0)

            fig = go.Figure(go.Barpolar(
                r=wind_counts.values, theta=labels,
                marker_color="#60a5fa", marker_line_color="#3b82f6", marker_line_width=1,
            ))
            fig.update_layout(
                height=280, margin=dict(l=40, r=40, t=20, b=20),
                polar=dict(
                    radialaxis=dict(gridcolor="#1e293b"),
                    angularaxis=dict(gridcolor="#1e293b", direction="clockwise", rotation=90),
                    bgcolor="rgba(0,0,0,0)",
                ),
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94a3b8", size=10),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("**Upwind Sources**")
            upwind_sources = []
            for cat, items in [("Industries", all_src.get("industries", [])),
                               ("Kilns", all_src.get("kilns", [])),
                               ("Power Plants", all_src.get("power_plants", []))]:
                for item in items[:5]:
                    src_dir = np.degrees(np.arctan2(item["lon"] - lon, item["lat"] - lat)) % 360
                    if abs((src_dir - upwind_dir + 180) % 360 - 180) < 60:
                        upwind_sources.append((cat, item.get("name", "Unknown"), item.get("distance_km", 0)))

            if upwind_sources:
                for cat, name, dist in sorted(upwind_sources, key=lambda x: x[2])[:6]:
                    st.markdown(f"- **{name}** ({cat}, {dist:.1f} km)")
            else:
                st.info("No major sources in upwind direction.")


def render_health_advisory(lat, lon, radius_km, pollutant, t0, t1):
    """Health-focused advisory with activity recommendations."""
    aq_summary = aq.get_aq_summary(lat, lon, radius_km, pollutant, t0, t1)

    if aq_summary.empty:
        st.warning("No data available.")
        return

    pm25 = aq_summary["mean"].mean()
    pm25_max = aq_summary["max"].max()
    category, css_class = get_aqi_category(pm25)

    # Health thresholds
    if pm25 <= 60:
        health_class = "health-safe"
        outdoor_ok = True
        sensitive_risk = "Low"
        general_risk = "Minimal"
        exercise_rec = "All outdoor activities are safe"
        mask_rec = "Not required"
    elif pm25 <= 120:
        health_class = "health-caution"
        outdoor_ok = True
        sensitive_risk = "Moderate"
        general_risk = "Low"
        exercise_rec = "Reduce prolonged outdoor exertion"
        mask_rec = "Recommended for sensitive individuals"
    else:
        health_class = "health-warning"
        outdoor_ok = False
        sensitive_risk = "High" if pm25 <= 250 else "Severe"
        general_risk = "Moderate" if pm25 <= 250 else "High"
        exercise_rec = "Avoid outdoor exercise" if pm25 <= 250 else "Stay indoors"
        mask_rec = "N95 mask required outdoors"

    # Main advisory card
    st.markdown(f"""
    <div class="health-card {health_class}">
        <div style="font-size: 1.3rem; font-weight: 700; margin-bottom: 10px;">
            {'✅ Outdoor Activities OK' if outdoor_ok else '⚠️ Limit Outdoor Exposure'}
        </div>
        <div style="font-size: 0.95rem; color: #e2e8f0;">
            Current PM2.5: <b>{pm25:.0f} µg/m³</b> ({category})
            · Peak: {pm25_max:.0f} µg/m³
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Risk Levels**")
        st.markdown(f"- Sensitive groups: **{sensitive_risk}**")
        st.markdown(f"- General population: **{general_risk}**")

    with col2:
        st.markdown("**Recommendations**")
        st.markdown(f"- Exercise: {exercise_rec}")
        st.markdown(f"- Mask: {mask_rec}")

    with col3:
        st.markdown("**Sensitive Groups**")
        st.markdown("- Children under 14")
        st.markdown("- Adults over 65")
        st.markdown("- Respiratory conditions")
        st.markdown("- Heart disease patients")

    # Activity-specific guidance
    st.markdown("---")
    st.markdown("**Activity Guidance**")

    activities = [
        ("🏃 Jogging/Running", pm25 <= 60, pm25 <= 90, "Early morning best" if pm25 <= 90 else "Move indoors"),
        ("🚴 Cycling", pm25 <= 90, pm25 <= 120, "Avoid main roads"),
        ("⚽ Outdoor Sports", pm25 <= 60, pm25 <= 90, "Shorten duration"),
        ("🏫 School Outdoor", pm25 <= 90, pm25 <= 120, "Limit to 30 min"),
        ("👶 Infant/Elderly Walk", pm25 <= 30, pm25 <= 60, "Stay indoors"),
    ]

    cols = st.columns(len(activities))
    for col, (activity, safe, caution, note) in zip(cols, activities):
        with col:
            if safe:
                st.success(f"{activity}\n\n✅ Safe")
            elif caution:
                st.warning(f"{activity}\n\n⚠️ Caution\n\n{note}")
            else:
                st.error(f"{activity}\n\n❌ Avoid\n\n{note}")


def render_why_bad(lat, lon, radius_km, pollutant, t0, t1):
    """Explain why pollution is high with correlations."""
    aq_ts = aq.get_aq_timeseries(lat, lon, radius_km, pollutant, t0, t1)
    met_data = met.get_met(t0, t1)
    blh_data = met.get_blh_summary(t0, t1)
    wind = met.dominant_wind(t0, t1)
    events = detect_events(t0, t1)

    if aq_ts.empty:
        st.warning("No data available.")
        return

    mean_pm = aq_ts[pollutant].mean()
    category, css_class = get_aqi_category(mean_pm)

    # Factors contributing
    st.markdown(f"### Why is {pollutant} at **{mean_pm:.0f} µg/m³** ({category})?")

    factors = []

    # 1. Events
    if events:
        for name, cls, desc in events:
            factors.append((f"🔥 {name}", desc, "high"))

    # 2. Meteorology
    if wind.get("speed", 5) < 2:
        factors.append(("🌬️ Calm winds", f"Wind speed only {wind.get('speed', 0):.1f} m/s — poor dispersion", "high"))
    elif wind.get("speed", 0) < 4:
        factors.append(("🌬️ Light winds", f"Wind speed {wind.get('speed', 0):.1f} m/s — moderate dispersion", "medium"))

    if blh_data.get("mean_blh_m", 1000) < 500:
        factors.append(("📊 Low mixing height", f"BLH only {blh_data.get('mean_blh_m', 0):.0f}m — pollutants trapped near surface", "high"))
    elif blh_data.get("mean_blh_m", 1000) < 800:
        factors.append(("📊 Moderate mixing height", f"BLH {blh_data.get('mean_blh_m', 0):.0f}m", "medium"))

    if blh_data.get("stagnation_risk") == "high":
        factors.append(("⚠️ Atmospheric stagnation", "Temperature inversion likely — prevents vertical mixing", "high"))

    # 3. Time of day
    t1_dt = datetime.fromisoformat(t1)
    hour = t1_dt.hour
    if 7 <= hour <= 10:
        factors.append(("🚗 Morning rush hour", "Peak traffic emissions (7-10 AM)", "medium"))
    elif 17 <= hour <= 21:
        factors.append(("🚗 Evening rush hour", "Peak traffic + cooking emissions", "high"))
    elif 0 <= hour <= 5:
        factors.append(("🌙 Nighttime accumulation", "Low BLH and calm conditions at night", "medium"))

    # 4. Season
    if t1_dt.month in (11, 12, 1):
        factors.append(("❄️ Winter season", "Colder temperatures = lower BLH, more heating emissions", "medium"))

    # Display factors
    for factor, desc, severity in factors:
        color = "#ef4444" if severity == "high" else "#f59e0b" if severity == "medium" else "#22c55e"
        st.markdown(f"""
        <div style="padding: 12px; margin: 8px 0; background: #1e293b; border-left: 4px solid {color}; border-radius: 4px;">
            <div style="font-weight: 600; color: #f8fafc;">{factor}</div>
            <div style="font-size: 0.9rem; color: #94a3b8;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    # Correlation charts
    if not met_data.empty and not aq_ts.empty:
        st.markdown("---")
        st.markdown("**Meteorological Correlations**")

        # Merge data
        aq_ts["time"] = pd.to_datetime(aq_ts["time"])
        met_data["time"] = pd.to_datetime(met_data["time"])
        merged = pd.merge_asof(aq_ts.sort_values("time"), met_data.sort_values("time"), on="time", tolerance=pd.Timedelta("1h"))

        col1, col2 = st.columns(2)

        with col1:
            # PM2.5 vs BLH
            if "blh" in merged.columns and merged["blh"].notna().any():
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=merged["blh"].dropna(), y=merged.loc[merged["blh"].notna(), pollutant],
                    mode="markers", marker=dict(color="#60a5fa", size=6, opacity=0.6),
                ))
                fig.update_layout(
                    height=250, margin=dict(l=50, r=20, t=30, b=40),
                    title=dict(text=f"{pollutant} vs Boundary Layer Height", font=dict(size=12)),
                    xaxis=dict(title="BLH (m)", gridcolor="#1e293b"),
                    yaxis=dict(title=f"{pollutant} (µg/m³)", gridcolor="#1e293b"),
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#94a3b8", size=10),
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("BLH data not available for correlation analysis.")

        with col2:
            # PM2.5 vs Wind Speed
            fig = go.Figure()
            if "wind_speed" in merged.columns and merged["wind_speed"].notna().any():
                fig.add_trace(go.Scatter(
                    x=merged["wind_speed"].dropna(), y=merged.loc[merged["wind_speed"].notna(), pollutant],
                    mode="markers", marker=dict(color="#f59e0b", size=6, opacity=0.6),
                ))
            fig.update_layout(
                height=250, margin=dict(l=50, r=20, t=30, b=40),
                title=dict(text=f"{pollutant} vs Wind Speed", font=dict(size=12)),
                xaxis=dict(title="Wind Speed (m/s)", gridcolor="#1e293b"),
                yaxis=dict(title=f"{pollutant} (µg/m³)", gridcolor="#1e293b"),
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94a3b8", size=10),
            )
            st.plotly_chart(fig, use_container_width=True)


def render_intervention_analysis(lat, lon, radius_km, pollutant, t0, t1):
    """What-if analysis with before/after heatmaps."""
    aq_summary = aq.get_aq_summary(lat, lon, radius_km, pollutant, t0, t1)
    stations_df = aq.get_stations(lat, lon, radius_km)
    wind = met.dominant_wind(t0, t1)
    all_src = sources.get_all_sources(lat, lon, radius_km)

    if aq_summary.empty:
        st.warning("No data available.")
        return

    # Merge station locations with AQ data
    if not stations_df.empty:
        station_data = stations_df.merge(aq_summary[["station_id", "mean"]], on="station_id", how="inner")
    else:
        st.warning("No station data.")
        return

    mean_pm = aq_summary["mean"].mean()
    t1_dt = datetime.fromisoformat(t1)
    attr = attribution.rank_sources(
        all_src["summary"], wind, mean_pm,
        hour=t1_dt.hour, is_winter=t1_dt.month in (10, 11, 12, 1, 2, 3)
    )

    # Intervention selector
    st.markdown("### Intervention Impact Analysis")

    interventions = {
        "🚗 30% Traffic Reduction": ("traffic", 0.30, "Odd-even, enhanced public transit"),
        "🏭 50% Industrial Shutdown": ("industry", 0.50, "Temporary closure of polluting units"),
        "🧱 Brick Kiln Ban": ("biomass", 0.70, "Seasonal kiln shutdown"),
        "⚡ Power Plant Curtailment": ("power_plants", 0.40, "Reduce thermal generation"),
        "🚧 Construction Halt": ("dust", 0.50, "Stop construction activities"),
    }

    selected = st.selectbox("Select intervention:", list(interventions.keys()))
    source_key, reduction, desc = interventions[selected]

    # Calculate impact
    if source_key in attr:
        contrib = attr[source_key]["contribution"]
        impact_pct = contrib * reduction
        impact_ug = impact_pct * mean_pm
    else:
        impact_pct = 0.1  # Default small impact
        impact_ug = impact_pct * mean_pm

    new_level = mean_pm - impact_ug
    category_before, _ = get_aqi_category(mean_pm)
    category_after, _ = get_aqi_category(new_level)

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Current", f"{mean_pm:.0f} µg/m³", category_before)
    with col2:
        st.metric("After Intervention", f"{new_level:.0f} µg/m³", f"-{impact_ug:.0f}")
    with col3:
        st.metric("Reduction", f"{impact_pct*100:.0f}%")
    with col4:
        st.metric("New Category", category_after)

    st.markdown(f"*{desc}*")

    # Before/After Maps with interpolated grid
    st.markdown('<div class="section-header">Before / After Comparison</div>', unsafe_allow_html=True)

    # Apply reduction for "after" scenario
    station_data_after = station_data.copy()
    for idx, row in station_data_after.iterrows():
        stn_type = row.get("station_type", "background")
        if source_key == "traffic" and stn_type == "traffic":
            station_data_after.loc[idx, "mean"] *= (1 - reduction * 1.2)
        elif source_key == "industry" and stn_type == "industrial":
            station_data_after.loc[idx, "mean"] *= (1 - reduction * 1.3)
        else:
            station_data_after.loc[idx, "mean"] *= (1 - impact_pct)

    def create_interpolated_map(station_df, title, center_lat, center_lon, radius_km):
        """Create folium map with interpolated pollution grid."""
        # Create grid for interpolation
        lat_range = radius_km / 111.0
        lon_range = radius_km / (111.0 * np.cos(np.radians(center_lat)))

        grid_res = 25  # Grid resolution
        grid_lats = np.linspace(center_lat - lat_range, center_lat + lat_range, grid_res)
        grid_lons = np.linspace(center_lon - lon_range, center_lon + lon_range, grid_res)
        grid_lon, grid_lat = np.meshgrid(grid_lons, grid_lats)

        # Interpolate using IDW-like griddata
        valid_data = station_df.dropna(subset=["mean", "lat", "lon"])
        if len(valid_data) >= 3:
            points = valid_data[["lon", "lat"]].values
            values = valid_data["mean"].values
            grid_values = griddata(points, values, (grid_lon, grid_lat), method="cubic", fill_value=np.nan)
            # Fill NaNs with nearest
            grid_values_nearest = griddata(points, values, (grid_lon, grid_lat), method="nearest")
            grid_values = np.where(np.isnan(grid_values), grid_values_nearest, grid_values)
        else:
            grid_values = np.full_like(grid_lon, valid_data["mean"].mean() if len(valid_data) > 0 else 100)

        # Create map
        m = folium.Map(location=[center_lat, center_lon], zoom_start=10,
                      tiles="CartoDB dark_matter", attr="CartoDB")

        # Add interpolated heatmap using colored rectangles
        for i in range(grid_res - 1):
            for j in range(grid_res - 1):
                val = grid_values[i, j]
                if np.isnan(val):
                    continue
                _, css_class = get_aqi_category(val)
                color_map = {"aqi-good": "#22c55e", "aqi-satisfactory": "#84cc16",
                            "aqi-moderate": "#eab308", "aqi-poor": "#f97316",
                            "aqi-verypoor": "#ef4444", "aqi-severe": "#b91c1c"}
                color = color_map.get(css_class, "#64748b")

                bounds = [[grid_lats[i], grid_lons[j]], [grid_lats[i+1], grid_lons[j+1]]]
                folium.Rectangle(
                    bounds=bounds,
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.5,
                    weight=0,
                    tooltip=f"{val:.0f} µg/m³",
                ).add_to(m)

        # Add station markers on top
        for _, row in station_df.iterrows():
            if pd.isna(row["mean"]):
                continue
            _, css_class = get_aqi_category(row["mean"])
            color_map = {"aqi-good": "#22c55e", "aqi-satisfactory": "#84cc16",
                        "aqi-moderate": "#eab308", "aqi-poor": "#f97316",
                        "aqi-verypoor": "#ef4444", "aqi-severe": "#b91c1c"}
            color = color_map.get(css_class, "#64748b")
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=8,
                color="white",
                weight=2,
                fill=True,
                fill_color=color,
                fill_opacity=1.0,
                tooltip=f"{row['station_name']}: {row['mean']:.0f} µg/m³",
            ).add_to(m)

        # Title overlay
        title_html = f'''
        <div style="position: fixed; top: 10px; left: 50px; z-index: 1000;
                    background: rgba(0,0,0,0.85); padding: 8px 16px; border-radius: 6px;
                    font-size: 13px; font-weight: 600; color: white;">
            {title}
        </div>
        '''
        m.get_root().html.add_child(folium.Element(title_html))
        return m

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Before**")
        m_before = create_interpolated_map(station_data, f"Current: {mean_pm:.0f} µg/m³", lat, lon, radius_km)
        st_folium(m_before, width=None, height=350, returned_objects=[])

    with col2:
        st.markdown("**After**")
        after_mean = station_data_after["mean"].mean()
        m_after = create_interpolated_map(station_data_after, f"After: {after_mean:.0f} µg/m³", lat, lon, radius_km)
        st_folium(m_after, width=None, height=350, returned_objects=[])

    # Impact by station type
    st.markdown('<div class="section-header">Differential Impact by Area Type</div>', unsafe_allow_html=True)

    impact_data = []
    for stype in ["traffic", "industrial", "residential", "background"]:
        type_stations = station_data[station_data["station_type"] == stype] if "station_type" in station_data.columns else pd.DataFrame()
        if not type_stations.empty:
            before_avg = type_stations["mean"].mean()
            # Differential impact
            if source_key == "traffic" and stype == "traffic":
                after_avg = before_avg * (1 - reduction * 1.2)
            elif source_key == "industry" and stype == "industrial":
                after_avg = before_avg * (1 - reduction * 1.3)
            else:
                after_avg = before_avg * (1 - impact_pct)

            impact_data.append({
                "Area Type": stype.title(),
                "Before": before_avg,
                "After": after_avg,
                "Reduction": before_avg - after_avg,
            })

    if impact_data:
        impact_df = pd.DataFrame(impact_data)

        fig = go.Figure()
        fig.add_trace(go.Bar(name="Before", x=impact_df["Area Type"], y=impact_df["Before"],
                            marker_color="#ef4444", opacity=0.7))
        fig.add_trace(go.Bar(name="After", x=impact_df["Area Type"], y=impact_df["After"],
                            marker_color="#22c55e", opacity=0.7))

        fig.update_layout(
            barmode="group", height=250,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8"), margin=dict(l=40, r=20, t=20, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            yaxis=dict(title=f"{pollutant} (µg/m³)", gridcolor="#1e293b"),
        )
        st.plotly_chart(fig, use_container_width=True)


def render_trends(lat, lon, radius_km, pollutant, t0, t1):
    """Time series with event markers and diurnal patterns."""
    aq_ts = aq.get_aq_timeseries(lat, lon, radius_km, pollutant, t0, t1)
    events = detect_events(t0, t1)

    if aq_ts.empty:
        st.warning("No data available.")
        return

    aq_ts["time"] = pd.to_datetime(aq_ts["time"])

    # Main time series
    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        f"{pollutant} Time Series", "Diurnal Pattern", "Daily Comparison", "Hourly Heatmap"
    ), specs=[[{"colspan": 2}, None], [{}, {}]], row_heights=[0.5, 0.5])

    # 1. Time series with events
    fig.add_trace(go.Scatter(
        x=aq_ts["time"], y=aq_ts[pollutant],
        mode="lines", fill="tozeroy",
        line=dict(color="#60a5fa", width=2),
        fillcolor="rgba(96,165,250,0.1)",
        hovertemplate="%{x}<br>%{y:.0f} µg/m³<extra></extra>",
    ), row=1, col=1)

    # Event markers
    event_colors = {"event-stubble": "#fcd34d", "event-coldwave": "#67e8f9", "event-fireworks": "#d8b4fe"}
    for name, cls, _ in events:
        color = event_colors.get(cls, "#94a3b8")
        # Find approximate time for event
        if "Stubble" in name:
            event_time = aq_ts["time"].min() + timedelta(days=9)  # Jan 15
        elif "Cold" in name:
            event_time = aq_ts["time"].min() + timedelta(days=19)  # Jan 25
        else:
            event_time = aq_ts["time"].min() + timedelta(days=20)  # Jan 26

        fig.add_vline(x=event_time, line_dash="dash", line_color=color, line_width=2, row=1, col=1)
        fig.add_annotation(x=event_time, y=aq_ts[pollutant].max() * 0.95, text=name,
                          showarrow=False, font=dict(size=9, color=color), row=1, col=1)

    # AQI thresholds
    for thresh, color in [(60, "#84cc16"), (120, "#f97316"), (250, "#ef4444")]:
        fig.add_hline(y=thresh, line_dash="dot", line_color=color, opacity=0.4, row=1, col=1)

    # 2. Diurnal pattern
    aq_ts["hour"] = aq_ts["time"].dt.hour
    hourly = aq_ts.groupby("hour")[pollutant].agg(["mean", "std"]).reset_index()

    fig.add_trace(go.Scatter(
        x=hourly["hour"], y=hourly["mean"],
        mode="lines+markers",
        line=dict(color="#f59e0b", width=3),
        marker=dict(size=8),
        error_y=dict(type="data", array=hourly["std"], color="rgba(245,158,11,0.3)"),
    ), row=2, col=1)

    # Rush hour shading
    fig.add_trace(go.Scatter(
        x=[7, 7, 10, 10], y=[0, hourly["mean"].max() * 1.2, hourly["mean"].max() * 1.2, 0],
        fill="toself", fillcolor="rgba(239,68,68,0.1)",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=[17, 17, 21, 21], y=[0, hourly["mean"].max() * 1.2, hourly["mean"].max() * 1.2, 0],
        fill="toself", fillcolor="rgba(239,68,68,0.1)",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ), row=2, col=1)

    # 3. Daily comparison
    aq_ts["date"] = aq_ts["time"].dt.date
    daily = aq_ts.groupby("date")[pollutant].agg(["mean", "max"]).reset_index()
    daily["date"] = pd.to_datetime(daily["date"])

    color_map = {"aqi-good": "#22c55e", "aqi-satisfactory": "#84cc16", "aqi-moderate": "#eab308",
                 "aqi-poor": "#f97316", "aqi-verypoor": "#ef4444", "aqi-severe": "#b91c1c"}
    fig.add_trace(go.Bar(
        x=daily["date"], y=daily["mean"],
        marker_color=[color_map.get(get_aqi_category(v)[1], "#64748b") for v in daily["mean"]],
    ), row=2, col=2)

    fig.update_layout(
        height=600, showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", size=10),
        margin=dict(l=50, r=30, t=60, b=40),
    )

    for i in range(1, 3):
        for j in range(1, 3):
            fig.update_xaxes(gridcolor="#1e293b", row=i, col=j)
            fig.update_yaxes(gridcolor="#1e293b", row=i, col=j)

    st.plotly_chart(fig, use_container_width=True)


def render_satellite_data(lat, lon, radius_km, pollutant, t0, t1, tile_choice):
    """Show satellite data: TROPOMI NO2, MODIS AOD, VIIRS fires."""

    st.markdown('<div class="section-header">Data Sources</div>', unsafe_allow_html=True)

    # Data source badges
    st.markdown("""
    <div>
        <span class="data-badge badge-ground">📍 Ground Sensors (CPCB/DPCC)</span>
        <span class="data-badge badge-satellite">🛰️ TROPOMI NO2</span>
        <span class="data-badge badge-satellite">🛰️ MODIS AOD</span>
        <span class="data-badge badge-satellite">🔥 VIIRS Fires</span>
    </div>
    """, unsafe_allow_html=True)

    # Fetch satellite data
    tropomi = satellite.get_tropomi_no2(lat, lon, radius_km, t0, t1)
    aod = satellite.get_modis_aod(lat, lon, radius_km, t0, t1)
    fires = satellite.get_viirs_fires(lat, lon, max(radius_km, 150), t0, t1)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**TROPOMI NO2**")
        st.metric("Column Density", f"{tropomi['summary']['mean_no2_umol_m2']:.1f} µmol/m²")
        st.caption(f"Resolution: {tropomi['resolution_km']} km | {tropomi['summary']['n_valid_days']} valid days")
        if tropomi['summary']['n_hotspots'] > 0:
            st.warning(f"⚠️ {tropomi['summary']['n_hotspots']} NO2 hotspots detected")

    with col2:
        st.markdown("**MODIS AOD**")
        st.metric("Aerosol Depth", f"{aod['summary']['mean_aod']:.2f}")
        if aod['summary']['high_aod_days'] > 0:
            st.warning(f"⚠️ {aod['summary']['high_aod_days']} high-AOD days")
        st.caption("AOD > 1.0 indicates heavy aerosol loading")

    with col3:
        st.markdown("**VIIRS Fires**")
        st.metric("Active Fires", f"{fires['summary']['total_fires']}")
        st.metric("Fire Radiative Power", f"{fires['summary']['total_frp_mw']:.0f} MW")
        if fires['summary'].get('crop_residue_fires', 0) > 10:
            st.error(f"🔥 {fires['summary']['crop_residue_fires']} stubble fires detected")

    # Gridded NO2 Map
    st.markdown('<div class="section-header">TROPOMI NO2 Column Density</div>', unsafe_allow_html=True)

    no2_grid = tropomi.get("grid_data", [])
    if no2_grid:
        no2_df = pd.DataFrame(no2_grid)
        # Average by grid cell (across dates)
        no2_avg = no2_df.groupby(["lat", "lon"])["no2_column_mol_m2"].mean().reset_index()

        m_no2 = folium.Map(location=[lat, lon], zoom_start=10,
                          tiles="CartoDB dark_matter", attr="CartoDB")

        # Create color scale based on NO2 values
        no2_min = no2_avg["no2_column_mol_m2"].min()
        no2_max = no2_avg["no2_column_mol_m2"].max()

        def no2_to_color(val):
            """Map NO2 value to color gradient (blue -> yellow -> red)."""
            if no2_max <= no2_min:
                return "#3b82f6"
            norm = (val - no2_min) / (no2_max - no2_min)
            if norm < 0.33:
                # Blue to cyan
                r, g, b = 59 + int(norm * 3 * 96), 130 + int(norm * 3 * 125), 246 - int(norm * 3 * 46)
            elif norm < 0.66:
                # Cyan to yellow
                adj = (norm - 0.33) * 3
                r, g, b = 155 + int(adj * 100), 255, 200 - int(adj * 200)
            else:
                # Yellow to red
                adj = (norm - 0.66) * 3
                r, g, b = 255, 255 - int(adj * 180), 0
            return f"#{r:02x}{g:02x}{b:02x}"

        # Add grid cells as rectangles
        grid_step = 0.05  # ~5km
        for _, row in no2_avg.iterrows():
            color = no2_to_color(row["no2_column_mol_m2"])
            val_umol = row["no2_column_mol_m2"] * 1e6
            bounds = [[row["lat"] - grid_step/2, row["lon"] - grid_step/2],
                     [row["lat"] + grid_step/2, row["lon"] + grid_step/2]]
            folium.Rectangle(
                bounds=bounds,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.6,
                weight=0,
                tooltip=f"NO2: {val_umol:.1f} µmol/m²",
            ).add_to(m_no2)

        # Add Delhi marker
        folium.CircleMarker(
            location=[lat, lon], radius=10,
            color="white", weight=2, fill=True, fill_color="#f8fafc", fill_opacity=0.9,
            tooltip="Delhi Center",
        ).add_to(m_no2)

        # NO2 legend
        no2_legend = f"""
        <div style="position: fixed; bottom: 30px; left: 10px; z-index: 1000;
                    background: rgba(15,23,42,0.95); padding: 12px 16px; border-radius: 8px;
                    font-size: 11px; color: #e2e8f0; font-family: system-ui; border: 1px solid #334155;">
            <div style="font-weight: 700; margin-bottom: 6px;">NO2 Column (µmol/m²)</div>
            <div style="display: flex; height: 12px; border-radius: 3px; overflow: hidden; margin-bottom: 4px;">
                <div style="flex:1; background: #3b82f6;"></div>
                <div style="flex:1; background: #9bffff;"></div>
                <div style="flex:1; background: #ffff00;"></div>
                <div style="flex:1; background: #ff8800;"></div>
                <div style="flex:1; background: #ff0000;"></div>
            </div>
            <div style="display: flex; justify-content: space-between; font-size: 10px; color: #94a3b8;">
                <span>{no2_min*1e6:.0f}</span>
                <span>{no2_max*1e6:.0f}</span>
            </div>
        </div>
        """
        m_no2.get_root().html.add_child(folium.Element(no2_legend))

        col_map, col_contour = st.columns(2)
        with col_map:
            st.markdown("**Satellite Grid View**")
            st_folium(m_no2, width=None, height=350, returned_objects=[])

        # Also show Plotly contour
        with col_contour:
            st.markdown("**Contour Analysis**")
            # Pivot for contour
            unique_lats = sorted(no2_avg["lat"].unique())
            unique_lons = sorted(no2_avg["lon"].unique())
            z_data = np.full((len(unique_lats), len(unique_lons)), np.nan)
            for _, row in no2_avg.iterrows():
                i = unique_lats.index(row["lat"])
                j = unique_lons.index(row["lon"])
                z_data[i, j] = row["no2_column_mol_m2"] * 1e6  # Convert to µmol/m²

            fig = go.Figure(data=go.Contour(
                z=z_data, x=unique_lons, y=unique_lats,
                colorscale=[[0, "#3b82f6"], [0.25, "#22d3ee"], [0.5, "#fbbf24"], [0.75, "#f97316"], [1, "#ef4444"]],
                contours=dict(showlines=True, coloring="heatmap"),
                colorbar=dict(title=dict(text="µmol/m²", side="right")),
            ))
            fig.add_trace(go.Scatter(
                x=[lon], y=[lat], mode="markers",
                marker=dict(size=12, color="white", line=dict(color="black", width=2)),
                name="Delhi", showlegend=False,
            ))
            fig.update_layout(
                height=350, margin=dict(l=50, r=20, t=30, b=50),
                xaxis=dict(title="Longitude", gridcolor="#1e293b"),
                yaxis=dict(title="Latitude", gridcolor="#1e293b", scaleanchor="x", scaleratio=1),
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94a3b8", size=10),
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No TROPOMI NO2 grid data available for this period.")

    # Map with fire detections
    st.markdown('<div class="section-header">Fire Hotspots (VIIRS)</div>', unsafe_allow_html=True)

    tile_info = TILES.get(tile_choice, TILES["Satellite (Esri)"])
    m = folium.Map(location=[lat, lon], zoom_start=8, tiles=tile_info["tiles"], attr=tile_info["attr"])

    # Add fire markers
    fire_data = fires.get("fires", [])
    for fire in fire_data[:100]:  # Limit for performance
        frp = fire.get("frp_mw", 10)
        size = min(15, max(5, frp / 10))
        color = "#ff6b35" if fire.get("type") == "crop_residue" else "#ffd93d"

        folium.CircleMarker(
            location=[fire["lat"], fire["lon"]],
            radius=size,
            color=color, fill=True, fill_color=color, fill_opacity=0.7,
            popup=f"FRP: {frp} MW | {fire.get('type', 'unknown')} | {fire.get('date', '')}",
            tooltip=f"🔥 {frp:.0f} MW",
        ).add_to(m)

    # Query center
    folium.CircleMarker(
        location=[lat, lon], radius=12,
        color="white", weight=3, fill=True, fill_color="#3b82f6", fill_opacity=0.9,
        tooltip="Delhi",
    ).add_to(m)

    # Legend
    legend_html = f"""
    <div style="position: fixed; bottom: 30px; left: 10px; z-index: 1000;
                background: rgba(15,23,42,0.95); padding: 14px 18px; border-radius: 8px;
                font-size: 11px; color: #e2e8f0; font-family: system-ui; border: 1px solid #334155;">
        <div style="font-weight: 700; margin-bottom: 8px;">Fire Detections</div>
        <div><span style="color: #ff6b35;">●</span> Crop Residue Burning</div>
        <div><span style="color: #ffd93d;">●</span> Other Fires/Thermal</div>
        <div style="margin-top: 8px; font-size: 10px; color: #94a3b8;">
            Total: {fires['summary']['total_fires']} fires | {fires['summary']['total_frp_mw']:.0f} MW
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    st_folium(m, width=None, height=400, returned_objects=[])

    # Ground vs Satellite comparison
    st.markdown('<div class="section-header">Ground vs Satellite Comparison</div>', unsafe_allow_html=True)

    comparison = satellite.compare_satellite_ground(lat, lon, radius_km, pollutant, t0, t1)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Ground Sensors**")
        st.markdown(f"- Mean {pollutant}: **{comparison.get('ground_mean', 'N/A'):.0f}** {comparison.get('ground_unit', '')}")
        st.markdown(f"- Source: CPCB/DPCC monitoring network")
        st.markdown(f"- Strengths: High temporal resolution, regulatory standard")

    with col2:
        st.markdown("**Satellite**")
        st.markdown(f"- Mean: **{comparison.get('satellite_mean', 'N/A')}** {comparison.get('satellite_unit', '')}")
        st.markdown(f"- Correlation with ground: **r = {comparison.get('correlation_r', 'N/A')}**")
        st.markdown(f"- Strengths: Spatial coverage, source identification")

    st.info(f"💡 {comparison.get('recommendation', '')}")


def render_spatial_map(lat, lon, radius_km, pollutant, t0, t1, tile_choice):
    """Spatial view with station ranking and hotspots."""
    stations_df = aq.get_stations(lat, lon, radius_km)
    aq_summary = aq.get_aq_summary(lat, lon, radius_km, pollutant, t0, t1)
    all_src = sources.get_all_sources(lat, lon, radius_km)

    tile_info = TILES.get(tile_choice, TILES["Satellite (Esri)"])
    m = folium.Map(location=[lat, lon], zoom_start=11, tiles=tile_info["tiles"], attr=tile_info["attr"])

    # Stations colored by AQ level
    if not stations_df.empty and not aq_summary.empty:
        merged = stations_df.merge(aq_summary[["station_id", "mean", "max"]], on="station_id", how="inner")

        for _, row in merged.iterrows():
            val = row["mean"] if pd.notna(row["mean"]) else 0
            category, css_class = get_aqi_category(val)
            color_map = {"aqi-good": "#22c55e", "aqi-satisfactory": "#84cc16", "aqi-moderate": "#eab308",
                        "aqi-poor": "#f97316", "aqi-verypoor": "#ef4444", "aqi-severe": "#b91c1c"}
            color = color_map.get(css_class, "#64748b")

            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=15,
                color="white", weight=3,
                fill=True, fill_color=color, fill_opacity=0.9,
                popup=f"""
                <div style="font-family: system-ui; min-width: 150px;">
                    <h4 style="margin: 0 0 8px 0;">{row['station_name']}</h4>
                    <div><b>Mean:</b> {val:.0f} µg/m³</div>
                    <div><b>Max:</b> {row.get('max', 0):.0f} µg/m³</div>
                    <div><b>Category:</b> {category}</div>
                </div>
                """,
                tooltip=f"{row['station_name']}: {val:.0f} ({category})",
            ).add_to(m)

    # Source markers (smaller)
    for ind in all_src.get("industries", [])[:8]:
        folium.CircleMarker(
            location=[ind["lat"], ind["lon"]], radius=6,
            color="#3b82f6", fill=True, fill_color="#3b82f6", fill_opacity=0.6,
            tooltip=f"🏭 {ind['name']}",
        ).add_to(m)

    for kiln in all_src.get("kilns", [])[:5]:
        folium.CircleMarker(
            location=[kiln["lat"], kiln["lon"]], radius=5,
            color="#fb923c", fill=True, fill_color="#fb923c", fill_opacity=0.7,
            tooltip=f"🧱 {kiln['name']}",
        ).add_to(m)

    # Query center
    folium.CircleMarker(
        location=[lat, lon], radius=8,
        color="white", weight=3, fill=True, fill_color="#000", fill_opacity=0.9,
    ).add_to(m)

    folium.Circle(
        location=[lat, lon], radius=radius_km * 1000,
        color="#60a5fa", weight=2, fill=False, dash_array="5, 5",
    ).add_to(m)

    folium.LayerControl().add_to(m)

    # Legend
    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 10px; z-index: 1000;
                background: rgba(15,23,42,0.95); padding: 12px 16px; border-radius: 8px;
                font-size: 11px; color: #e2e8f0; font-family: system-ui; border: 1px solid #334155;">
        <div style="font-weight: 700; margin-bottom: 8px;">AQI Categories</div>
        <div><span style="color: #22c55e;">●</span> Good (0-30)</div>
        <div><span style="color: #84cc16;">●</span> Satisfactory (31-60)</div>
        <div><span style="color: #eab308;">●</span> Moderate (61-90)</div>
        <div><span style="color: #f97316;">●</span> Poor (91-120)</div>
        <div><span style="color: #ef4444;">●</span> Very Poor (121-250)</div>
        <div><span style="color: #b91c1c;">●</span> Severe (>250)</div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    st_folium(m, width=None, height=500, returned_objects=[])

    # Station ranking table
    if not aq_summary.empty:
        st.markdown("**Station Ranking**")
        ranking = aq_summary.sort_values("mean", ascending=False)[["station_name", "mean", "max"]].head(10)
        ranking.columns = ["Station", "Mean", "Peak"]
        ranking["Category"] = ranking["Mean"].apply(lambda x: get_aqi_category(x)[0])
        st.dataframe(ranking, use_container_width=True, hide_index=True)


# ── Query Catalog ────────────────────────────────────────────────────────────

CATEGORIES = {
    "Current Conditions": [
        ("What is the air quality right now?", "conditions"),
        ("Which stations are worst right now?", "spatial"),
        ("Better or worse than yesterday?", "conditions"),
    ],
    "Satellite Data": [
        ("Show TROPOMI NO2 and fire hotspots", "satellite"),
        ("Are there active stubble fires?", "satellite"),
        ("Ground vs satellite - what do they show?", "satellite"),
        ("Show regional pollution from space", "satellite"),
    ],
    "Sources & Attribution": [
        ("What are the main pollution sources?", "attribution"),
        ("Traffic vs industry vs dust breakdown", "attribution"),
        ("Which industrial clusters contribute most?", "attribution"),
    ],
    "Power Plants": [
        ("Show thermal power plants on satellite", "power_plants"),
        ("Coal plants within 100km?", "power_plants"),
        ("Power plant contribution to pollution", "attribution"),
    ],
    "Wind & Transport": [
        ("Where is pollution coming from?", "wind"),
        ("What sources are upwind?", "wind"),
        ("Show wind patterns and transport", "wind"),
    ],
    "Why Is It Bad?": [
        ("Why is PM2.5 high right now?", "why_bad"),
        ("Is there atmospheric stagnation?", "why_bad"),
        ("Is this a stubble burning episode?", "why_bad"),
        ("Why is night worse than afternoon?", "why_bad"),
    ],
    "Health & Safety": [
        ("Is outdoor exercise safe?", "health"),
        ("Should schools limit outdoor activity?", "health"),
        ("What mask grade is needed?", "health"),
    ],
    "Interventions": [
        ("30% traffic cut - what's the impact?", "intervention"),
        ("Odd-even scheme effect estimate", "intervention"),
        ("Best intervention for fastest relief?", "intervention"),
        ("What to reach 'Moderate' AQI?", "intervention"),
    ],
    "Trends": [
        ("Air quality over past week", "trends"),
        ("Diurnal pattern - worst hours?", "trends"),
        ("Weekend vs weekday pattern", "trends"),
    ],
}

# ── Sidebar ──────────────────────────────────────────────────────────────────

# Category icons for visual distinction
CAT_ICONS = {
    "Current Conditions": "📊",
    "Satellite Data": "🛰️",
    "Sources & Attribution": "🏭",
    "Power Plants": "⚡",
    "Wind & Transport": "🌬️",
    "Why Is It Bad?": "❓",
    "Health & Safety": "🏥",
    "Interventions": "🔧",
    "Trends": "📈",
}

if "analyzed" not in st.session_state:
    st.session_state.analyzed = False
    st.session_state.query = ""
    st.session_state.viz_type = "conditions"

# Custom question input at top
st.sidebar.markdown("#### 💬 Ask a Question")
custom = st.sidebar.text_input("question", placeholder="Type your question...", label_visibility="collapsed")
if st.sidebar.button("Ask", type="primary", use_container_width=True) and custom.strip():
    st.session_state.analyzed = True
    st.session_state.query = custom
    st.session_state.viz_type = "conditions"

st.sidebar.markdown("---")
st.sidebar.markdown("#### 📋 Sample Questions")

# Collapsible categories
for cat, queries in CATEGORIES.items():
    icon = CAT_ICONS.get(cat, "📌")
    with st.sidebar.expander(f"{icon} {cat}", expanded=False):
        for i, (q, vtype) in enumerate(queries):
            if st.button(q, key=f"q_{cat}_{i}", use_container_width=True):
                st.session_state.analyzed = True
                st.session_state.query = q
                st.session_state.viz_type = vtype

st.sidebar.markdown("---")
st.sidebar.markdown("#### ⚙️ Settings")
c1, c2 = st.sidebar.columns(2)
lat = c1.number_input("Lat", value=28.6289, format="%.4f", step=0.01)
lon = c2.number_input("Lon", value=77.2405, format="%.4f", step=0.01)
radius_km = st.sidebar.slider("Radius (km)", 1, 50, 20)
pollutant = st.sidebar.selectbox("Pollutant", ["PM2.5", "PM10", "NO2", "SO2", "O3", "CO"])
time_opt = st.sidebar.selectbox("Window", ["Last 24h", "Last 7d", "Last 30d"])
tile_choice = st.sidebar.selectbox("Map tiles", list(TILES.keys()))

now = datetime(2025, 12, 23, 23, 0)
deltas = {"Last 24h": 1, "Last 7d": 7, "Last 30d": 30}
t0 = (now - timedelta(days=deltas[time_opt])).isoformat()
t1 = now.isoformat()

# ── Main Panel ───────────────────────────────────────────────────────────────

if not st.session_state.analyzed:
    st.markdown("""
    <div style="display: flex; flex-direction: column; align-items: center; justify-content: center;
                height: 60vh; text-align: center;">
        <div style="font-size: 3rem; margin-bottom: 16px;">🌫️</div>
        <h1 style="font-size: 2.2rem; font-weight: 700; margin-bottom: 12px; color: #f1f5f9;">
            AQ-GPT Delhi-NCR
        </h1>
        <p style="font-size: 1.1rem; color: #94a3b8; max-width: 500px; line-height: 1.6;">
            AI-powered air quality analysis for Delhi-NCR region.<br>
            Select a question from the sidebar or type your own.
        </p>
        <div style="margin-top: 24px; padding: 16px 24px; background: #1e293b; border-radius: 8px;
                    border: 1px solid #334155;">
            <div style="font-size: 0.8rem; color: #64748b; margin-bottom: 8px;">DATA SOURCES</div>
            <div style="display: flex; gap: 12px; flex-wrap: wrap; justify-content: center;">
                <span style="color: #60a5fa;">📍 15 Ground Stations</span>
                <span style="color: #c084fc;">🛰️ TROPOMI NO2</span>
                <span style="color: #f59e0b;">🔥 VIIRS Fires</span>
                <span style="color: #4ade80;">🌬️ Meteorology</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

user_query = st.session_state.query
viz_type = st.session_state.viz_type

st.markdown(f"**{user_query}**")

with st.spinner("Analyzing..."):
    answer, tool_calls, confidence = llm.query(user_query, lat, lon, radius_km, pollutant, t0, t1, viz_type)

# LLM Answer
st.markdown(answer)

# Visualization
st.markdown("---")

if viz_type == "conditions":
    render_current_conditions(lat, lon, radius_km, pollutant, t0, t1)
elif viz_type == "attribution":
    render_source_attribution(lat, lon, radius_km, pollutant, t0, t1)
elif viz_type == "power_plants":
    render_power_plants_map(lat, lon, radius_km, tile_choice)
elif viz_type == "wind":
    render_wind_transport(lat, lon, radius_km, pollutant, t0, t1, tile_choice)
elif viz_type == "health":
    render_health_advisory(lat, lon, radius_km, pollutant, t0, t1)
elif viz_type == "why_bad":
    render_why_bad(lat, lon, radius_km, pollutant, t0, t1)
elif viz_type == "intervention":
    render_intervention_analysis(lat, lon, radius_km, pollutant, t0, t1)
elif viz_type == "trends":
    render_trends(lat, lon, radius_km, pollutant, t0, t1)
elif viz_type == "spatial":
    render_spatial_map(lat, lon, radius_km, pollutant, t0, t1, tile_choice)
elif viz_type == "satellite":
    render_satellite_data(lat, lon, radius_km, pollutant, t0, t1, tile_choice)

# Evidence trace
st.markdown("---")
with st.expander(f"Evidence — {len(tool_calls)} API calls"):
    total_ms = sum(tc["time_ms"] for tc in tool_calls)
    rows = ""
    for tc in tool_calls:
        fn = tc["function"]
        args = ", ".join(f"{k}={v}" for k, v in tc["args"].items())[:60]
        rows += f"<tr><td><code>{fn}</code></td><td>{args}</td><td style='text-align:right'>{tc['time_ms']}ms</td></tr>\n"
    rows += f"<tr style='font-weight:600;border-top:1px solid #334155'><td colspan='2' style='text-align:right'>Total</td><td style='text-align:right'>{total_ms}ms</td></tr>"
    st.markdown(f'<table class="trace-tbl"><tr><th>Function</th><th>Args</th><th style="text-align:right">Time</th></tr>{rows}</table>', unsafe_allow_html=True)

    st.markdown("**Confidence**")
    for comp, level in confidence["components"].items():
        pct = {"high": 1.0, "moderate": 0.6, "low": 0.3, "none": 0.05}[level]
        st.progress(pct, text=f"{comp.replace('_', ' ').title()}: {level}")

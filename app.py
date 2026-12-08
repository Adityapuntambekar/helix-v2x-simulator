"""
HELIX Dashboard — Emergency Vehicle V2X Path-Clearing System
Streamlit visualization for the full HELIX pipeline:

  noisy IMU + GPS -> Kalman Fusion -> Geofence trigger -> V2X SRM -> RSU grant/decision

Run with (from the project root, e.g. helix_v2x_simulator/):
    streamlit run app.py

Data sources (generate first via `python examples/run_full_pipeline.py`):
    examples/helix_pipeline_log.csv   -- per-tick fused state + errors + geofence state
    examples/helix_events_log.csv     -- discrete geofence/RSU grant-decision events
    examples/helix_intersections.csv  -- static intersection geometry
"""

import math
import os
import time

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="HELIX — V2X Path-Clearing Dashboard", layout="wide", page_icon="🚑")

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(DATA_DIR, "examples", "helix_pipeline_log.csv")
EVENTS_PATH = os.path.join(DATA_DIR, "examples", "helix_events_log.csv")
IX_PATH = os.path.join(DATA_DIR, "examples", "helix_intersections.csv")


@st.cache_data
def load_data(_mtimes):
    # _mtimes is part of the cache key: regenerating the CSVs (e.g. after a
    # route change) invalidates the cache instead of showing stale data.
    df = pd.read_csv(LOG_PATH)
    events = pd.read_csv(EVENTS_PATH)
    ix = pd.read_csv(IX_PATH)
    return df, events, ix


if not os.path.exists(LOG_PATH):
    st.error(
        "No pipeline log found. Run `python examples/run_full_pipeline.py` from the "
        "project root first to generate the CSV logs."
    )
    st.stop()

df, events, ix_df = load_data(tuple(os.path.getmtime(p) for p in (LOG_PATH, EVENTS_PATH, IX_PATH)))
ix_df["intersection_id"] = ix_df["intersection_id"].astype(int)
events["intersection_id"] = events["intersection_id"].astype(int)

STATE_COLORS = {"IDLE": "#4b5563", "APPROACH": "#f59e0b", "PREEMPT": "#ef4444", "EXIT_CLEARED": "#10b981"}

# ---------- Sidebar ----------
st.sidebar.title("🚑 HELIX Control")
st.sidebar.markdown("**System HELIX** — Emergency Vehicle V2X Path-Clearing")

max_t = float(df["t"].max())
playback_mode = st.sidebar.radio("Mode", ["Scrub timeline", "Auto-play"], index=0)

if "sim_t" not in st.session_state:
    st.session_state.sim_t = max_t

if playback_mode == "Auto-play":
    speed_mult = st.sidebar.slider("Playback speed (x realtime)", 1, 20, 8)
    play = st.sidebar.toggle("▶ Play", value=False)
else:
    play = False

if playback_mode == "Scrub timeline":
    sim_t = st.sidebar.slider("Time (s)", 0.0, max_t, st.session_state.sim_t, step=0.1)
    st.session_state.sim_t = sim_t
else:
    sim_t = st.session_state.sim_t

show_raw_gps = st.sidebar.checkbox("Show raw GPS trace", value=True)
show_true = st.sidebar.checkbox("Show ground-truth trace", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Legend**\n\n"
    "🟢 IDLE  🟠 APPROACH (≤300m)  🔴 PREEMPT (≤120m)  🟩 EXIT_CLEARED"
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Pipeline: MPU6050+NEO-6M sim → Extended Kalman Filter → GeofenceEngine → "
    "V2X SRM → MockRSU grant/deny. Swap simulated sensors for live ESP32 serial "
    "data without changing this dashboard."
)

idx = (df["t"] - sim_t).abs().idxmin()
current = df.loc[idx]
elapsed_events = events[events["t"] <= sim_t]

# ---------- Header KPIs ----------
st.title("HELIX — Emergency Vehicle V2X Path-Clearing System")
st.caption("ESP32 · IMU+GPS Sensor Fusion (Kalman Filter) · V2X BSM/SRM Messaging · Geofenced Signal Preemption")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Speed", f"{current.fused_speed_mps*3.6:.1f} km/h")
k2.metric("Heading", f"{current.fused_heading_deg:.0f}°")
prev_row = df.loc[max(idx - 1, 0)]
k3.metric("Position uncertainty (1σ)", f"{current.pos_uncertainty_m:.2f} m",
          delta=f"{current.pos_uncertainty_m - prev_row.pos_uncertainty_m:+.3f} m/tick",
          delta_color="inverse")
k4.metric("Fused position error vs truth", f"{current.fused_error_m:.2f} m")
gps_status = "🔴 DROPOUT" if current.in_dropout_zone else "🟢 LOCKED"
k5.metric("GPS status", gps_status,
          delta=f"{current.gps_dropout_s:.1f}s since fix" if current.gps_dropout_s > 0.5 else None)

active_states = []
for _, row in ix_df.iterrows():
    ix_id = int(row.intersection_id)
    col = f"geofence_state_ix{ix_id}"
    if col in current.index:
        active_states.append((ix_id, current[col]))

if active_states:
    state_cols = st.columns(len(active_states))
    for c, (ix_id, state) in zip(state_cols, active_states):
        color = STATE_COLORS.get(state, "#4b5563")
        c.markdown(
            f"<div style='padding:10px;border-radius:8px;background:{color}22;border:1px solid {color};'>"
            f"<b>Intersection {ix_id}</b><br><span style='color:{color};font-size:1.3em;font-weight:700'>{state}</span></div>",
            unsafe_allow_html=True,
        )

st.markdown("---")

# ---------- Map + telemetry ----------
map_col, telem_col = st.columns([2, 1])

with map_col:
    st.subheader("Live Position — Raw GPS vs Kalman-Fused Track")
    fig_map = go.Figure()
    hist = df[df["t"] <= sim_t]

    # NOTE: go.Scattermapbox / layout.mapbox were removed in Plotly 6+ in favor
    # of the MapLibre-backed go.Scattermap / layout.map (same styles/keys,
    # no Mapbox account needed). Using the newer API here for forward compat.
    if show_true:
        fig_map.add_trace(go.Scattermap(
            lat=hist.true_lat, lon=hist.true_lon, mode="lines",
            line=dict(width=2, color="#9ca3af"), name="Ground truth", opacity=0.6,
        ))
    if show_raw_gps:
        gps_pts = hist.dropna(subset=["raw_gps_lat"])
        fig_map.add_trace(go.Scattermap(
            lat=gps_pts.raw_gps_lat, lon=gps_pts.raw_gps_lon, mode="markers",
            marker=dict(size=6, color="#f59e0b"), name="Raw GPS fixes",
        ))
    fig_map.add_trace(go.Scattermap(
        lat=hist.fused_lat, lon=hist.fused_lon, mode="lines",
        line=dict(width=4, color="#2563eb"), name="Kalman-fused track",
    ))
    fig_map.add_trace(go.Scattermap(
        lat=[current.fused_lat], lon=[current.fused_lon], mode="markers",
        marker=dict(size=16, color="#dc2626", symbol="circle"), name="Ambulance (now)",
    ))
    def _ring(lat0, lon0, radius_m, n=72):
        lats, lons = [], []
        for k in range(n + 1):
            a = 2 * math.pi * k / n
            lats.append(lat0 + math.degrees(radius_m * math.cos(a) / 6371000.0))
            lons.append(lon0 + math.degrees(radius_m * math.sin(a) /
                                            (6371000.0 * math.cos(math.radians(lat0)))))
        return lats, lons

    for _, row in ix_df.iterrows():
        for radius_col, dash_color in (("approach_radius_m", "#f59e0b"), ("preempt_radius_m", "#ef4444")):
            if radius_col in row.index:
                rl, rn = _ring(row.lat, row.lon, row[radius_col])
                fig_map.add_trace(go.Scattermap(
                    lat=rl, lon=rn, mode="lines", line=dict(width=1, color=dash_color),
                    opacity=0.5, hoverinfo="skip", showlegend=False,
                ))

    for _, row in ix_df.iterrows():
        ix_id = int(row.intersection_id)
        col = f"geofence_state_ix{ix_id}"
        state = current[col] if col in current.index else "IDLE"
        color = STATE_COLORS.get(state, "#4b5563")
        fig_map.add_trace(go.Scattermap(
            lat=[row.lat], lon=[row.lon], mode="markers+text",
            marker=dict(size=18, color=color, symbol="circle"),
            text=[f"IX{ix_id}"], textposition="top center",
            name=f"IX{ix_id}: {row['name']}" if "name" in row.index else f"Intersection {ix_id}",
        ))

    fig_map.update_layout(
        map=dict(style="open-street-map", zoom=15,
                 center=dict(lat=current.fused_lat, lon=current.fused_lon)),
        margin=dict(l=0, r=0, t=0, b=0), height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_map, use_container_width=True)

with telem_col:
    st.subheader("Filter Confidence")
    hist_short = df[df["t"] <= sim_t].tail(300)
    fig_unc = go.Figure()
    fig_unc.add_trace(go.Scatter(x=hist_short.t, y=hist_short.pos_uncertainty_m,
                                  mode="lines", fill="tozeroy",
                                  line=dict(color="#2563eb"), name="1σ uncertainty (m)"))
    dropout_mask = hist_short.in_dropout_zone
    if dropout_mask.any():
        fig_unc.add_vrect(
            x0=hist_short[dropout_mask].t.min(), x1=hist_short[dropout_mask].t.max(),
            fillcolor="red", opacity=0.12, line_width=0, annotation_text="GPS dropout",
        )
    fig_unc.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10),
                           xaxis_title="t (s)", yaxis_title="meters")
    st.plotly_chart(fig_unc, use_container_width=True)

    st.subheader("Speed & Heading")
    fig_th = make_subplots(specs=[[{"secondary_y": True}]])
    fig_th.add_trace(go.Scatter(x=hist_short.t, y=hist_short.fused_speed_mps * 3.6,
                                 name="Speed (km/h)", line=dict(color="#dc2626")), secondary_y=False)
    fig_th.add_trace(go.Scatter(x=hist_short.t, y=hist_short.fused_heading_deg,
                                 name="Heading (°)", line=dict(color="#7c3aed", dash="dot")), secondary_y=True)
    fig_th.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_th, use_container_width=True)

st.markdown("---")

# ---------- Filter accuracy comparison ----------
st.subheader("Why Fusion Matters: Fused Error vs Raw GPS Error")
c1, c2 = st.columns([2, 1])

with c1:
    fig_err = go.Figure()
    fig_err.add_trace(go.Scatter(x=df.t, y=df.fused_error_m, name="Kalman-fused error (m)",
                                  line=dict(color="#2563eb")))
    valid_gps = df.dropna(subset=["raw_gps_error_m"])
    fig_err.add_trace(go.Scatter(x=valid_gps.t, y=valid_gps.raw_gps_error_m, name="Raw GPS fix error (m)",
                                  mode="markers", marker=dict(color="#f59e0b", size=5)))
    dropout_rows = df[df.in_dropout_zone]
    if len(dropout_rows):
        fig_err.add_vrect(x0=dropout_rows.t.min(), x1=dropout_rows.t.max(),
                           fillcolor="red", opacity=0.1, line_width=0,
                           annotation_text="GPS dropout zone (dead-reckoning only)")
    fig_err.add_vline(x=sim_t, line_dash="dash", line_color="gray")
    fig_err.update_layout(height=340, xaxis_title="t (s)", yaxis_title="Position error vs ground truth (m)",
                           margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig_err, use_container_width=True)

with c2:
    mean_fused = df.fused_error_m.mean()
    mean_gps = valid_gps.raw_gps_error_m.mean()
    improvement = (1 - mean_fused / mean_gps) * 100 if mean_gps > 0 else 0
    st.metric("Mean fused error", f"{mean_fused:.2f} m")
    st.metric("Mean raw GPS error", f"{mean_gps:.2f} m")
    st.metric("Net improvement", f"{improvement:.1f}%")
    dz_max = df[df.in_dropout_zone].pos_uncertainty_m.max() if df.in_dropout_zone.any() else 0
    st.metric("Peak uncertainty during dropout", f"{dz_max:.2f} m")
    st.caption(
        "During the simulated GPS dropout (underpass), the filter falls back to "
        "IMU dead-reckoning — position uncertainty grows smoothly instead of the "
        "track jumping or freezing, then snaps back tight the moment GPS reacquires."
    )

st.markdown("---")

# ---------- V2X message / RSU decision log ----------
st.subheader("V2X Message Log — Geofence Triggers & RSU Preemption Decisions")
log_col, chart_col = st.columns([2, 1])

with log_col:
    display_events = elapsed_events.copy()
    if len(display_events):
        display_events = display_events.rename(columns={
            "t": "Time (s)", "intersection_id": "Intersection", "state": "Geofence State",
            "distance_m": "Distance (m)", "lane_id": "Inbound Lane", "request_id": "Request ID",
            "result": "RSU Decision",
        })
        display_events["Distance (m)"] = display_events["Distance (m)"].round(1)
        st.dataframe(
            display_events[["Time (s)", "Intersection", "Geofence State", "Distance (m)",
                             "Inbound Lane", "Request ID", "RSU Decision"]]
            .sort_values("Time (s)", ascending=False),
            use_container_width=True, height=340,
        )
    else:
        st.info("No geofence events yet at this point in the timeline.")

with chart_col:
    if len(events):
        result_counts = events.result.value_counts()
        fig_pie = go.Figure(data=[go.Pie(
            labels=result_counts.index, values=result_counts.values,
            marker=dict(colors=["#10b981" if r == "GRANTED" else "#ef4444" for r in result_counts.index]),
            hole=0.5,
        )])
        fig_pie.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                               title="RSU Decisions (full run)")
        st.plotly_chart(fig_pie, use_container_width=True)

st.caption(
    "Pipeline stages: fused (lat, lon, heading) feeds GeofenceEngine.update() every tick → "
    "state transition (IDLE→APPROACH→PREEMPT→EXIT_CLEARED) constructs a J2735-style SRM → "
    "MockRSU validates role, distance, speed plausibility, bearing/lane consistency, and "
    "siren+lightbar active-response status before granting or denying preemption."
)

# ---------- Auto-play loop ----------
if playback_mode == "Auto-play" and play:
    next_t = sim_t + 0.5 * speed_mult
    if next_t > max_t:
        next_t = 0.0
    st.session_state.sim_t = next_t
    time.sleep(0.3)
    st.rerun()
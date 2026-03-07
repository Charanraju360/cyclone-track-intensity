"""
Track Prediction Page
Uses CNN-LSTM model via FastAPI backend.
Displays a cartopy map image of the predicted cyclone track.
"""

import streamlit as st
import requests
from PIL import Image
import io
import json
import os

API_BASE = os.environ.get("API_BASE_URL", "https://cyclone-track-intensity.onrender.com")


def show():
    st.markdown("# 🗺️ Cyclone Track Prediction")
    st.markdown(
        '<div class="info-box">Predict future track positions using a CNN-LSTM deep learning model '
        'trained on IBTrACS NI Basin data (1900–2024). Enter the current cyclone state below.</div>',
        unsafe_allow_html=True
    )

    # ── Input Form ─────────────────────────────────────────────────────────
    col_left, col_right = st.columns([1, 1.6])

    with col_left:
        st.markdown('<div class="section-header">📍 Current Position</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            lat = st.number_input("Latitude (°N)", min_value=0.0, max_value=40.0,
                                  value=10.0, step=0.1, format="%.1f",
                                  help="Current cyclone center latitude (0–40°N)")
        with c2:
            lon = st.number_input("Longitude (°E)", min_value=40.0, max_value=110.0,
                                  value=80.0, step=0.1, format="%.1f",
                                  help="Current cyclone center longitude (40–110°E)")

        st.markdown('<div class="section-header">🌊 Cyclone Parameters</div>', unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            dist2land = st.number_input("Dist to Land (km)", min_value=0.0,
                                        value=200.0, step=10.0, format="%.0f")
            storm_speed = st.number_input("Storm Speed (kts)", min_value=0.0,
                                          max_value=60.0, value=10.0, step=0.5, format="%.1f")
        with c4:
            storm_dir = st.number_input("Storm Direction (°)", min_value=0.0,
                                        max_value=360.0, value=330.0, step=5.0, format="%.0f")
            landfall = st.number_input("Landfall (km)", min_value=0.0,
                                       value=0.0, step=10.0, format="%.0f")

        st.markdown('<div class="section-header">📅 Temporal & Basin</div>', unsafe_allow_html=True)
        c5, c6 = st.columns(2)
        with c5:
            month = st.selectbox("Month", list(range(1, 13)),
                                 index=10, format_func=lambda m: [
                                     "Jan","Feb","Mar","Apr","May","Jun",
                                     "Jul","Aug","Sep","Oct","Nov","Dec"][m-1])
            subbasin = st.selectbox("Sub-basin", ["BB", "AS"],
                                    format_func=lambda x: "Bay of Bengal" if x == "BB" else "Arabian Sea")
        with c6:
            steps = st.slider("Forecast Steps (×6 hr)", min_value=4, max_value=40,
                              value=12, step=2, help="Each step = 6 hours")
            model_type = st.selectbox("Model", ["CNN-LSTM", "LSTM"])

        cyclone_name = st.text_input("Cyclone Name (optional)", value="CYCLONE",
                                     max_chars=20).upper()

        st.markdown("")
        run = st.button("🚀 Predict Track", use_container_width=True)

    # ── Output Panel ───────────────────────────────────────────────────────
    with col_right:
        st.markdown('<div class="section-header">🗺️ Predicted Track Map</div>',
                    unsafe_allow_html=True)

        if run:
            params = dict(
                lat=lat, lon=lon, subbasin=subbasin,
                dist2land=dist2land, storm_speed=storm_speed,
                landfall=landfall, storm_dir=storm_dir,
                month=month, steps=steps,
                cyclone_name=cyclone_name, model_type=model_type
            )

            # 1. Fetch map image
            with st.spinner(f"Running {model_type} model for {steps} steps ({steps*6} hrs)…"):
                try:
                    resp = requests.get(
                        f"{API_BASE}/predict/track/plot",
                        params=params, timeout=120
                    )
                    if resp.status_code == 200:
                        img = Image.open(io.BytesIO(resp.content))
                        st.image(img,caption=f"Cyclone {cyclone_name} — {model_type} predicted track ({steps*6} hr forecast)")
                    else:
                        st.error(f"API error {resp.status_code}: {resp.text[:300]}")
                        return
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot connect to the backend API. Make sure it is running.")
                    _show_local_demo(lat, lon, steps, cyclone_name, model_type)
                    return

            # 2. Fetch JSON for table
            try:
                resp2 = requests.post(
                    f"{API_BASE}/predict/track",
                    json=params, timeout=120
                )
                if resp2.status_code == 200:
                    data = resp2.json()
                    track = data.get("predicted_track", [])

                    st.markdown('<div class="section-header">📊 Track Data Table</div>',
                                unsafe_allow_html=True)
                    c_m, c_k = st.columns(2)
                    with c_m:
                        st.metric("Total Forecast", f"{steps * 6} hrs")
                    with c_k:
                        if track:
                            st.metric("Final Position",
                                      f"{track[-1]['lat']:.1f}°N, {track[-1]['lon']:.1f}°E")

                    import pandas as pd
                    df = pd.DataFrame(track)
                    df["time_hrs"] = df["step"] * 6
                    df["lat"] = df["lat"].round(2)
                    df["lon"] = df["lon"].round(2)
                    df = df.rename(columns={
                        "step": "Step", "time_hrs": "Time (hrs)",
                        "lat": "Latitude (°N)", "lon": "Longitude (°E)"
                    })[["Step", "Time (hrs)", "Latitude (°N)", "Longitude (°E)"]]
                    st.dataframe(df, use_container_width=True, hide_index=True)
            except Exception:
                pass

        else:
            st.markdown("""
            <div style='background:#0d1b2a; border:2px dashed #2d6a9f; border-radius:12px;
                        padding:40px; text-align:center; color:#6a8fa8; margin-top:20px'>
                <div style='font-size:3rem'>🗺️</div>
                <div style='font-size:1.1rem; margin-top:12px'>Fill in the parameters and click<br>
                <b style='color:#5dade2'>🚀 Predict Track</b> to generate the forecast map</div>
                <div style='font-size:0.85rem; margin-top:12px; color:#4a6a80'>
                CNN-LSTM model | IBTrACS NI Basin | 6-hr steps
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Model Info ─────────────────────────────────────────────────────────
    with st.expander("ℹ️ About the Track Model"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
            **Architecture (CNN-LSTM)**
            - Conv1D (64 filters) → MaxPool
            - Conv1D (32 filters) → MaxPool
            - LSTM (64) → LSTM (32) → LSTM (16) → LSTM (8)
            - Dense (1) — output lat or lon

            Two separate models: one for latitude, one for longitude.
            """)
        with c2:
            st.markdown("""
            **Input Features** (13 total)
            - LAT, LON (current position)
            - NUMBER, SUBBASIN, DIST2LAND
            - STORM_SPEED, LANDFALL, STORM_DIR
            - ANGLE, DISTANCE_KM, TIME_DIFFERENCE
            - MONTH, SEASON

            Features are StandardScaler-normalized before inference.
            """)


def _show_local_demo(lat, lon, steps, cyclone_name, model_type):
    """Show a demo plot when backend is not available."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import io

    st.warning("📌 Showing demo plot — connect backend for real predictions.")
    # Simple linear extrapolation demo
    pred_lats = [lat + i * 0.8 for i in range(1, steps + 1)]
    pred_lons = [lon - i * 0.4 for i in range(1, steps + 1)]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([lon] + pred_lons, [lat] + pred_lats, 'bo-', linewidth=2)
    ax.plot(lon, lat, 'g^', markersize=12, label='Start')
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(f"Cyclone {cyclone_name} — Demo Track (not real prediction)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close()
    buf.seek(0)
    st.image(buf)
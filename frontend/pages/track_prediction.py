"""Track Prediction Page — with cycling Load Sample Data button."""

import streamlit as st
import requests
from PIL import Image
import io
import os

API_BASE = os.environ.get("API_BASE_URL", "https://cyclone-track-intensity.onrender.com/")

TRACK_SAMPLES = [
    {"label": "MICHAUNG 2023 — Bay of Bengal (Dec, SCS)",
     "lat": 8.5,  "lon": 84.0,  "subbasin": "BB", "dist2land": 650, "storm_speed": 6.0,
     "storm_dir": 340, "landfall": 0, "month": 12, "steps": 16, "cyclone_name": "MICHAUNG"},
    {"label": "BIPARJOY 2023 — Arabian Sea (Jun, VSCS)",
     "lat": 13.5, "lon": 65.0,  "subbasin": "AS", "dist2land": 800, "storm_speed": 8.0,
     "storm_dir": 15,  "landfall": 0, "month": 6,  "steps": 20, "cyclone_name": "BIPARJOY"},
    {"label": "MOCHA 2023 — Bay of Bengal (May, ESCS)",
     "lat": 10.0, "lon": 88.0,  "subbasin": "BB", "dist2land": 900, "storm_speed": 10.0,
     "storm_dir": 355, "landfall": 0, "month": 5,  "steps": 16, "cyclone_name": "MOCHA"},
    {"label": "TAUKTAE 2021 — Arabian Sea (May, ESCS)",
     "lat": 8.0,  "lon": 73.5,  "subbasin": "AS", "dist2land": 400, "storm_speed": 9.0,
     "storm_dir": 10,  "landfall": 0, "month": 5,  "steps": 20, "cyclone_name": "TAUKTAE"},
    {"label": "MANDOUS 2022 — Bay of Bengal (Dec, SCS)",
     "lat": 9.0,  "lon": 83.5,  "subbasin": "BB", "dist2land": 550, "storm_speed": 7.0,
     "storm_dir": 320, "landfall": 0, "month": 12, "steps": 14, "cyclone_name": "MANDOUS"},
    {"label": "AMPHAN 2020 — Bay of Bengal (May, SuCS)",
     "lat": 10.5, "lon": 85.5,  "subbasin": "BB", "dist2land": 950, "storm_speed": 11.0,
     "storm_dir": 350, "landfall": 0, "month": 5,  "steps": 18, "cyclone_name": "AMPHAN"},
    {"label": "FANI 2019 — Bay of Bengal (Apr, ESCS)",
     "lat": 8.0,  "lon": 86.0,  "subbasin": "BB", "dist2land": 850, "storm_speed": 9.5,
     "storm_dir": 340, "landfall": 0, "month": 4,  "steps": 20, "cyclone_name": "FANI"},
    {"label": "GAJA 2018 — Bay of Bengal (Nov, SCS)",
     "lat": 9.5,  "lon": 82.0,  "subbasin": "BB", "dist2land": 500, "storm_speed": 8.0,
     "storm_dir": 300, "landfall": 0, "month": 11, "steps": 14, "cyclone_name": "GAJA"},
]

def show():
    st.markdown("# 🗺️ Cyclone Track Prediction")
    st.markdown(
        '<div class="info-box">Predict future track positions using a CNN-LSTM deep learning model '
        'trained on IBTrACS NI Basin data (1900–2024). Enter the current cyclone state below.</div>',
        unsafe_allow_html=True
    )

    # ── Sample data cycling state ───────────────────────────────────────────
    if "track_sample_idx" not in st.session_state:
        st.session_state.track_sample_idx = 0
    if "track_fields" not in st.session_state:
        st.session_state.track_fields = {}

    col_left, col_right = st.columns([1, 1.6])

    with col_left:
        # ── Load Sample button ─────────────────────────────────────────────
        sb1, sb2 = st.columns([2, 1])
        with sb1:
            if st.button("📂 Load Sample Data", use_container_width=True):
                s = TRACK_SAMPLES[st.session_state.track_sample_idx % len(TRACK_SAMPLES)]
                st.session_state.track_fields = s
                st.session_state.track_sample_idx += 1
                st.rerun()
        with sb2:
            idx = st.session_state.track_sample_idx % len(TRACK_SAMPLES)
            st.markdown(
                f"<div style='padding:6px 0; color:#5dade2; font-size:0.78rem; text-align:center'>"
                f"Sample {idx + 1}/{len(TRACK_SAMPLES)}</div>",
                unsafe_allow_html=True
            )

        # Show which sample is loaded
        f = st.session_state.track_fields
        if f:
            st.markdown(
                f"<div style='background:#0d2137; border-left:3px solid #5dade2; "
                f"padding:6px 10px; border-radius:4px; font-size:0.8rem; color:#8ab4d4; margin-bottom:8px'>"
                f"📌 {f.get('label','')}</div>",
                unsafe_allow_html=True
            )

        # Helper: get value from loaded sample or default
        def fv(key, default):
            return f.get(key, default) if f else default

        st.markdown('<div class="section-header">📍 Current Position</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            lat = st.number_input("Latitude (°N)", min_value=0.0, max_value=40.0,
                                  value=float(fv("lat", 10.0)), step=0.1, format="%.1f")
        with c2:
            lon = st.number_input("Longitude (°E)", min_value=40.0, max_value=110.0,
                                  value=float(fv("lon", 80.0)), step=0.1, format="%.1f")

        st.markdown('<div class="section-header">🌊 Cyclone Parameters</div>', unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            dist2land   = st.number_input("Dist to Land (km)", min_value=0.0,
                                          value=float(fv("dist2land", 200.0)), step=10.0, format="%.0f")
            storm_speed = st.number_input("Storm Speed (kts)", min_value=0.0, max_value=60.0,
                                          value=float(fv("storm_speed", 10.0)), step=0.5, format="%.1f")
        with c4:
            storm_dir = st.number_input("Storm Direction (°)", min_value=0.0, max_value=360.0,
                                        value=float(fv("storm_dir", 330.0)), step=5.0, format="%.0f")
            landfall  = st.number_input("Landfall (km)", min_value=0.0,
                                        value=float(fv("landfall", 0.0)), step=10.0, format="%.0f")

        st.markdown('<div class="section-header">📅 Temporal & Basin</div>', unsafe_allow_html=True)
        c5, c6 = st.columns(2)
        month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        with c5:
            month_val = int(fv("month", 11))
            month = st.selectbox("Month", list(range(1,13)), index=month_val - 1,
                                 format_func=lambda m: month_names[m-1])
            subbasin_val = fv("subbasin", "BB")
            subbasin = st.selectbox("Sub-basin", ["BB","AS"],
                                    index=0 if subbasin_val == "BB" else 1,
                                    format_func=lambda x: "Bay of Bengal" if x=="BB" else "Arabian Sea")
        with c6:
            steps = st.slider("Forecast Steps (×6 hr)", min_value=4, max_value=40,
                              value=int(fv("steps", 12)), step=2)
            model_type = st.selectbox("Model", ["CNN-LSTM", "LSTM"])

        cyclone_name = st.text_input("Cyclone Name (optional)",
                                     value=fv("cyclone_name", "CYCLONE"),
                                     max_chars=20).upper()

        st.markdown("")
        run = st.button("🚀 Predict Track", use_container_width=True)

    # ── Output Panel ────────────────────────────────────────────────────────
    with col_right:
        st.markdown('<div class="section-header">🗺️ Predicted Track Map</div>', unsafe_allow_html=True)

        if run:
            params = dict(lat=lat, lon=lon, subbasin=subbasin,
                          dist2land=dist2land, storm_speed=storm_speed,
                          landfall=landfall, storm_dir=storm_dir,
                          month=month, steps=steps,
                          cyclone_name=cyclone_name, model_type=model_type)

            with st.spinner(f"Running {model_type} model — {steps} steps ({steps*6} hrs)…"):
                try:
                    resp = requests.get(f"{API_BASE}/predict/track/plot",
                                        params=params, timeout=120)
                    if resp.status_code == 200:
                        img = Image.open(io.BytesIO(resp.content))
                        st.image(img, caption=f"Cyclone {cyclone_name} — {model_type} predicted track ({steps*6} hr forecast)")
                    else:
                        st.error(f"API error {resp.status_code}: {resp.text[:300]}")
                        return
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot connect to backend.")
                    return

            try:
                resp2 = requests.post(f"{API_BASE}/predict/track", json=params, timeout=120)
                if resp2.status_code == 200:
                    data  = resp2.json()
                    track = data.get("predicted_track", [])
                    st.markdown('<div class="section-header">📊 Track Data Table</div>', unsafe_allow_html=True)
                    c_m, c_k = st.columns(2)
                    with c_m: st.metric("Total Forecast", f"{steps*6} hrs")
                    with c_k:
                        if track:
                            st.metric("Final Position", f"{track[-1]['lat']:.1f}°N, {track[-1]['lon']:.1f}°E")
                    import pandas as pd
                    df = pd.DataFrame(track)
                    df["time_hrs"] = df["step"] * 6
                    df["lat"] = df["lat"].round(2)
                    df["lon"] = df["lon"].round(2)
                    df = df.rename(columns={"step":"Step","time_hrs":"Time (hrs)",
                                            "lat":"Latitude (°N)","lon":"Longitude (°E)"}
                                   )[["Step","Time (hrs)","Latitude (°N)","Longitude (°E)"]]
                    st.dataframe(df, use_container_width=True, hide_index=True)
            except Exception:
                pass
        else:
            st.markdown("""
            <div style='background:#0d1b2a; border:2px dashed #2d6a9f; border-radius:12px;
                        padding:40px; text-align:center; color:#6a8fa8; margin-top:20px'>
                <div style='font-size:3rem'>🗺️</div>
                <div style='font-size:1.1rem; margin-top:12px'>Load a sample or enter parameters, then click<br>
                <b style='color:#5dade2'>🚀 Predict Track</b></div>
                <div style='font-size:0.85rem; margin-top:12px; color:#4a6a80'>
                CNN-LSTM model | IBTrACS NI Basin | 6-hr steps</div>
            </div>""", unsafe_allow_html=True)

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
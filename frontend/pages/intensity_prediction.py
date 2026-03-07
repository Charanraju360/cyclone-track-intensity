"""Intensity Prediction Page — with cycling Load Sample Data button."""

import streamlit as st
import requests
import os

API_BASE = os.environ.get("API_BASE_URL", "https://cyclone-track-intensity.onrender.com/")

# One sample per IMD category, covering all 7 types
INTENSITY_SAMPLES = [
    {"label": "⚪ Depression — weak low, Bay of Bengal",
     "lat": 12.0, "lon": 87.0, "dist2land": 400, "storm_speed": 3.0,
     "storm_dir": 280, "season": 2019, "month": 10, "subbasin": "BB",
     "nature": "DS", "known_pressure": 1004},   # ~20 kts → D

    {"label": "🟢 Deep Depression — strengthening, Bay of Bengal",
     "lat": 13.0, "lon": 85.0, "dist2land": 350, "storm_speed": 5.0,
     "storm_dir": 300, "season": 2021, "month": 10, "subbasin": "BB",
     "nature": "DS", "known_pressure": 998},    # ~30 kts → DD

    {"label": "🔵 Cyclonic Storm — JAWAD 2021, Bay of Bengal",
     "lat": 14.5, "lon": 84.0, "dist2land": 300, "storm_speed": 6.0,
     "storm_dir": 330, "season": 2021, "month": 12, "subbasin": "BB",
     "nature": "TS", "known_pressure": 992},    # ~40 kts → CS

    {"label": "🟤 Severe CS — MANDOUS 2022, Bay of Bengal",
     "lat": 11.5, "lon": 82.0, "dist2land": 400, "storm_speed": 7.0,
     "storm_dir": 310, "season": 2022, "month": 12, "subbasin": "BB",
     "nature": "TS", "known_pressure": 986},    # ~55 kts → SCS

    {"label": "🟡 Very Severe CS — BIPARJOY 2023, Arabian Sea",
     "lat": 16.0, "lon": 65.0, "dist2land": 600, "storm_speed": 8.5,
     "storm_dir": 15, "season": 2023, "month": 6,  "subbasin": "AS",
     "nature": "TS", "known_pressure": 968},    # ~75 kts → VSCS

    {"label": "🟠 Extremely Severe CS — MOCHA 2023, Bay of Bengal",
     "lat": 17.5, "lon": 90.5, "dist2land": 300, "storm_speed": 12.0,
     "storm_dir": 350, "season": 2023, "month": 5,  "subbasin": "BB",
     "nature": "TS", "known_pressure": 938},    # ~100 kts → ESCS

    {"label": "🔴 Super Cyclonic Storm — AMPHAN 2020, Bay of Bengal",
     "lat": 16.0, "lon": 86.5, "dist2land": 450, "storm_speed": 13.0,
     "storm_dir": 345, "season": 2020, "month": 5,  "subbasin": "BB",
     "nature": "TS", "known_pressure": 920},    # ~130 kts → SuCS

    {"label": "🔵 Cyclonic Storm — OCKHI 2017, Arabian Sea",
     "lat": 10.0, "lon": 72.0, "dist2land": 350, "storm_speed": 6.5,
     "storm_dir": 350, "season": 2017, "month": 12, "subbasin": "AS",
     "nature": "TS", "known_pressure": 990},    # ~40 kts → CS
]

def _cat_class(cat):
    if "Super" in cat:          return "cat-SuCS"
    if "Extremely" in cat:      return "cat-ESCS"
    if "Very Severe" in cat:    return "cat-VSCS"
    if "Severe" in cat:         return "cat-SCS"
    if "Cyclonic Storm" in cat: return "cat-CS"
    if "Deep" in cat:           return "cat-DD"
    return "cat-D"

def _cat_emoji(cat):
    if "Super" in cat:          return "🔴"
    if "Extremely" in cat:      return "🟠"
    if "Very Severe" in cat:    return "🟡"
    if "Severe" in cat:         return "🟤"
    if "Cyclonic Storm" in cat: return "🔵"
    if "Deep" in cat:           return "🟢"
    return "⚪"


def show():
    st.markdown("# 💨 Cyclone Intensity Prediction")
    st.markdown(
        '<div class="info-box">Predict maximum sustained wind speed using a Random Forest model '
        '(Test R²=0.90, MAE=4.0 kts) trained on IBTrACS NI Basin data.</div>',
        unsafe_allow_html=True
    )

    if "int_sample_idx" not in st.session_state:
        st.session_state.int_sample_idx = 0
    if "int_fields" not in st.session_state:
        st.session_state.int_fields = {}

    col_left, col_right = st.columns([1, 1.2])

    with col_left:
        sb1, sb2 = st.columns([2, 1])
        with sb1:
            if st.button("📂 Load Sample Data", use_container_width=True):
                s = INTENSITY_SAMPLES[st.session_state.int_sample_idx % len(INTENSITY_SAMPLES)]
                st.session_state.int_fields = s
                st.session_state.int_sample_idx += 1
                st.rerun()
        with sb2:
            idx = st.session_state.int_sample_idx % len(INTENSITY_SAMPLES)
            st.markdown(
                f"<div style='padding:6px 0; color:#5dade2; font-size:0.78rem; text-align:center'>"
                f"Sample {idx+1}/{len(INTENSITY_SAMPLES)}</div>",
                unsafe_allow_html=True
            )

        f = st.session_state.int_fields
        if f:
            st.markdown(
                f"<div style='background:#0d2137; border-left:3px solid #5dade2; "
                f"padding:6px 10px; border-radius:4px; font-size:0.8rem; color:#8ab4d4; margin-bottom:8px'>"
                f"📌 {f.get('label','')}</div>",
                unsafe_allow_html=True
            )

        def fv(key, default):
            return f.get(key, default) if f else default

        st.markdown('<div class="section-header">📍 Location</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            lat = st.number_input("Latitude (°N)", min_value=0.0, max_value=40.0,
                                  value=float(fv("lat", 14.5)), step=0.1, format="%.1f")
        with c2:
            lon = st.number_input("Longitude (°E)", min_value=40.0, max_value=110.0,
                                  value=float(fv("lon", 80.0)), step=0.1, format="%.1f")

        st.markdown('<div class="section-header">🌀 Storm Parameters</div>', unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            dist2land   = st.number_input("Dist to Land (km)", min_value=0.0,
                                          value=float(fv("dist2land", 200.0)), step=10.0, format="%.0f")
            storm_speed = st.number_input("Storm Speed (kts)", min_value=0.0, max_value=60.0,
                                          value=float(fv("storm_speed", 10.0)), step=0.5, format="%.1f")
        with c4:
            storm_dir = st.number_input("Storm Direction (°)", min_value=0.0, max_value=360.0,
                                        value=float(fv("storm_dir", 330.0)), step=5.0, format="%.0f")
            season    = st.number_input("Season (Year)", min_value=1842, max_value=2025,
                                        value=int(fv("season", 2023)), step=1)

        month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        c5, c6 = st.columns(2)
        with c5:
            month_val = int(fv("month", 11))
            month     = st.selectbox("Month", list(range(1,13)), index=month_val-1,
                                     format_func=lambda m: month_names[m-1])
            sub_val   = fv("subbasin", "BB")
            subbasin  = st.selectbox("Sub-basin", ["BB","AS"],
                                     index=0 if sub_val=="BB" else 1,
                                     format_func=lambda x: "Bay of Bengal" if x=="BB" else "Arabian Sea")
        with c6:
            nat_opts = ["TS","ET","DS","SS","NR"]
            nat_val  = fv("nature", "TS")
            nature   = st.selectbox("Storm Nature", nat_opts,
                                    index=nat_opts.index(nat_val) if nat_val in nat_opts else 0,
                                    format_func=lambda x: {"TS":"Tropical Storm","ET":"Extra-tropical",
                                        "DS":"Disturbance","SS":"Subtropical","NR":"Not Rated"}.get(x,x))
            use_pressure = st.checkbox("Provide pressure?",
                                       value=fv("known_pressure", None) is not None)

        known_pressure = None
        if use_pressure:
            default_pres = int(fv("known_pressure", 980)) if fv("known_pressure", None) else 980
            known_pressure = st.slider("Pressure (mb)", min_value=880, max_value=1020,
                                       value=default_pres, step=1)

        st.markdown("")
        run = st.button("🔮 Predict Intensity", use_container_width=True)

    with col_right:
        st.markdown('<div class="section-header">🌀 Prediction Output</div>', unsafe_allow_html=True)

        if run:
            payload = {"lat": lat, "lon": lon, "dist2land": dist2land,
                       "storm_speed": storm_speed, "storm_dir": storm_dir,
                       "season": int(season), "month": month,
                       "subbasin": subbasin, "nature": nature,
                       "known_pressure": known_pressure}

            with st.spinner("Running Random Forest model…"):
                try:
                    resp = requests.post(f"{API_BASE}/predict/intensity",
                                         json=payload, timeout=180)
                    if resp.status_code != 200:
                        st.error(f"API error {resp.status_code}: {resp.text[:300]}")
                        return
                    result = resp.json()
                except requests.exceptions.ReadTimeout:
                    st.warning("⏳ Backend is waking up (Render free tier). Please click **Predict Intensity** again in 10 seconds.")
                    return
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot connect to backend API.")
                    return

            wind_kts = result["predicted_wind_knots"]
            wind_kmh = result["predicted_wind_kmh"]
            wind_mph = result["predicted_wind_mph"]
            category = result["imd_category"]
            threat   = result["threat_level"]
            low_kts  = result["confidence_range_knots"]["low"]
            high_kts = result["confidence_range_knots"]["high"]
            cls      = _cat_class(category)
            emoji    = _cat_emoji(category)

            st.markdown(f"""
            <div style='background:#0a1929; border:2px solid #2d6a9f; border-radius:12px;
                        padding:20px 24px; margin-bottom:16px; font-family:monospace'>
                <div style='color:#5dade2; font-size:0.9rem; margin-bottom:6px'>{'='*56}</div>
                <div style='color:#e8f4fd; font-size:1.05rem; font-weight:700; text-align:center'>
                    🌀 CYCLONE INTENSITY PREDICTION</div>
                <div style='color:#5dade2; font-size:0.9rem; margin:6px 0'>{'='*56}</div>
                <div style='color:#c8dff0; font-size:0.88rem; line-height:2'>
                    <b>Location&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</b>: {lat}°N, {lon}°E<br>
                    <b>Distance (coast)&nbsp;</b>: {dist2land:.0f} km<br>
                    <b>Season / Month&nbsp;&nbsp;</b>: {int(season)} / {month_names[month-1]}<br>
                    <b>Pressure input&nbsp;&nbsp;</b>:
                    {"known (" + str(known_pressure) + " mb)" if known_pressure else "not provided"}<br>
                </div>
                <div style='color:#5dade2; margin:6px 0'>{'–'*56}</div>
                <div style='color:#e8f4fd; font-size:1rem; line-height:2.2'>
                    <b>Predicted Wind&nbsp;&nbsp;&nbsp;</b>:
                    <span style='color:#f9ca24; font-size:1.2rem; font-weight:700'>{wind_kts} knots</span>
                    &nbsp;({wind_kmh} km/h | {wind_mph} mph)<br>
                    <b>Confidence Range&nbsp;</b>: {low_kts} – {high_kts} kts
                    <span style='color:#8ab4d4; font-size:0.78rem'> (±MAE 4.04 kts)</span><br>
                    <b>IMD Category&nbsp;&nbsp;&nbsp;&nbsp;</b>:
                    <span class='{cls} cat-badge'>{emoji} {category}</span>
                </div>
                <div style='color:#5dade2; margin:6px 0'>{'='*56}</div>
            </div>""", unsafe_allow_html=True)

            m1, m2, m3 = st.columns(3)
            for col, val, unit in [(m1, wind_kts, "knots"), (m2, wind_kmh, "km/h"), (m3, wind_mph, "mph")]:
                with col:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="label">Max Wind</div>
                        <div class="value">{val}</div>
                        <div class="unit">{unit}</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown(f'<div class="info-box"><b>⚠️ Threat Level:</b> {threat}</div>',
                        unsafe_allow_html=True)
            st.markdown('<div class="section-header">📊 IMD Wind Scale</div>', unsafe_allow_html=True)
            _render_imd_scale(wind_kts)

            with st.expander("📈 Model Performance"):
                mi = result.get("model_info", {})
                a, b = st.columns(2)
                with a:
                    st.metric("Test R²",  f"{mi.get('test_r2', 0.9032):.4f}")
                    st.metric("Test MAE", f"{mi.get('test_mae_kts', 4.04):.2f} kts")
                with b:
                    st.metric("Test RMSE", f"{mi.get('test_rmse_kts', 6.49):.2f} kts")
                    st.metric("Test MAPE", f"{mi.get('test_mape_pct', 12.87):.2f}%")

        else:
            st.markdown("""
            <div style='background:#0d1b2a; border:2px dashed #2d6a9f; border-radius:12px;
                        padding:40px; text-align:center; color:#6a8fa8; margin-top:20px'>
                <div style='font-size:3rem'>💨</div>
                <div style='font-size:1.1rem; margin-top:12px'>Load a sample or enter parameters, then click<br>
                <b style='color:#5dade2'>🔮 Predict Intensity</b></div>
                <div style='font-size:0.85rem; margin-top:12px; color:#4a6a80'>
                Random Forest | Test R²=0.90 | MAE=4 kts</div>
            </div>""", unsafe_allow_html=True)

    with st.expander("ℹ️ About the Intensity Model"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
            **Random Forest Details**
            - 200 estimators, max_depth=12, min_samples_leaf=3
            - Pipeline: SimpleImputer(median) → RF
            - Target: WMO_WIND (reconstructed)

            | Model | R² | MAE |
            |---|---|---|
            | Ridge LR | 0.65 | 8.5 kts |
            | **Random Forest ⭐** | **0.90** | **4.0 kts** |
            | Gradient Boosting | 0.84 | 5.4 kts |
            """)
        with c2:
            st.markdown("""
            **Key Feature Insights**
            1. **LON (r=−0.35)** — western BoB storms historically more intense
            2. **SEASON (r=−0.30)** — older seasons had stronger storms
            3. **DIST2LAND (r=+0.11)** — near-zero effect
            4. **Pressure** — best predictor, but only 4% of rows have it
            """)


def _render_imd_scale(current_wind):
    categories = [
        ("D",    0,   28,  "#6fcf97"),
        ("DD",   28,  34,  "#5dade2"),
        ("CS",   34,  48,  "#d7bde2"),
        ("SCS",  48,  64,  "#f0a070"),
        ("VSCS", 64,  90,  "#f1948a"),
        ("ESCS", 90,  120, "#ff6b6b"),
        ("SuCS", 120, 160, "#ff0000"),
    ]
    html = "<div style='width:100%; font-size:0.78rem'>"
    for code, lo, hi, color in categories:
        w = (hi-lo)/160*100
        active = lo <= current_wind < hi
        html += (f"<div style='display:inline-block;width:{w:.1f}%;background:{color};"
                 f"border:{'3px solid white' if active else '1px solid #1a2a3a'};"
                 f"padding:6px 2px;text-align:center;opacity:{'1' if active else '0.55'};"
                 f"vertical-align:top;border-radius:{'6px' if active else '2px'};'>"
                 f"<div style='font-weight:{'700' if active else '500'};color:#0a1929'>"
                 f"{code}{'▲' if active else ''}</div>"
                 f"<div style='font-size:0.65rem;color:#1a2a3a'>{lo}–{hi}</div></div>")
    html += f"</div><div style='font-size:0.78rem;color:#8ab4d4;margin-top:4px'>▲ = Current ({current_wind} kts)</div>"
    st.markdown(html, unsafe_allow_html=True)
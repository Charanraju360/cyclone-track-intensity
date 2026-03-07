"""
Intensity Prediction Page
Uses Random Forest model via FastAPI backend.
Mirrors the notebook's predict_wind() output format.
"""

import streamlit as st
import requests
import json
import numpy as np
import os

API_BASE = os.environ.get("API_BASE_URL", "https://cyclone-track-intensity.onrender.com")


# IMD category → CSS class
def _cat_class(cat: str) -> str:
    if "Super" in cat:       return "cat-SuCS"
    if "Extremely" in cat:   return "cat-ESCS"
    if "Very Severe" in cat: return "cat-VSCS"
    if "Severe" in cat:      return "cat-SCS"
    if "Cyclonic Storm" in cat: return "cat-CS"
    if "Deep" in cat:        return "cat-DD"
    return "cat-D"


# IMD category → emoji
def _cat_emoji(cat: str) -> str:
    if "Super" in cat:       return "🔴"
    if "Extremely" in cat:   return "🟠"
    if "Very Severe" in cat: return "🟡"
    if "Severe" in cat:      return "🟤"
    if "Cyclonic Storm" in cat: return "🔵"
    if "Deep" in cat:        return "🟢"
    return "⚪"


def show():
    st.markdown("# 💨 Cyclone Intensity Prediction")
    st.markdown(
        '<div class="info-box">Predict maximum sustained wind speed using a Random Forest model '
        '(Test R²=0.90, MAE=4.0 kts) trained on IBTrACS NI Basin data. '
        'Output includes wind speed, IMD category, and confidence range.</div>',
        unsafe_allow_html=True
    )

    col_left, col_right = st.columns([1, 1.2])

    with col_left:
        st.markdown('<div class="section-header">📍 Location</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            lat = st.number_input("Latitude (°N)", min_value=0.0, max_value=40.0,
                                  value=14.5, step=0.1, format="%.1f")
        with c2:
            lon = st.number_input("Longitude (°E)", min_value=40.0, max_value=110.0,
                                  value=80.0, step=0.1, format="%.1f",
                                  help="Western BoB (78-85°E) historically more intense")

        st.markdown('<div class="section-header">🌀 Storm Parameters</div>', unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            dist2land = st.number_input("Dist to Land (km)", min_value=0.0,
                                        value=200.0, step=10.0, format="%.0f")
            storm_speed = st.number_input("Storm Speed (kts)", min_value=0.0,
                                          max_value=60.0, value=10.0, step=0.5, format="%.1f")
        with c4:
            storm_dir = st.number_input("Storm Direction (°)", min_value=0.0,
                                        max_value=360.0, value=330.0, step=5.0, format="%.0f")
            season = st.number_input("Season (Year)", min_value=1842,
                                     max_value=2025, value=2023, step=1)

        c5, c6 = st.columns(2)
        with c5:
            month = st.selectbox("Month", list(range(1, 13)),
                                 index=10, format_func=lambda m: [
                                     "Jan","Feb","Mar","Apr","May","Jun",
                                     "Jul","Aug","Sep","Oct","Nov","Dec"][m-1],
                                 help="Oct–Dec is peak NI cyclone season")
            subbasin = st.selectbox("Sub-basin", ["BB", "AS"],
                                    format_func=lambda x: "Bay of Bengal" if x == "BB" else "Arabian Sea")
        with c6:
            nature = st.selectbox("Storm Nature", ["TS", "ET", "DS", "SS", "NR"],
                                  format_func=lambda x: {
                                      "TS": "Tropical Storm", "ET": "Extra-tropical",
                                      "DS": "Disturbance", "SS": "Subtropical",
                                      "NR": "Not Rated"
                                  }.get(x, x))
            use_pressure = st.checkbox("Provide pressure?", value=False)

        known_pressure = None
        if use_pressure:
            known_pressure = st.slider("Pressure (mb)", min_value=880, max_value=1020,
                                       value=980, step=1,
                                       help="Lower pressure = stronger storm")

        st.markdown("")
        run = st.button("🔮 Predict Intensity", use_container_width=True)

    # ── Output Panel ───────────────────────────────────────────────────────
    with col_right:
        st.markdown('<div class="section-header">🌀 Prediction Output</div>',
                    unsafe_allow_html=True)

        if run:
            payload = {
                "lat": lat, "lon": lon,
                "dist2land": dist2land, "storm_speed": storm_speed,
                "storm_dir": storm_dir, "season": int(season), "month": month,
                "subbasin": subbasin, "nature": nature,
                "known_pressure": known_pressure
            }

            with st.spinner("Running Random Forest model…"):
                try:
                    resp = requests.post(
                        f"{API_BASE}/predict/intensity",
                        json=payload, timeout=60
                    )
                    if resp.status_code != 200:
                        st.error(f"API error {resp.status_code}: {resp.text[:300]}")
                        return
                    result = resp.json()
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot connect to the backend API. Make sure it is running.")
                    _show_mock_output()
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

            # ── Notebook-style output block ──────────────────────────────
            st.markdown(f"""
            <div style='background:#0a1929; border:2px solid #2d6a9f; border-radius:12px;
                        padding:20px 24px; margin-bottom:16px; font-family: monospace'>
                <div style='color:#5dade2; font-size:0.95rem; margin-bottom:8px'>
                    {'=' * 58}
                </div>
                <div style='color:#e8f4fd; font-size:1.05rem; font-weight:700; text-align:center'>
                    🌀 CYCLONE INTENSITY PREDICTION
                </div>
                <div style='color:#5dade2; font-size:0.95rem; margin:8px 0'>
                    {'=' * 58}
                </div>
                <div style='color:#c8dff0; font-size:0.9rem; line-height:2'>
                    <b>Location&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</b>
                    : {lat}°N, {lon}°E<br>
                    <b>Distance (coast)&nbsp;</b>: {dist2land:.0f} km<br>
                    <b>Season / Month&nbsp;&nbsp;</b>: {int(season)} /
                    {['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][month-1]}<br>
                    <b>Pressure input&nbsp;&nbsp;</b>:
                    {"known (" + str(known_pressure) + " mb)" if known_pressure else "not provided (using model median)"}<br>
                </div>
                <div style='color:#5dade2; margin:8px 0'>{'–' * 58}</div>
                <div style='color:#e8f4fd; font-size:1rem; line-height:2'>
                    <b>Predicted Wind&nbsp;&nbsp;&nbsp;</b>:
                    <span style='color:#f9ca24; font-size:1.15rem; font-weight:700'>
                        {wind_kts} knots
                    </span>
                    &nbsp;({wind_kmh} km/h | {wind_mph} mph)<br>
                    <b>Confidence Range&nbsp;</b>: {low_kts} – {high_kts} kts
                    <span style='color:#8ab4d4; font-size:0.8rem'> (±MAE = 4.04 kts)</span><br>
                    <b>IMD Category&nbsp;&nbsp;&nbsp;&nbsp;</b>:
                    <span class='{cls} cat-badge'>{emoji} {category}</span>
                </div>
                <div style='color:#5dade2; margin:8px 0'>{'=' * 58}</div>
            </div>
            """, unsafe_allow_html=True)

            # ── Metric cards ─────────────────────────────────────────────
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="label">Max Wind</div>
                    <div class="value">{wind_kts}</div>
                    <div class="unit">knots</div>
                </div>""", unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="label">Max Wind</div>
                    <div class="value">{wind_kmh}</div>
                    <div class="unit">km/h</div>
                </div>""", unsafe_allow_html=True)
            with m3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="label">Max Wind</div>
                    <div class="value">{wind_mph}</div>
                    <div class="unit">mph</div>
                </div>""", unsafe_allow_html=True)

            # ── Threat level ─────────────────────────────────────────────
            st.markdown(f"""
            <div class="info-box">
                <b>⚠️ Threat Level:</b> {threat}
            </div>
            """, unsafe_allow_html=True)

            # ── IMD Scale Reference ──────────────────────────────────────
            st.markdown('<div class="section-header">📊 IMD Wind Scale</div>',
                        unsafe_allow_html=True)
            _render_imd_scale(wind_kts)

            # ── Model info ───────────────────────────────────────────────
            with st.expander("📈 Model Performance Details"):
                mi = result.get("model_info", {})
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Test R²",    f"{mi.get('test_r2', 0.9032):.4f}")
                    st.metric("Test MAE",   f"{mi.get('test_mae_kts', 4.04):.2f} kts")
                with col_b:
                    st.metric("Test RMSE",  f"{mi.get('test_rmse_kts', 6.49):.2f} kts")
                    st.metric("Test MAPE",  f"{mi.get('test_mape_pct', 12.87):.2f}%")
                st.info(f"**Model:** {mi.get('model', 'Random Forest')}")

        else:
            st.markdown("""
            <div style='background:#0d1b2a; border:2px dashed #2d6a9f; border-radius:12px;
                        padding:40px; text-align:center; color:#6a8fa8; margin-top:20px'>
                <div style='font-size:3rem'>💨</div>
                <div style='font-size:1.1rem; margin-top:12px'>Fill in the parameters and click<br>
                <b style='color:#5dade2'>🔮 Predict Intensity</b></div>
                <div style='font-size:0.85rem; margin-top:12px; color:#4a6a80'>
                Random Forest | Test R²=0.90 | MAE=4 kts
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── About Model ────────────────────────────────────────────────────────
    with st.expander("ℹ️ About the Intensity Model & Features"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
            **Random Forest Details**
            - 200 estimators, max_depth=12
            - min_samples_leaf=3
            - Pipeline: SimpleImputer(median) → RF
            - Target: WMO_WIND (reconstructed from multi-agency)

            **Why Random Forest beats other models:**
            | Model | Test R² | MAE |
            |-------|---------|-----|
            | Ridge LR | 0.65 | 8.5 kts |
            | **Random Forest** ⭐ | **0.90** | **4.0 kts** |
            | Gradient Boosting | 0.84 | 5.4 kts |
            """)
        with c2:
            st.markdown("""
            **Key Insights (from notebook analysis)**
            1. **LON (r=−0.35)** is strongest predictor — western BoB storms are historically more intense
            2. **SEASON (r=−0.30)** — older seasons had stronger storms (observational bias)
            3. **DIST2LAND (r=+0.11)** — near-zero! Closeness to coast ≠ stronger storm
            4. **Pressure** is best single feature but only 4% of rows have it

            **subbasin_enc:** BB=0, AS=1  
            **nature_enc:** TS=0, ET=1, DS=2, SS=3, NR=4
            """)


def _render_imd_scale(current_wind: float):
    """Render a color-coded IMD scale bar with current position marked."""
    categories = [
        ("D",    "Depression",               0,  28,  "#6fcf97"),
        ("DD",   "Deep Depression",          28, 34,  "#5dade2"),
        ("CS",   "Cyclonic Storm",           34, 48,  "#d7bde2"),
        ("SCS",  "Severe CS",                48, 64,  "#f0a070"),
        ("VSCS", "Very Severe CS",           64, 90,  "#f1948a"),
        ("ESCS", "Extremely Severe CS",      90, 120, "#ff6b6b"),
        ("SuCS", "Super Cyclonic Storm",    120, 160, "#ff0000"),
    ]

    html = "<div style='width:100%; font-size:0.78rem'>"
    total_range = 160
    for code, name, lo, hi, color in categories:
        width_pct = (hi - lo) / total_range * 100
        is_current = lo <= current_wind < hi
        border = "3px solid white" if is_current else "1px solid #1a2a3a"
        opacity = "1" if is_current else "0.55"
        html += f"""
        <div style='display:inline-block; width:{width_pct:.1f}%; background:{color};
                    border:{border}; padding:6px 2px; text-align:center;
                    opacity:{opacity}; vertical-align:top;
                    border-radius:{"6px" if is_current else "2px"};
                    {"box-shadow:0 0 10px " + color + ";" if is_current else ""}'>
            <div style='font-weight:{"700" if is_current else "500"}; color:#0a1929'>
                {code}{"▲" if is_current else ""}
            </div>
            <div style='font-size:0.65rem; color:#1a2a3a'>{lo}–{hi} kts</div>
        </div>"""
    html += "</div>"
    html += f"<div style='font-size:0.78rem; color:#8ab4d4; margin-top:4px'>▲ = Current prediction ({current_wind} kts)</div>"
    st.markdown(html, unsafe_allow_html=True)


def _show_mock_output():
    st.info("📌 Demo output — connect backend for real predictions.")
    st.markdown("""
    ```
    ==========================================================
      🌀 CYCLONE INTENSITY PREDICTION
    ==========================================================
      Location         : 14.5°N, 80.0°E
      Distance (coast) : 200 km
      Season / Month   : 2023 / Nov
      Pressure input   : not provided (using model median)
    ----------------------------------------------------------
      Predicted Wind   : 62.3 knots  (115.4 km/h)
      IMD Category     : Severe Cyclonic Storm (SCS)
    ==========================================================
    ```
    """)
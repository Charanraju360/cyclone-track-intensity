"""
Cyclone Prediction System — Streamlit Frontend
Two pages: Track Prediction | Intensity Prediction
"""

import streamlit as st

st.set_page_config(
    page_title="🌀 Cyclone Prediction System",
    page_icon="🌀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1b2a 0%, #1b2838 100%);
    }
    [data-testid="stSidebar"] * { color: #e0e6ed !important; }
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f, #0f2744);
        border: 1px solid #2d6a9f;
        border-radius: 12px;
        padding: 16px 20px;
        text-align: center;
        margin: 6px 0;
    }
    .metric-card .label { font-size: 0.78rem; color: #8ab4d4; letter-spacing: 0.05em; text-transform: uppercase; }
    .metric-card .value { font-size: 1.7rem; font-weight: 700; color: #e8f4fd; }
    .metric-card .unit  { font-size: 0.85rem; color: #a0c4e0; }
    .cat-badge {
        display: inline-block;
        padding: 8px 20px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1rem;
        margin: 6px 0;
    }
    .cat-D    { background: #1a472a; color: #6fcf97; border: 1px solid #6fcf97; }
    .cat-DD   { background: #154360; color: #5dade2; border: 1px solid #5dade2; }
    .cat-CS   { background: #4a235a; color: #d7bde2; border: 1px solid #d7bde2; }
    .cat-SCS  { background: #6e2f1a; color: #f0a070; border: 1px solid #f0a070; }
    .cat-VSCS { background: #7d1a1a; color: #f1948a; border: 1px solid #f1948a; }
    .cat-ESCS { background: #4a0000; color: #ff6b6b; border: 1px solid #ff6b6b; }
    .cat-SuCS { background: #1a0000; color: #ff0000; border: 1px solid #ff0000; }
    .info-box {
        background: #0d2137;
        border-left: 4px solid #2d6a9f;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 0.9rem;
        color: #c8dff0;
    }
    .stButton > button {
        background: linear-gradient(135deg, #1565c0, #0d47a1);
        color: white !important;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        font-size: 1rem;
        padding: 10px 28px;
        width: 100%;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1976d2, #1565c0);
        box-shadow: 0 4px 15px rgba(21,101,192,0.4);
    }
    h1, h2, h3 { color: #e8f4fd; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: #1b2838;
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
        color: #8ab4d4;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: #1565c0 !important;
        color: white !important;
    }
    div[data-testid="stNumberInput"] label,
    div[data-testid="stSelectbox"] label,
    div[data-testid="stSlider"] label { color: #c8dff0 !important; font-weight: 500; }
    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #5dade2;
        border-bottom: 1px solid #2d6a9f;
        padding-bottom: 6px;
        margin: 16px 0 12px 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar Navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌀 Cyclone AI")
    st.markdown("**Prediction System**")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🗺️ Track Prediction", "💨 Intensity Prediction"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.78rem; color:#6a8fa8; line-height:1.6'>
    <b style='color:#8ab4d4'>Track Model</b><br>
    CNN-LSTM (4 Conv + 4 LSTM layers)<br>
    Trained on IBTrACS NI basin<br>
    <br>
    <b style='color:#8ab4d4'>Intensity Model</b><br>
    Random Forest (200 trees)<br>
    Test R² = 0.90 | MAE = 4 kts<br>
    <br>
    <b style='color:#8ab4d4'>Data Source</b><br>
    IBTrACS v04r01 (NI basin)<br>
    1842 – 2025, 1845 storms
    </div>
    """, unsafe_allow_html=True)

# ── Route pages ───────────────────────────────────────────────────────────────
if "🗺️" in page:
    from pages.track_prediction import show
    show()
else:
    from pages.intensity_prediction import show
    show()
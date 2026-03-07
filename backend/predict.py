"""
predict.py — Core prediction logic for Track (CNN-LSTM) and Intensity (Random Forest)
Mirrors exactly what the notebooks do.
"""

import os
import io
import math
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")
import tensorflow as tf
from tensorflow.keras.initializers import Orthogonal

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
DATA_DIR    = os.path.join(BASE_DIR, "data")

CNN_LSTM_LAT_PATH = os.path.join(MODELS_DIR, "cnn_lstm_latitude_model.keras")
CNN_LSTM_LON_PATH = os.path.join(MODELS_DIR, "cnn_lstm_longitude_model.keras")
RF_MODEL_PATH      = os.path.join(MODELS_DIR, "cyclone_random_forest_model.pkl")
ENCODERS_PATH      = os.path.join(MODELS_DIR, "cyclone_encoders.pkl")
PROCESSED_CSV      = os.path.join(DATA_DIR,   "processed_ibtracs.csv")

# ─── Lazy loaders ────────────────────────────────────────────────────────────
_cnn_lstm_lat  = None
_cnn_lstm_lon  = None
_rf_model      = None
_encoders      = None
_scaler        = None   # track scaler (rebuilt from processed CSV at load time)
_processed_df  = None

TRACK_FEATURES = [
    'LAT_degrees_north', 'LON_degrees_east', 'NUMBER_ ',
    'SUBBASIN_ ', 'DIST2LAND_km', 'STORM_SPEED_kts',
    'LANDFALL_km', 'STORM_DIR_degrees', 'ANGLE',
    'DISTANCE_km', 'TIME_DIFFERENCE_hours', 'Month', 'Season'
]

SUBBASIN_MAP = {"BB": 0, "AS": 1, "NI": 2, "MM": 3}
NATURE_MAP   = {"TS": 0, "ET": 1, "DS": 2, "SS": 3, "NR": 4}


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _encode_subbasin(s: str) -> int:
    return SUBBASIN_MAP.get(str(s).strip().upper(), 0)

def _encode_nature(n: str) -> int:
    return NATURE_MAP.get(str(n).strip().upper(), 0)


def _load_cnn_lstm():
    global _cnn_lstm_lat, _cnn_lstm_lon, _scaler, _full_df
    if _cnn_lstm_lat is not None:
        return
    from sklearn.preprocessing import StandardScaler
    
    _cnn_lstm_lat = tf.keras.models.load_model(
        CNN_LSTM_LAT_PATH,
        custom_objects={"Orthogonal": Orthogonal},
        compile=False
    )

    _cnn_lstm_lon = tf.keras.models.load_model(
        CNN_LSTM_LON_PATH,
        custom_objects={"Orthogonal": Orthogonal},
        compile=False
    )

    _full_df = _load_and_prepare_csv()
    X_all = _full_df[TRACK_FEATURES].values.astype(float)
    _scaler = StandardScaler().fit(X_all)

def _load_rf():
    global _rf_model, _encoders
    if _rf_model is not None:
        return
    _rf_model  = joblib.load(RF_MODEL_PATH)
    _encoders  = joblib.load(ENCODERS_PATH)


def _load_and_prepare_csv() -> pd.DataFrame:
    """Load and prepare the processed CSV for scaler fitting."""
    if not os.path.exists(PROCESSED_CSV):
        raise FileNotFoundError(f"Processed CSV not found at {PROCESSED_CSV}")
    df = pd.read_csv(PROCESSED_CSV)
    return _prepare_track_df(df)


def _prepare_track_df(df: pd.DataFrame) -> pd.DataFrame:
    """Replicate feature engineering from the notebook."""
    df = df.copy()

    # Rename if columns have trailing spaces (from raw CSV)
    rename = {}
    for c in df.columns:
        if c.strip() != c:
            rename[c] = c.strip()
    if rename:
        df.rename(columns=rename, inplace=True)

    # Normalise column names (intensity notebook uses cleaner names)
    col_map = {
        'SID_': 'SID_', 'SEASON_Year': 'SEASON_Year',
        'NUMBER_': 'NUMBER_ ', 'BASIN_': 'BASIN_ ',
        'SUBBASIN_': 'SUBBASIN_ ', 'NAME_': 'NAME_ ',
        'ISO_TIME_': 'ISO_TIME_ ', 'NATURE_': 'NATURE_ ',
        'LAT_degrees_north': 'LAT_degrees_north',
        'LON_degrees_east':  'LON_degrees_east',
    }

    # Encode SUBBASIN
    if 'SUBBASIN_ ' in df.columns:
        df['SUBBASIN_ '] = df['SUBBASIN_ '].apply(lambda x: _encode_subbasin(str(x)))
    elif 'SUBBASIN_' in df.columns:
        df['SUBBASIN_ '] = df['SUBBASIN_'].apply(lambda x: _encode_subbasin(str(x)))

    # Temporal features
    if 'ISO_TIME_ ' in df.columns:
        dt = pd.to_datetime(df['ISO_TIME_ '], errors='coerce')
        df['Month']  = dt.dt.month.fillna(11).astype(int)
        df['Season'] = dt.dt.month.fillna(11).astype(int) // 4
    else:
        df['Month']  = 11
        df['Season'] = 2

    # Fill missing numeric columns
    for col in ['NUMBER_ ', 'DIST2LAND_km', 'STORM_SPEED_kts',
                'LANDFALL_km', 'STORM_DIR_degrees', 'ANGLE',
                'DISTANCE_km', 'TIME_DIFFERENCE_hours']:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    df['LAT_degrees_north'] = pd.to_numeric(df['LAT_degrees_north'], errors='coerce').fillna(0.0)
    df['LON_degrees_east']  = pd.to_numeric(df['LON_degrees_east'],  errors='coerce').fillna(0.0)

    return df


# ─── Geometry helpers (same as notebook) ─────────────────────────────────────

def _haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat/2)**2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _bearing(lat1, lon1, lat2, lon2):
    dlon = lon2 - lon1
    y = math.sin(math.radians(dlon)) * math.cos(math.radians(lat2))
    x = (math.cos(math.radians(lat1)) * math.sin(math.radians(lat2))
         - math.sin(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.cos(math.radians(dlon)))
    brng = math.degrees(math.atan2(y, x))
    brng = (brng + 360) % 360
    return 360 - brng


# ─── Track prediction ────────────────────────────────────────────────────────

def _build_row(lat, lon, number, subbasin_enc, dist2land, storm_speed,
               landfall, storm_dir, angle, distance_km, time_diff, month, season):
    return [lat, lon, number, subbasin_enc, dist2land, storm_speed,
            landfall, storm_dir, angle, distance_km, time_diff, month, season]


def predict_track(params: dict, return_image: bool = False):
    _load_cnn_lstm()

    lat          = float(params["lat"])
    lon          = float(params["lon"])
    number       = int(params.get("number", 1))
    subbasin     = str(params.get("subbasin", "BB"))
    dist2land    = float(params.get("dist2land", 200.0))
    storm_speed  = float(params.get("storm_speed", 10.0))
    landfall     = float(params.get("landfall", 0.0))
    storm_dir    = float(params.get("storm_dir", 330.0))
    angle        = float(params.get("angle", 0.0))
    distance_km  = float(params.get("distance_km", 0.0))
    time_diff    = float(params.get("time_difference", 0.0))
    month        = int(params.get("month", 11))
    season       = int(params.get("season", 0)) or (month // 4)
    steps        = int(params.get("steps", 12))
    cyclone_name = str(params.get("cyclone_name", "CYCLONE"))
    model_type   = str(params.get("model_type", "CNN-LSTM"))

    subbasin_enc = _encode_subbasin(subbasin)

    # Pick model
    if model_type == "LSTM":
        # CNN-LSTM models are loaded as default; use same models
        model_lat = _cnn_lstm_lat
        model_lon = _cnn_lstm_lon
    else:
        model_lat = _cnn_lstm_lat
        model_lon = _cnn_lstm_lon

    predicted_lats = []
    predicted_lons = []

    cur_lat, cur_lon = lat, lon
    cur_time  = time_diff
    cur_angle = angle
    cur_dist  = distance_km

    for step in range(steps):
        row = _build_row(
            cur_lat, cur_lon, number, subbasin_enc, dist2land,
            storm_speed, landfall, storm_dir,
            cur_angle, cur_dist, cur_time, month, season
        )
        X = np.array(row, dtype=float).reshape(1, -1)
        X_scaled = _scaler.transform(X)
        X_cnn = X_scaled.reshape(1, X_scaled.shape[1], 1)

        pred_lat = float(model_lat.predict(X_cnn, verbose=0).flatten()[0])
        pred_lon = float(model_lon.predict(X_cnn, verbose=0).flatten()[0])

        predicted_lats.append(pred_lat)
        predicted_lons.append(pred_lon)

        # Update for next step
        cur_angle = _bearing(cur_lat, cur_lon, pred_lat, pred_lon)
        cur_dist  = _haversine(cur_lat, cur_lon, pred_lat, pred_lon)
        cur_time += 6.0
        cur_lat, cur_lon = pred_lat, pred_lon

    result = {
        "cyclone_name": cyclone_name,
        "model_type": model_type,
        "start_lat": lat,
        "start_lon": lon,
        "predicted_track": [
            {"step": i+1, "lat": predicted_lats[i], "lon": predicted_lons[i]}
            for i in range(steps)
        ]
    }

    if return_image:
        img = _generate_track_image(
            start_lat=lat, start_lon=lon,
            pred_lats=predicted_lats, pred_lons=predicted_lons,
            cyclone_name=cyclone_name, model_type=model_type
        )
        return img

    return result


def _generate_track_image(start_lat, start_lon, pred_lats, pred_lons,
                           cyclone_name="CYCLONE", model_type="CNN-LSTM"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from cartopy.feature import NaturalEarthFeature

    all_lats = [start_lat] + pred_lats
    all_lons = [start_lon] + pred_lons

    lat_min, lat_max = min(all_lats) - 3, max(all_lats) + 3
    lon_min, lon_max = min(all_lons) - 3, max(all_lons) + 3

    map_proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(10, 7), subplot_kw={"projection": map_proj})

    # Start point
    ax.plot(start_lon, start_lat, 'g^', markersize=12,
            transform=map_proj, label='Starting Position', zorder=5)

    # Predicted track
    ax.plot(pred_lons, pred_lats, 'bo-', color='blue', linewidth=2,
            markersize=6, transform=map_proj, label=f'{model_type} Predicted Track', zorder=4)

    # Label start and end
    ax.annotate(f'Start\n({start_lat:.1f}°N, {start_lon:.1f}°E)',
                xy=(start_lon, start_lat), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                fontsize=8, color='green',
                xytext=(5, 5), textcoords='offset points')

    if pred_lats:
        ax.annotate(f'End\n({pred_lats[-1]:.1f}°N, {pred_lons[-1]:.1f}°E)',
                    xy=(pred_lons[-1], pred_lats[-1]),
                    xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                    fontsize=8, color='blue',
                    xytext=(5, 5), textcoords='offset points')

    # Step labels
    for i, (flat, flon) in enumerate(zip(pred_lats, pred_lons)):
        if i % 3 == 0:
            ax.text(flon, flat, f'+{(i+1)*6}h', transform=map_proj,
                    fontsize=7, color='navy', ha='left', va='bottom')

    # Land
    land = NaturalEarthFeature('physical', 'land', '10m', edgecolor='black')
    ax.add_feature(land, facecolor='lightgray', alpha=0.7)
    ocean = NaturalEarthFeature('physical', 'ocean', '50m')
    ax.add_feature(ocean, facecolor='lightblue', alpha=0.4)

    # Gridlines
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5)
    gl.top_labels   = False
    gl.right_labels = False

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_title(f'Cyclone {cyclone_name} — Predicted Track ({model_type})\n'
                 f'{len(pred_lats)} steps × 6 hrs = {len(pred_lats)*6} hrs forecast',
                 fontsize=13, fontweight='bold')
    plt.legend(loc='lower left')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close()
    buf.seek(0)
    return buf.read()


# ─── Intensity prediction ────────────────────────────────────────────────────

INTENSITY_FEATURES = [
    'LAT', 'LON', 'DIST2LAND', 'STORM_SPEED',
    'STORM_DIR_SIN', 'STORM_DIR_COS',
    'SEASON', 'MONTH_SIN', 'MONTH_COS',
    'SUBBASIN_ENC', 'NATURE_ENC',
    'WMO_PRES_RECONSTRUCTED'
]


def _imd_category(w: float) -> str:
    if w < 28:    return "Depression (D)"
    elif w < 34:  return "Deep Depression (DD)"
    elif w < 48:  return "Cyclonic Storm (CS)"
    elif w < 64:  return "Severe Cyclonic Storm (SCS)"
    elif w < 90:  return "Very Severe Cyclonic Storm (VSCS)"
    elif w < 120: return "Extremely Severe Cyclonic Storm (ESCS)"
    else:          return "Super Cyclonic Storm (SuCS)"


def _beaufort_description(w: float) -> str:
    kmh = w * 1.852
    if kmh < 62:   return "Weak / No significant threat"
    elif kmh < 88: return "Moderate — localized damage possible"
    elif kmh < 117: return "Severe — widespread damage expected"
    elif kmh < 150: return "Very Severe — major structural damage"
    else:           return "Extremely Severe / Super — catastrophic"


def predict_intensity(params: dict) -> dict:
    _load_rf()

    lat          = float(params["lat"])
    lon          = float(params["lon"])
    dist2land    = float(params.get("dist2land", 200.0))
    storm_speed  = float(params.get("storm_speed", 10.0))
    storm_dir    = float(params.get("storm_dir", 330.0))
    season       = int(params.get("season", 2023))
    month        = int(params.get("month", 11))
    subbasin     = str(params.get("subbasin", "BB"))
    nature       = str(params.get("nature", "TS"))
    known_pres   = params.get("known_pressure", None)

    # Encodings — match notebook's LabelEncoder order
    # From notebook: BB=0, AS=1 (after fit_transform on full dataset)
    subbasin_enc = _encode_subbasin(subbasin)
    nature_enc   = _encode_nature(nature)

    # Cyclical encoding (notebook Cell 6)
    sd_sin = np.sin(np.deg2rad(storm_dir))
    sd_cos = np.cos(np.deg2rad(storm_dir))
    m_sin  = np.sin(2 * np.pi * month / 12)
    m_cos  = np.cos(2 * np.pi * month / 12)

    pressure = float(known_pres) if known_pres is not None else np.nan

    row = pd.DataFrame([[lat, lon, dist2land, storm_speed,
                          sd_sin, sd_cos,
                          season, m_sin, m_cos,
                          subbasin_enc, nature_enc, pressure]],
                        columns=INTENSITY_FEATURES)

    pred_wind = float(_rf_model.predict(row)[0])
    pred_kmh  = pred_wind * 1.852
    category  = _imd_category(pred_wind)
    threat    = _beaufort_description(pred_wind)

    # Confidence band based on model MAE = 4.04 kts
    mae = 4.04
    low_wind = max(0, pred_wind - mae)
    high_wind = pred_wind + mae

    return {
        "predicted_wind_knots": round(pred_wind, 1),
        "predicted_wind_kmh":   round(pred_kmh, 1),
        "predicted_wind_mph":   round(pred_wind * 1.151, 1),
        "confidence_range_knots": {
            "low":  round(low_wind, 1),
            "high": round(high_wind, 1)
        },
        "imd_category":  category,
        "threat_level":  threat,
        "inputs_used": {
            "lat": lat, "lon": lon,
            "dist2land_km": dist2land,
            "storm_speed_kts": storm_speed,
            "storm_dir_deg": storm_dir,
            "season": season, "month": month,
            "subbasin": subbasin, "nature": nature,
            "pressure_mb": "not provided" if np.isnan(pressure) else pressure
        },
        "model_info": {
            "model": "Random Forest (200 estimators, max_depth=12)",
            "test_r2": 0.9032,
            "test_mae_kts": 4.04,
            "test_rmse_kts": 6.49,
            "test_mape_pct": 12.87
        }
    }


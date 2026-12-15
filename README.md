# Cyclone Track and Intensity Prediction

An end-to-end Python project for predicting North Indian basin cyclone positions and estimating maximum sustained wind speed from IBTrACS historical observations.

The repository contains training notebooks, processed datasets, serialized models, a FastAPI inference service, and a Streamlit frontend.

## Overview

The project provides two prediction workflows:

- **Track prediction:** predicts latitude and longitude coordinates for configurable 6-hour forecast steps.
- **Intensity prediction:** predicts maximum sustained wind speed and displays the estimated wind in knots, km/h and mph, an indicative confidence range, an IMD category and a general threat level.

## Repository Structure

```text
.
├── backend/
│   ├── app.py                 # FastAPI application and API routes
│   ├── predict.py             # Track and intensity inference pipeline
│   ├── load_model_compat.py   # Keras/HDF5 compatibility loader
│   ├── start.sh               # Uvicorn startup script
│   ├── requirements.txt
│   ├── data/                  # Processed inference datasets
│   └── models/                # Serialized track and intensity models
├── frontend/
│   ├── app.py                 # Streamlit application
│   ├── pages/                 # Track and intensity interfaces
│   └── requirements.txt
├── notebooks/
│   ├── cyclone(cleanup_to_be_done).ipynb
│   └── cyclone_intensity.ipynb
├── data/
│   ├── ibtracs.NI.list.v04r01.csv
│   └── predicted.csv
└── images/                    # Training and evaluation plots
```

## Dataset

The primary dataset is **IBTrACS v04r01**, limited to the North Indian basin.

- Raw source: `data/ibtracs.NI.list.v04r01.csv`
- Raw size: 62,482 observations and 174 columns
- Processed track dataset: 48,828 observations
- Intensity usable observations: 19,705 rows with reconstructed wind
- Intensity training rows: 15,764
- Intensity test rows: 3,941

The intensity notebook reconstructs WMO wind and pressure values from multiple agency fields where the WMO field is missing.

## Implemented Models

### Cyclone track

- LSTM
- CNN-LSTM

Both track targets use 13 features and are modeled separately:

- Latitude
- Longitude

Features include current latitude and longitude, storm number, sub-basin, distance to land, storm speed, landfall distance, storm direction, bearing angle, Haversine distance, elapsed storm time, month and season.

The CNN-LSTM architecture saved for inference uses:

- Conv1D, 64 filters, kernel size 3
- MaxPooling1D, pool size 2
- Conv1D, 32 filters, kernel size 3
- MaxPooling1D, pool size 2
- LSTM, 64 units
- LSTM, 32 units
- LSTM, 16 units
- LSTM, 8 units
- Dense, 1 unit

Track models use Adam and MSE. Training notebooks use 50 epochs and a batch size of 32.

### Cyclone intensity

The intensity target is reconstructed `WMO_WIND`, measured in knots.

The following models are compared:

| Model | Configuration |
|---|---|
| Ridge Regression | Median imputation, StandardScaler, alpha 1.0 |
| Random Forest | 200 estimators, maximum depth 12, minimum leaf size 3 |
| Gradient Boosting | 200 estimators, maximum depth 4, learning rate 0.05, subsampling 0.8 |

The selected intensity model is Random Forest.

## Recorded Model Results

### Cyclone track

| Model | Target | Test MSE | Test RMSE | Test MAE |
|---|---|---:|---:|---:|
| LSTM | Latitude | 0.015095 | 0.122863 degrees | 0.081320 degrees |
| LSTM | Longitude | 0.006496 | 0.080595 degrees | 0.054450 degrees |
| CNN-LSTM | Latitude | 0.013768 | 0.117338 degrees | 0.086543 degrees |
| CNN-LSTM | Longitude | 0.061250 | 0.247487 degrees | 0.206237 degrees |

Track metrics are recorded in the track notebook as held-out test-set metrics. The notebook does not provide horizon-specific 6-, 12-, 24- or 72-hour trajectory metrics.

### Cyclone intensity

| Model | Train R² | Test R² | Test MAE | Test RMSE | Test MAPE | 5-fold CV R² |
|---|---:|---:|---:|---:|---:|---:|
| Ridge Regression | 0.6682 | 0.6511 | 8.51 knots | 12.32 knots | 26.49% | 0.6676 |
| Random Forest | 0.9280 | 0.9032 | 4.04 knots | 6.49 knots | 12.87% | 0.8998 |
| Gradient Boosting | 0.8616 | 0.8440 | 5.38 knots | 8.24 knots | 16.88% | 0.8479 |

The 80/20 split used `random_state=42`.

## Feature Engineering

Track engineering includes:

- IBTrACS agency-column filtering
- Numeric conversion and missing-value replacement
- Storm sorting by storm ID and timestamp
- Haversine distance between consecutive observations
- Bearing/angle calculation
- Time elapsed from each storm's first observation
- Month and season features
- Numeric sub-basin and storm-nature encoding
- Standard scaling

Intensity engineering includes:

- WMO and agency wind/pressure reconstruction
- Median pressure imputation
- Label encoding for sub-basin and storm nature
- Sine/cosine encoding for storm direction
- Sine/cosine encoding for month

## API

Start the backend from the repository root:

```bash
cd backend
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

### Routes

| Method | Route | Description |
|---|---|---|
| `GET` | `/health` | Basic health check |
| `POST` | `/predict/track` | Returns predicted latitude/longitude steps |
| `GET` | `/predict/track/plot` | Returns a PNG track forecast map |
| `POST` | `/predict/intensity` | Returns predicted wind speed and category |
| `GET` | `/debug/track` | Diagnoses dataset and model loading |

Interactive API documentation is available at `/docs` when the backend is running.

Example track request:

```bash
curl -X POST http://localhost:8000/predict/track \
  -H "Content-Type: application/json" \
  -d '{
    "lat": 10.0,
    "lon": 80.0,
    "subbasin": "BB",
    "month": 11,
    "steps": 12,
    "model_type": "CNN-LSTM"
  }'
```

Example intensity request:

```bash
curl -X POST http://localhost:8000/predict/intensity \
  -H "Content-Type: application/json" \
  -d '{
    "lat": 14.5,
    "lon": 80.0,
    "dist2land": 200,
    "storm_speed": 10,
    "storm_dir": 330,
    "season": 2023,
    "month": 11,
    "subbasin": "BB",
    "nature": "TS",
    "known_pressure": 980
  }'
```

## Frontend

Install and start the Streamlit application:

```bash
cd frontend
pip install -r requirements.txt

# Optional: point the frontend at a local backend
export API_BASE_URL=http://localhost:8000

streamlit run app.py
```

The frontend includes:

- Track input controls and sample storm states
- Configurable 6-hour forecast steps
- Predicted track table
- Cartopy geographic forecast map
- Intensity inputs and unit conversion
- IMD category visualization
- Recorded model performance metrics

## Requirements

Backend dependencies include:

- FastAPI
- Uvicorn
- Pydantic
- TensorFlow
- pandas
- NumPy
- scikit-learn
- joblib
- Matplotlib
- Cartopy
- SciPy

Frontend dependencies include:

- Streamlit
- Requests
- pandas
- NumPy
- Pillow

## Validation and Reliability Notes

This repository is primarily a data science and demonstration system. It should not be represented as an operational cyclone-warning system without further validation.

Important limitations:

- Track notebooks use random row-level splits rather than storm-level or chronological splits.
- Nearby observations from the same cyclone may appear in both training and test data.
- The track linear baseline includes current latitude and longitude as inputs to latitude and longitude targets.
- Intensity pressure is missing for a large share of observations and is reconstructed or median-imputed.
- Track evaluation is not separated into true forecast horizons.
- The backend's track model selector does not load separate LSTM weights; both choices currently load the serialized CNN-LSTM models.
- There is no tracked automated test suite, CI/CD workflow or container configuration.
- A live deployment URL is referenced by the frontend, but live availability should be verified independently.

## Deployment

The repository contains an Uvicorn startup script:

```bash
backend/start.sh
```

The frontend supports an `API_BASE_URL` environment variable. If not set, it uses the repository's configured Render backend URL.

No Dockerfile, Kubernetes configuration or GitHub Actions workflow is currently included.

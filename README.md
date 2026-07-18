# PharmaBatch Optimizer

An AI-driven manufacturing batch optimization engine for pharmaceutical tablet production. Uses machine learning to analyze historical batch data, identify optimal process parameters, predict equipment failure, and provide real-time monitoring.

## Features

- **Golden Batch Identification** -- Finds the best-performing historical batch configuration using composite quality scoring
- **Predictive Quality Modeling** -- Trains Random Forest and XGBoost models to predict Hardness, Friability, Disintegration Time, and more
- **Multi-Objective Optimization** -- Optimizes process parameters using L-BFGS-B and grid search to maximize tablet quality
- **Failure Prediction** -- Degradation modeling, failure probability estimation, and time-to-failure forecasting with configurable risk thresholds
- **Real-Time Monitoring** -- Simulated sensor data with anomaly detection and live dashboards
- **REST API** -- Tiered API (Free/Pro/Enterprise) with rate limiting, key management, async jobs, and webhook support
- **Interactive Dashboard** -- Streamlit-based UI with 8 tabs covering data exploration, model training, optimization, and more

## Tech Stack

- **Backend:** Python 3, FastAPI, SQLAlchemy
- **ML:** scikit-learn, XGBoost, statsmodels
- **Data:** pandas, numpy, scipy
- **Dashboard:** Streamlit, Plotly
- **Monitoring:** Prometheus metrics
- **Database:** SQLite

## Project Structure

```
├── app.py                    # Streamlit dashboard (main UI)
├── run.py                    # Entry point / launcher
├── data_processor.py         # Data loading, merging, preprocessing
├── model_trainer.py          # ML model training (RF + XGBoost)
├── golden_batch.py           # Golden batch identification
├── optimization_engine.py    # Multi-objective optimization + deviation alerts
├── failure_predictor.py      # Failure prediction + degradation modeling
├── realtime_monitor.py       # Real-time sensor monitoring
├── api.py                    # Basic FastAPI REST API
├── manufacturing_api.py      # Production API with SQLite-backed key management
├── enhanced_api.py           # Advanced API (async jobs, webhooks, Redis)
├── database.py               # SQLAlchemy ORM for API keys
├── monitoring.py             # Prometheus metrics middleware
├── models/                   # Saved trained ML models (.pkl)
├── server/                   # Web-based API tester UI
├── *.xlsx                    # Input batch data files
└── requirements.txt          # Python dependencies
```

## Installation

```bash
git clone <repo-url>
cd IIT-H

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

pip install -r requirements.txt
pip install fastapi uvicorn sqlalchemy python-dotenv pydantic requests
```

For the enhanced API:

```bash
pip install redis aiohttp prometheus_client
```

## Usage

### Streamlit Dashboard (recommended)

```bash
python run.py
# or
streamlit run app.py
```

Opens at `http://localhost:8501`. Upload the two Excel files (process data + production data) via the sidebar, then navigate through the tabs.

### REST API

```bash
python manufacturing_api.py
```

API docs at `http://localhost:8000/docs`. Supports three tiers with different rate limits.

### Client Example

```bash
python client_example.py
```

## API Tiers

| Tier | Key | Rate Limit |
|------|-----|------------|
| Free | `free_key_123` | 100 requests/day |
| Pro | `pro_key_456` | 10,000 requests/day |
| Enterprise | `enterprise_key_789` | 100,000 requests/day |

## Input Data

The system expects two Excel files:

- **Process Parameters:** `Batch_ID`, `Temperature_C`, `Pressure_Bar`, `Humidity_Percent`, `Motor_Speed_RPM`, `Compression_Force_kN`, etc.
- **Production Data:** `Batch_ID`, `Hardness`, `Friability`, `Disintegration_Time`, `Dissolution_Rate`, `Content_Uniformity`, etc.

## Testing

```bash
python check_data.py           # Inspect data files
python debug_data.py           # Debug batch ID mismatches
python debug_test.py           # End-to-end pipeline test
```

No formal test framework is configured. Testing is done via utility scripts.

## License

MIT

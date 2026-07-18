# 💊 PharmaBatch Optimizer
### AI-Powered Pharmaceutical Manufacturing Intelligence Platform

PharmaBatch Optimizer is an intelligent manufacturing optimization platform designed for **pharmaceutical tablet production**. By combining **machine learning**, **process optimization**, **predictive maintenance**, and **real-time monitoring**, it helps manufacturers identify optimal production parameters, improve product quality, reduce downtime, and make data-driven manufacturing decisions.

---

## ✨ Key Features

### 🏆 Golden Batch Identification
Identify the highest-performing historical manufacturing batch using a composite quality score derived from multiple critical quality attributes (CQAs).

### 🤖 AI-Powered Quality Prediction
Train and evaluate machine learning models to accurately predict important tablet quality metrics, including:

- Hardness
- Friability
- Disintegration Time
- Dissolution Rate
- Content Uniformity
- Additional production KPIs

Supported algorithms include:

- Random Forest Regressor
- XGBoost Regressor

---

### ⚙️ Manufacturing Process Optimization

Automatically discover optimal manufacturing parameters using multi-objective optimization techniques.

Features include:

- Process parameter tuning
- Quality score maximization
- Constraint-aware optimization
- Deviation detection
- Golden batch comparison

Optimization methods:

- L-BFGS-B
- Grid Search

---

### 🔧 Predictive Maintenance

Reduce unexpected equipment failures through predictive analytics.

Capabilities include:

- Equipment degradation modeling
- Failure probability estimation
- Remaining Useful Life (RUL) prediction
- Configurable risk thresholds
- Maintenance recommendations

---

### 📈 Real-Time Manufacturing Monitoring

Monitor live production conditions with simulated sensor streams.

Features include:

- Live sensor visualization
- Process anomaly detection
- Threshold alerts
- Production health monitoring
- Interactive dashboards

---

### 🌐 Production-Ready REST API

A scalable FastAPI-based backend featuring:

- API Key Authentication
- Free / Pro / Enterprise plans
- Rate limiting
- Async job processing
- Webhook support
- SQLAlchemy database integration
- Prometheus monitoring

---

### 📊 Interactive Analytics Dashboard

A modern Streamlit dashboard providing:

- Data exploration
- Batch analytics
- Model training
- Prediction interface
- Optimization engine
- Failure analysis
- Real-time monitoring
- Performance metrics

---

# 🏗️ Tech Stack

| Category | Technologies |
|-----------|--------------|
| **Language** | Python 3 |
| **Backend** | FastAPI, SQLAlchemy |
| **Machine Learning** | Scikit-learn, XGBoost, Statsmodels |
| **Data Processing** | Pandas, NumPy, SciPy |
| **Visualization** | Streamlit, Plotly |
| **Monitoring** | Prometheus |
| **Database** | SQLite |
| **API** | REST, Async Jobs, Webhooks |

---

# 📂 Project Structure

```text
PharmaBatch-Optimizer/
│
├── app.py                     # Streamlit Dashboard
├── run.py                     # Application Launcher
│
├── data_processor.py          # Data ingestion & preprocessing
├── model_trainer.py           # Machine learning pipeline
├── golden_batch.py            # Golden Batch identification
├── optimization_engine.py     # Multi-objective optimization
├── failure_predictor.py       # Predictive maintenance engine
├── realtime_monitor.py        # Live monitoring system
│
├── api.py                     # Basic REST API
├── manufacturing_api.py       # Production API
├── enhanced_api.py            # Enterprise API
│
├── database.py                # SQLAlchemy models
├── monitoring.py              # Prometheus metrics
│
├── models/                    # Trained ML models
├── server/                    # API testing interface
├── *.xlsx                     # Manufacturing datasets
└── requirements.txt
```

---

# 🚀 Installation

Clone the repository

```bash
git clone <repository-url>
cd IIT-H
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the environment

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
pip install fastapi uvicorn sqlalchemy python-dotenv pydantic requests
```

### Optional (Enterprise API)

```bash
pip install redis aiohttp prometheus_client
```

---

# ▶️ Running the Project

## Interactive Dashboard (Recommended)

```bash
python run.py
```

or

```bash
streamlit run app.py
```

Open:

```
http://localhost:8501
```

Upload:

- Process Parameters Excel file
- Production Data Excel file

Then explore the dashboard's analytics, predictions, optimization, and monitoring modules.

---

## REST API

Start the production API

```bash
python manufacturing_api.py
```

Swagger documentation

```
http://localhost:8000/docs
```

---

## API Client Example

```bash
python client_example.py
```

---

# 🔑 API Plans

| Plan | API Key | Daily Requests |
|-------|---------|----------------|
| Free | `free_key_123` | 100 |
| Pro | `pro_key_456` | 10,000 |
| Enterprise | `enterprise_key_789` | 100,000 |

---

# 📥 Input Data

The application requires **two Excel datasets**.

### Process Parameters

Contains manufacturing process variables such as:

- Batch_ID
- Temperature_C
- Pressure_Bar
- Humidity_Percent
- Motor_Speed_RPM
- Compression_Force_kN
- Blend_Time
- Lubrication_Time
- ...and other process parameters.

---

### Production Quality Data

Contains laboratory quality measurements including:

- Batch_ID
- Hardness
- Friability
- Disintegration_Time
- Dissolution_Rate
- Content_Uniformity
- Yield
- Additional quality metrics

---

# 🧪 Testing & Validation

Utility scripts are included for validating the data pipeline.

```bash
python check_data.py
```

Validate dataset integrity.

```bash
python debug_data.py
```

Detect Batch ID mismatches.

```bash
python debug_test.py
```

Run an end-to-end pipeline validation.

---

# 🎯 Core Capabilities

- AI-driven batch quality prediction
- Golden batch discovery
- Process parameter optimization
- Predictive equipment maintenance
- Real-time production monitoring
- REST API for external integrations
- Interactive analytics dashboard
- Production-ready architecture

---

# 📄 License

This project is licensed under the **MIT License**.

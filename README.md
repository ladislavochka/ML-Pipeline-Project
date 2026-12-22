 <div align="center">

# SERVERLESS REVENUE
# ANOMALY & FORECASTING PIPELINE

### ML Engineering · Data Engineering · Google Cloud Platform

An event-driven machine learning platform for advertising revenue analytics, anomaly detection, and time-series forecasting.

<br>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Forecasting-4B8BBE?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerization-2496ED?style=flat-square&logo=docker&logoColor=white)
![GCP](https://img.shields.io/badge/Google_Cloud-Cloud_Ready-4285F4?style=flat-square&logo=googlecloud&logoColor=white)

<br>

**LOCAL-FIRST · CLOUD-READY · EVENT-DRIVEN**

</div>

---

## 01 / PROJECT OVERVIEW

Modern advertising platforms generate large volumes of performance data. Identifying revenue anomalies, understanding campaign behavior, and predicting future performance require reliable data processing and machine learning infrastructure.

**Serverless Revenue Anomaly & Forecasting Pipeline** is a Data / ML Engineering portfolio project designed to automate this process.

The platform transforms raw advertising metrics into actionable business insights through an integrated machine learning pipeline.

### Core Capabilities

| Module | Description |
|:--|:--|
| **Data Ingestion** | Generation and ingestion of advertising performance data |
| **Data Processing** | Data validation, cleaning, and feature engineering |
| **Anomaly Detection** | Unsupervised anomaly detection using Isolation Forest |
| **Revenue Forecasting** | Time-series forecasting using Holt-Winters |
| **REST API** | Pipeline orchestration and model result delivery through FastAPI |
| **Visualization** | Interactive analytics dashboard built with Streamlit |
| **Cloud Architecture** | Designed for Google Cloud Platform integration |

---

## 02 / SYSTEM ARCHITECTURE

The pipeline follows a modular architecture that separates data ingestion, processing, machine learning, and visualization.

```text
                         DATA SOURCES
                 ┌────────────────────────┐
                 │  Synthetic CSV / API   │
                 │  Google Cloud Pub/Sub  │
                 └────────────┬───────────┘
                              │
                              ▼
                 ┌────────────────────────┐
                 │     DATA INGESTION     │
                 │   data_generator.py    │
                 └────────────┬───────────┘
                              │
                              ▼
                 ┌────────────────────────┐
                 │    DATA PROCESSING     │
                 │                        │
                 │  Validation            │
                 │  Cleaning              │
                 │  Feature Engineering   │
                 └────────────┬───────────┘
                              │
                 ┌────────────┴────────────┐
                 ▼                         ▼
        ┌──────────────────┐      ┌──────────────────┐
        │ ANOMALY DETECTION│      │ REVENUE FORECAST │
        │                  │      │                  │
        │ Isolation Forest │      │  Holt-Winters    │
        │                  │      │                  │
        │ anomaly_score    │      │ predicted_revenue│
        │ is_anomaly       │      │                  │
        │ anomaly_reason   │      │  7-day horizon   │
        └─────────┬────────┘      └─────────┬────────┘
                  │                         │
                  └────────────┬────────────┘
                               │
                               ▼
                 ┌────────────────────────┐
                 │     OUTPUT LAYER       │
                 │                        │
                 │  Processed Data        │
                 │  Model Artifacts       │
                 │  Forecast Results      │
                 └────────────┬───────────┘
                              │
                 ┌────────────┴────────────┐
                 ▼                         ▼
        ┌──────────────────┐      ┌──────────────────┐
        │     FASTAPI      │      │    STREAMLIT     │
        │                  │      │    DASHBOARD     │
        │  REST Endpoints  │      │                  │
        │  Pipeline Control│      │  KPI Analytics   │
        │  Anomaly Results │      │  Anomaly Insights│
        │  Forecast Results│      │  Revenue Forecast│
        └──────────────────┘      └──────────────────┘

                    FUTURE CLOUD LAYER
                 ┌────────────────────────┐
                 │       GCP              │
                 │                        │
                 │  Cloud Run             │
                 │  Cloud Functions       │
                 │  Pub/Sub               │
                 │  BigQuery              │
                 │  IAM                   │
                 └────────────────────────┘
```

---

## 03 / MACHINE LEARNING

### Anomaly Detection

**Algorithm:** Isolation Forest

The model identifies unusual advertising performance patterns by analyzing multiple features simultaneously.

**Input Features**

- Impressions
- Clicks
- Conversions
- Advertising Spend
- Revenue
- CTR
- CPC
- ROAS
- Profit
- Revenue vs. 7-day Moving Average

**Anomaly Categories**

| Category | Interpretation |
|:--|:--|
| `revenue_drop` | Unexpected revenue decrease |
| `spend_spike_low_roas` | Increased spending with declining ROAS |
| `revenue_or_conversion_spike` | Unusual revenue or conversion growth |
| `multivariate_drift` | Abnormal combination of performance metrics |

### Revenue Forecasting

**Algorithm:** Holt-Winters Exponential Smoothing

The forecasting module analyzes historical revenue patterns and generates predictions for future periods.

| Parameter | Configuration |
|:--|:--|
| Target Variable | Daily Revenue |
| Forecast Horizon | 7 days |
| Model | Exponential Smoothing |
| Library | Statsmodels |

---

## 04 / TECHNOLOGY STACK

<div align="center">

| Layer | Technologies |
|:--|:--|
| Language | Python 3.12 |
| Data Processing | Pandas · NumPy |
| Machine Learning | Scikit-learn |
| Forecasting | Statsmodels |
| API | FastAPI · Uvicorn · Pydantic |
| Dashboard | Streamlit · Plotly |
| Model Persistence | Joblib |
| Configuration | Python-dotenv |
| Containerization | Docker · Docker Compose |
| Testing | Pytest |
| Cloud | Google Cloud Platform |

</div>

---

## 05 / PROJECT STRUCTURE

```text
revenue-anomaly-pipeline/
│
├── app/
│   ├── api/
│   │   └── main.py
│   ├── ingestion/
│   │   └── data_generator.py
│   ├── models/
│   │   ├── anomaly_detector.py
│   │   └── revenue_forecaster.py
│   ├── processing/
│   │   └── data_processor.py
│   ├── services/
│   │   ├── alert_service.py
│   │   └── bigquery_service.py
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── generated/
│   ├── processed/
│   └── warehouse/
│
├── models/
├── tests/
│   └── test_pipeline.py
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## 06 / GETTING STARTED

### Requirements

- Python 3.12
- Git
- Docker Desktop (optional)

### Local Installation

**1. Clone the repository**

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd revenue-anomaly-pipeline
```

**2. Create virtual environment**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**4. Configure environment**

```powershell
Copy-Item .env.example .env
```

**5. Generate synthetic data**

```powershell
python -m app.ingestion.data_generator --days 365 --output data/generated/revenue_data.csv
```

**6. Execute ML pipeline**

```powershell
python -m app.main
```

### Start the API

```powershell
uvicorn app.api.main:app --reload --port 8000
```

### Start the Dashboard

Open another PowerShell terminal:

```powershell
streamlit run dashboard/app.py
```

### Docker Deployment

```powershell
docker compose up --build -d
```

---

## 07 / API REFERENCE

| Method | Endpoint | Function |
|:--|:--|:--|
| `GET` | `/health` | Service health check |
| `POST` | `/pipeline/run` | Execute ML pipeline |
| `GET` | `/anomalies?limit=50` | Retrieve detected anomalies |
| `GET` | `/forecast` | Retrieve revenue predictions |

### Local Services

| Service | Address |
|:--|:--|
| FastAPI | `localhost:8000` |
| Swagger UI | `localhost:8000/docs` |
| ReDoc | `localhost:8000/redoc` |
| Streamlit | `localhost:8501` |

---

## 08 / CONFIGURATION

Environment variables are managed through `.env`.

```env
PROJECT_NAME=Revenue Anomaly Pipeline
ENVIRONMENT=local

DATA_PATH=data
MODEL_PATH=models

ANOMALY_CONTAMINATION=0.03
FORECAST_DAYS=7

LOG_LEVEL=INFO
```

**Security Notice:** `.env` is excluded from version control. Use `.env.example` to document required configuration variables without exposing secrets.

---

## 09 / TESTING

Execute the automated test suite:

```powershell
pytest -v
```

Check repository status:

```powershell
git status
```

Commit changes:

```powershell
git add .
git commit -m "feat: implement revenue anomaly detection and forecasting"
```

---

## 10 / DEVELOPMENT ROADMAP

The project is being developed incrementally, starting with a local ML pipeline and progressing toward a production-ready cloud architecture.

**PHASE 01 — LOCAL ML PIPELINE**

- [ ] Data generation
- [ ] Data processing and feature engineering
- [ ] Isolation Forest anomaly detection
- [ ] Holt-Winters revenue forecasting
- [ ] FastAPI integration
- [ ] Streamlit dashboard
- [ ] Docker Compose

**PHASE 02 — DATA ENGINEERING**

- [ ] Advanced data validation
- [ ] Structured logging
- [ ] Data quality monitoring
- [ ] Automated pipeline testing
- [ ] Data ingestion improvements

**PHASE 03 — GOOGLE CLOUD PLATFORM**

- [ ] Google Cloud Pub/Sub integration
- [ ] Cloud Run deployment
- [ ] Cloud Functions event processing
- [ ] BigQuery data warehouse
- [ ] IAM and service account configuration

**PHASE 04 — PRODUCTION & MONITORING**

- [ ] GitHub Actions CI/CD
- [ ] Automated cloud deployment
- [ ] Slack / Email notifications
- [ ] Cloud Logging and Monitoring
- [ ] ML model performance monitoring

---

<div align="center">

## ENGINEERED FOR INSIGHTS.

**From advertising data to intelligent revenue analytics.**

<br>

Python · Machine Learning · Data Engineering · GCP

<br>

<sub>© 2026 · Educational Portfolio Project</sub>

</div>
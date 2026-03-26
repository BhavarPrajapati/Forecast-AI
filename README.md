# ForecastAI — AI-Powered Demand Forecasting Platform

![ForecastAI](https://img.shields.io/badge/ForecastAI-v2.0-00d4aa?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.13-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-009688?style=flat-square&logo=fastapi)
![Gemini](https://img.shields.io/badge/Google_Gemini-AI_Insights-4285F4?style=flat-square&logo=google)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

A complete demand forecasting platform — from CSV upload to AI-powered business insights, all in one place.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Live Demo](#live-demo)
3. [Features](#features)
4. [Architecture](#architecture)
5. [Pages & Screens](#pages--screens)
6. [ML Models](#ml-models)
7. [AI Insights — Gemini](#ai-insights--gemini)
8. [Dataset Format](#dataset-format)
9. [Tech Stack](#tech-stack)
10. [Folder Structure](#folder-structure)
11. [Quick Start](#quick-start)
12. [API Reference](#api-reference)
13. [Environment Variables](#environment-variables)
14. [Docker Deployment](#docker-deployment)
15. [Known Limitations](#known-limitations)

---

## Project Overview

ForecastAI is a full-stack web application that helps businesses predict future demand from their historical data.

**Core problem it solves:** *"How much inventory do I need next month?"*

The platform:
- Ingests historical CSV data with any column structure
- Automatically trains multiple ML models
- Generates 7 to 90-day forecasts with confidence intervals
- Produces actionable business insights powered by Google Gemini AI
- Visualizes seasonality, trends, and patterns through interactive charts

---

## Live Demo

```
Frontend : http://localhost:5500
Backend  : http://localhost:8000
API Docs : http://localhost:8000/api/docs
```

Default credentials:
```
Email    : admin@forecastai.com
Password : Admin@123!
```

---

## Features

### Data Management
- CSV and Excel file upload via drag-drop or file browser
- Accepts any column structure — automatically detects the demand column
- Built-in sample dataset (9,135 rows, 5 products, 2020–2024)
- Data quality report — missing cells, duplicates, null counts
- Dataset preview table with column statistics
- Orphan file auto-cleanup — if a file is deleted, its DB record is removed automatically

### Dashboard
- Dataset selector banner at the top — choose any uploaded dataset from a dropdown
- "Build Dashboard" button — generates a complete dashboard from the selected dataset in one click
- Dynamic chart titles — automatically update with dataset and product names
- KPI cards — Total Demand, Avg Daily Demand, Products Tracked
- Product filter — filter the trend chart by a specific product
- 5 charts — Demand Trend, By Product Category, Day-of-Week Pattern, Monthly Volume, Year-over-Year

### Model Training
- 7 models available — ARIMA, SARIMA, Prophet, LSTM, Linear Regression, Logistic Regression, Random Forest
- Asynchronous background training — UI stays responsive during training
- Real-time progress polling — status updates every 3 seconds
- Automatic best-model selection based on RMSE
- Model comparison table — Accuracy, MSE, MAE, RMSE side-by-side
- Actual vs Predicted evaluation chart
- Data cleaning report — duplicates removed, nulls filled

### Forecasting
- Horizon buttons — 7, 14, 30, 60, 90 days
- Model override — choose a specific model or use Auto (best model)
- Forecast chart — actual + predicted + 95% confidence interval band
- Daily forecast table — date-wise predictions with lower/upper bounds
- vs Average column — each day compared against the mean

### Analytics
- Dataset and product filter
- Time series decomposition — Trend + Seasonality + Residual
- Demand distribution histogram
- Promotions impact chart — promotion vs no-promotion demand comparison
- Data quality summary panel

### AI Insights (Google Gemini)
- Real AI-generated business insights via Google Gemini API
- 5 insight categories — Inventory, Pricing, Supply Chain, Marketing, Risk
- Priority badges — High, Medium, Low
- Executive summary
- Urgent alert when a demand surge or drop is predicted
- Automatic fallback — if Gemini quota is exhausted, intelligent rule-based insights are used instead

### Platform
- JWT authentication — Login and Register
- Role-based access — Admin, Business, Viewer
- Dark theme UI — Industrial Precision design system
- Responsive layout — sidebar collapses on smaller screens
- Toast notifications — success, error, warning, info
- API status indicator — green/red dot in the header

---

## Architecture

```
Browser (Vanilla JS SPA)
    index.html + app.js + charts.js + api.js + style.css
         |
         | HTTP/JSON  (CORS: allow all origins)
         |
FastAPI Backend (Python 3.13)
    app.py — routes, middleware, background tasks
         |
    ┌────┴──────────────────────────────────┐
    │                                       │
Services                               SQLite DB
    forecasting.py   — ML pipeline          users
    preprocessing.py — data cleaning        datasets
    insights.py      — Gemini AI            training_jobs
    helpers.py       — JWT, hashing         forecast_results
         |
    saved_models/
    pipeline_*.pkl   — persisted models
```

**Key design decisions:**
- **FastAPI** — native async support, auto OpenAPI docs, Pydantic validation
- **Background tasks** — training is async; UI polls `/api/models/status/{job_id}` every 3s
- **`_resolve_column()`** — case-insensitive column detection; any CSV works
- **`_infer_target_column()`** — detects demand, sales, target, y, quantity automatically
- **Orphan cleanup** — both `list_datasets` and the train endpoint verify file existence before proceeding
- **CORS `allow_origins: ["*"]`** — open for local development across any port

---

## Pages & Screens

### 1. Auth Screen
Login and Register forms. JWT token is stored in localStorage.

### 2. Dashboard
A dataset selector bar sits at the top containing:
- Dropdown — lists all uploaded datasets
- Meta info — row count and date range of the selected dataset
- "Build Dashboard" button — click to rebuild all charts and KPIs from the selected dataset
- "+ Upload" shortcut button

Below are KPI cards and 5 charts driven by the selected dataset.

### 3. Upload Data
- Drag-drop zone or file browser
- "Load Sample Dataset" button — loads the built-in 9,135-row dataset
- Upload progress bar
- Preview table — first 10 rows
- Data quality summary
- "Train Models" button — navigates directly to the Train page

### 4. Train Models
- Dataset dropdown
- Product category dropdown — auto-populated from the selected dataset
- Model selection — choose from 7 available models
- "Start Training" button
- Progress section — spinner + per-model progress bar
- Results section — comparison table, metrics chart, evaluation chart
- "Generate Forecast" button

### 5. Forecasts
- Horizon buttons — 7 / 14 / 30 / 60 / 90 days
- Model override dropdown
- "Generate Forecast" button
- Forecast chart with confidence interval band
- Stats grid — Model, RMSE, MAPE, R²
- Daily forecast table

### 6. Analytics
- Dataset and product filter
- Decomposition chart — Observed, Trend, Seasonal, Residual
- Demand distribution histogram
- Promotions impact bar chart

### 7. AI Insights
- Insights generated by Google Gemini (or rule-based fallback)
- 5 insight cards with type, priority, description, and expected impact
- Executive summary
- Urgent alert banner when critical action is needed

---

## ML Models

### ARIMA
AutoRegressive Integrated Moving Average. Best for stationary, non-seasonal time series. Grid search over (p, d, q) parameters to minimise AIC.

### SARIMA
Seasonal ARIMA with weekly period (s=7). Captures day-of-week retail patterns effectively.

### Prophet
Facebook's decomposable time series model. Handles holidays, multiple seasonalities, and missing data natively. Best for long-horizon forecasts with promotion or holiday effects.

### LSTM
Bidirectional Long Short-Term Memory neural network. Learns complex non-linear patterns. Uses a 90-day sliding window, Huber loss, early stopping, and ReduceLR on plateau.

### Linear Regression / Logistic Regression / Random Forest
Scikit-learn based models. Fast to train and provide a strong baseline.

### Auto-Selection
```
Best Model = argmin(RMSE) across all trained models
```
Evaluated on an 80/20 time-aware train/test split.

---

## AI Insights — Gemini

The `InsightsGenerator` class lives in `backend/services/insights.py`.

**Flow:**
1. After a forecast is generated, metrics and demand stats are collected
2. A structured prompt is sent to the Gemini API
3. Gemini returns 5 insights in JSON format
4. If Gemini fails (quota / network), the rule-based fallback triggers automatically

**Models attempted in order:**
```
gemini-2.5-flash-preview-04-17
gemini-2.0-flash
gemini-2.0-flash-lite
gemini-1.5-flash
gemini-1.5-flash-8b
```

**Insight categories:**
| Category | Focus |
|----------|-------|
| `inventory` | Stock levels, reorder points, EOQ optimisation |
| `pricing` | Dynamic pricing, discount windows |
| `supply_chain` | Lead times, supplier coordination |
| `marketing` | Campaign timing, promotional calendar |
| `risk` | Forecast uncertainty, data quality alerts |

---

## Dataset Format

The platform accepts any CSV file. The following columns are auto-detected:

| Column Type | Accepted Names |
|-------------|---------------|
| Demand / Target | `demand`, `sales`, `target`, `y`, `quantity`, `qty` |
| Date | `date`, `timestamp`, `datetime`, `ds` |
| Product | `product_category`, `product`, `product_id`, `category`, `item` |

- If no date column is found, a synthetic timeline is generated starting from 2020-01-01.
- If no demand column is found, the first numeric column is used as the target.

**Built-in sample dataset columns:**
```
date, product_category, demand, price, promotion,
is_holiday, temperature, competitor_price, stock_level, marketing_spend
```

9,135 rows | 5 products | 2020–2024 | Electronics, Clothing, Food, Home_Appliances, Sports

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI 0.104, Python 3.13 |
| ML | statsmodels, prophet, tensorflow, scikit-learn |
| AI Insights | Google Gemini (google-genai SDK) |
| ORM | SQLAlchemy 2.0 |
| Database | SQLite (dev) / PostgreSQL (prod) |
| Auth | PyJWT + bcrypt |
| Frontend | Vanilla JS, Chart.js 4.4, chartjs-adapter-date-fns |
| Fonts | Syne, DM Serif Display, JetBrains Mono |
| Container | Docker + Docker Compose |
| Config | python-dotenv |

---

## Folder Structure

```
forcastai/
├── .env                          # Environment variables (keep secret)
├── .env.example                  # Template for .env
├── Dockerfile                    # Backend Docker image
├── docker-compose.yml            # Full stack orchestration
├── ci.yml                        # CI/CD pipeline config
├── README.md                     # This file
│
├── data/
│   ├── sample_demand.csv         # Built-in 9,135-row sample dataset
│   └── generate_sample_data.py   # Script to regenerate sample data
│
├── frontend/
│   ├── index.html                # Main SPA shell
│   └── assets/
│       ├── css/
│       │   └── style.css         # Full design system (dark theme)
│       └── js/
│           ├── api.js            # API client, Auth, MockData
│           ├── app.js            # Router, page controllers, app state
│           └── charts.js         # Chart.js wrappers
│
└── backend/
    ├── app.py                    # FastAPI app — all routes and middleware
    ├── requirements.txt          # Python dependencies
    ├── forecastai.db             # SQLite database
    ├── models/
    │   └── db_models.py          # SQLAlchemy ORM models
    ├── services/
    │   ├── forecasting.py        # ML training pipeline
    │   ├── preprocessing.py      # Data cleaning and feature engineering
    │   └── insights.py           # Google Gemini AI insights generator
    ├── utils/
    │   └── helpers.py            # JWT, password hashing, validators
    ├── tests/
    │   └── test_api.py           # pytest test suite
    ├── saved_models/             # Trained model .pkl files
    ├── uploads/                  # User-uploaded CSV files
    └── logs/                     # Application logs
```

---

## Quick Start

### Prerequisites
- Python 3.11 or higher
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/your-username/forcastai.git
cd forcastai

# 2. Set up environment variables
cp .env.example .env
# Add your GEMINI_API_KEY to .env

# 3. Install dependencies
pip install -r backend/requirements.txt
pip install google-genai python-dotenv

# 4. Start the backend
cd backend
python3 -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# 5. Start the frontend (in a new terminal)
cd frontend
python3 -m http.server 5500
```

Open in browser: **http://localhost:5500**

Login with: `admin@forecastai.com` / `Admin@123!`

---

## API Reference

All endpoints require `Authorization: Bearer <token>` except the health check.

### Auth
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/auth/register` | Create a new account |
| POST | `/api/auth/login` | Get a JWT token |
| GET | `/api/auth/me` | Get current user info |

### Datasets
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/datasets/upload` | Upload a CSV file |
| GET | `/api/datasets` | List all datasets |
| GET | `/api/datasets/{id}/preview` | First 20 rows + stats |
| GET | `/api/datasets/sample` | Download built-in sample CSV |

### Models
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/models/train` | Start a training job |
| GET | `/api/models/status/{job_id}` | Poll job progress |
| GET | `/api/models/jobs` | Training history |

### Forecasts
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/forecast` | Generate a forecast |

### Analytics
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/analytics/dashboard?dataset_id=X` | KPIs and chart data |
| GET | `/api/analytics/seasonality/{id}` | Decomposition data |

### System
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check (public) |
| GET | `/api/system/stats` | Admin-only system metrics |

Full interactive docs: **http://localhost:8000/api/docs**

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `SECRET_KEY` | Yes | Application secret key (min 32 chars) |
| `JWT_SECRET_KEY` | Yes | JWT signing key |
| `DATABASE_URL` | Yes | `sqlite:///./forecastai.db` or a PostgreSQL URL |
| `GEMINI_API_KEY` | No | Google Gemini API key for AI insights |
| `UPLOAD_DIR` | No | Upload folder path (default: `./uploads`) |
| `MODELS_DIR` | No | Models folder path (default: `./saved_models`) |
| `LOG_LEVEL` | No | `INFO`, `DEBUG`, or `WARNING` |

---

## Docker Deployment

```bash
# Build and start all services
docker-compose up --build

# Run in background
docker-compose up -d

# View logs
docker-compose logs -f backend

# Stop all services
docker-compose down
```

---

## Known Limitations

- Gemini free tier has a limited daily quota — the rule-based fallback activates automatically when the quota is exhausted
- LSTM training is slow on CPU — a GPU is recommended for production use
- SQLite is suitable for single-user development — use PostgreSQL for multi-user production deployments
- Saved models are in `.pkl` format — retraining is required if the Python version changes

---

*Built with FastAPI · TensorFlow · Prophet · Chart.js · Google Gemini*

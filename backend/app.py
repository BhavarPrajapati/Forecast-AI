import os
import uuid
import json
import logging
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, List, Dict, Any

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import numpy as np

from fastapi import (FastAPI, HTTPException, Depends, UploadFile, File,
                     BackgroundTasks, status, Request)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, EmailStr, validator

from models.db_models import (
    init_db, get_db, User, Dataset, TrainingJob, ForecastResult,
    ActivityLog, ModelStatus, UserRole, SessionLocal
)
from services.forecasting import DemandForecastingPipeline
from services.preprocessing import DataPreprocessor
from services.insights import InsightsGenerator
from utils.helpers import (
    hash_password, verify_password, create_access_token, decode_token,
    validate_email, validate_upload_file, compute_demand_stats,
    generate_job_id, setup_logging
)

setup_logging()
logger = logging.getLogger(__name__)

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
MODELS_DIR = os.getenv("MODELS_DIR", "saved_models")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

active_jobs: Dict[str, Dict] = {}

def _resolve_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lowered = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None

def _build_analysis_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    working = df.copy()
    date_col = _resolve_column(working, ["date", "timestamp", "datetime", "ds"])
    has_date_column = bool(date_col)

    if has_date_column:
        working["__date__"] = pd.to_datetime(working[date_col], errors="coerce")
        if working["__date__"].isna().all():
            has_date_column = False
    if not has_date_column:
        working["__date__"] = pd.date_range(start="2020-01-01", periods=len(working), freq="D")

    working = working.sort_values("__date__").reset_index(drop=True)
    return working, has_date_column

def _compute_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    null_counts = df.isnull().sum().to_dict()
    missing_total = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    demand_col = _resolve_column(df, ["demand"])
    quality = {
        "missing_cells": missing_total,
        "duplicate_rows": duplicate_rows,
        "null_counts": null_counts,
        "rows_with_any_null": int(df.isnull().any(axis=1).sum()),
        "columns_with_nulls": int(sum(1 for v in null_counts.values() if v > 0)),
        "negative_demand_rows": 0,
    }
    if demand_col:
        demand_vals = pd.to_numeric(df[demand_col], errors="coerce")
        quality["negative_demand_rows"] = int((demand_vals < 0).fillna(False).sum())
    quality["numeric_columns"] = numeric_cols
    return quality

def _json_safe(obj: Any):
    if isinstance(obj, float):
        if obj != obj or obj == float('inf') or obj == float('-inf'):
            return None
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if v != v or v == float('inf') or v == float('-inf'):
            return None
        return v
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return str(obj)

def _infer_target_column(df: pd.DataFrame) -> Optional[str]:
    demand_col = _resolve_column(df, ["demand", "sales", "target", "y", "quantity", "qty"])
    if demand_col:
        return demand_col
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return numeric_cols[0] if numeric_cols else None

def _prepare_training_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, Any]]:
    cleaned = df.copy()
    report = {
        "input_rows": int(len(cleaned)),
        "input_columns": int(len(cleaned.columns)),
        "duplicates_removed": 0,
        "nulls_filled": 0,
        "target_source_column": None,
    }

    before_dupes = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = int(before_dupes - len(cleaned))

    target_col = _infer_target_column(cleaned)
    if not target_col:
        cleaned["__synthetic_target__"] = np.arange(1, len(cleaned) + 1, dtype=float)
        target_col = "__synthetic_target__"
    report["target_source_column"] = str(target_col)

    cleaned["demand"] = pd.to_numeric(cleaned[target_col], errors="coerce")

    nulls_before = int(cleaned.isnull().sum().sum())
    for col in cleaned.columns:
        if cleaned[col].dtype.kind in "biufc":
            median_val = cleaned[col].median()
            cleaned[col] = cleaned[col].fillna(0 if pd.isna(median_val) else median_val)
        else:
            mode_vals = cleaned[col].mode(dropna=True)
            fill_val = str(mode_vals.iloc[0]) if len(mode_vals) else "unknown"
            cleaned[col] = cleaned[col].fillna(fill_val)
    nulls_after = int(cleaned.isnull().sum().sum())
    report["nulls_filled"] = int(max(0, nulls_before - nulls_after))

    cleaned["demand"] = cleaned["demand"].astype(float).clip(lower=0)

    analysis_df, has_date_column = _build_analysis_frame(cleaned)
    cleaned["date"] = analysis_df["__date__"]
    report["has_real_date_column"] = bool(has_date_column)

    product_col = _resolve_column(cleaned, ["product_category", "product", "product_id", "category", "item"])
    if product_col:
        cleaned["product_category"] = cleaned[product_col].astype(str)
    else:
        cleaned["product_category"] = "default"

    return cleaned, report

app = FastAPI(
    title="AI Demand Forecasting System",
    description="Production-grade demand forecasting using ARIMA, SARIMA, Prophet, and LSTM",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup():
    init_db()
    logger.info("✅ Database initialized")
    logger.info("🚀 ForecastAI API Server started")

class UserCreate(BaseModel):
    email: str
    username: str
    password: str
    full_name: Optional[str] = None
    company: Optional[str] = None

    @validator("password")
    def password_strength(cls, v):
        if len(v) < 6:
            raise ValueError("Password must be at least 6 characters")
        return v

class UserLogin(BaseModel):
    email: str
    password: str

class TrainRequest(BaseModel):
    dataset_id: int
    product: str
    models: Optional[List[str]] = ["ARIMA"]

class ForecastRequest(BaseModel):
    job_id: str
    product: str
    steps: int = 30
    model_name: Optional[str] = None

async def get_current_user(request: Request, db=Depends(get_db)) -> User:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing authentication token")

    token = auth_header.split(" ")[1]
    payload = decode_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    user_id = payload.get("sub")
    try:
        user_id = int(user_id)
    except (TypeError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid token payload")
    user = db.query(User).filter(User.id == user_id).first()
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User not found or inactive")
    return user

async def require_admin(current_user: User = Depends(get_current_user)) -> User:
    if current_user.role != UserRole.ADMIN:
        raise HTTPException(status_code=403, detail="Admin access required")
    return current_user

@app.post("/api/auth/register", tags=["Authentication"])
async def register(user_data: UserCreate, db=Depends(get_db)):
    if not validate_email(user_data.email):
        raise HTTPException(status_code=400, detail="Invalid email format")

    if db.query(User).filter(User.email == user_data.email).first():
        raise HTTPException(status_code=400, detail="Email already registered")
    if db.query(User).filter(User.username == user_data.username).first():
        raise HTTPException(status_code=400, detail="Username already taken")

    user = User(
        email=user_data.email,
        username=user_data.username,
        hashed_password=hash_password(user_data.password),
        full_name=user_data.full_name,
        company=user_data.company,
        role=UserRole.BUSINESS,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token({"sub": str(user.id), "email": user.email, "role": user.role})
    return {"message": "Registration successful", "token": token, "user": {
        "id": user.id, "email": user.email, "username": user.username,
        "role": user.role, "full_name": user.full_name
    }}

@app.post("/api/auth/login", tags=["Authentication"])
async def login(credentials: UserLogin, db=Depends(get_db)):
    user = db.query(User).filter(User.email == credentials.email).first()
    if not user or not verify_password(credentials.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account is deactivated")

    user.last_login = datetime.utcnow()
    db.commit()

    token = create_access_token({"sub": str(user.id), "email": user.email, "role": user.role})
    return {
        "token": token,
        "token_type": "bearer",
        "expires_in": 86400,
        "user": {
            "id": user.id, "email": user.email,
            "username": user.username, "role": user.role,
            "full_name": user.full_name, "company": user.company,
        }
    }

@app.get("/api/auth/me", tags=["Authentication"])
async def get_me(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id, "email": current_user.email,
        "username": current_user.username, "role": current_user.role,
        "full_name": current_user.full_name, "company": current_user.company,
        "created_at": current_user.created_at,
    }

@app.post("/api/datasets/upload", tags=["Data"])
async def upload_dataset(
    file: UploadFile = File(...),
    description: Optional[str] = None,
    current_user: User = Depends(get_current_user),
    db=Depends(get_db)
):
    file_content = await file.read()
    is_valid, error_msg = validate_upload_file(file.filename, len(file_content))
    if not is_valid:
        raise HTTPException(status_code=400, detail=error_msg)

    dataset_id = str(uuid.uuid4())[:8]
    filename = f"{dataset_id}_{file.filename}"
    filepath = os.path.join(UPLOAD_DIR, filename)

    with open(filepath, "wb") as f:
        f.write(file_content)

    try:
        df = pd.read_csv(filepath)
        target_col = _infer_target_column(df)
        if target_col and target_col != "demand":
            df = df.rename(columns={target_col: "demand"})
        elif not target_col:
            df["demand"] = np.nan

        df["demand"] = pd.to_numeric(df["demand"], errors="coerce")
        analysis_df, has_date_column = _build_analysis_frame(df)
        product_col = _resolve_column(df, ["product_category", "product", "product_id", "category", "item"])
        products = (
            df[product_col].dropna().astype(str).unique().tolist()
            if product_col
            else ["default"]
        )
        data_quality = _compute_data_quality(df)

    except pd.errors.ParserError:
        os.remove(filepath)
        raise HTTPException(status_code=400, detail="Invalid CSV format")

    dataset = Dataset(
        name=file.filename,
        filename=filename,
        filepath=filepath,
        file_size_bytes=len(file_content),
        row_count=len(df),
        column_count=len(df.columns),
        columns_json=json.dumps(df.columns.tolist()),
        date_range_start=str(analysis_df["__date__"].min().date()) if has_date_column else None,
        date_range_end=str(analysis_df["__date__"].max().date()) if has_date_column else None,
        products_json=json.dumps(products),
        description=description or f"Uploaded by {current_user.username}",
        owner_id=current_user.id,
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)

    logger.info(f"Dataset uploaded: {filename} ({len(df):,} rows) by {current_user.email}")

    def _sanitize(obj):
        if isinstance(obj, float) and (obj != obj or abs(obj) == float('inf')):
            return None
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        return obj

    return {
        "message": "Dataset uploaded successfully",
        "dataset_id": dataset.id,
        "rows": len(df),
        "columns": df.columns.tolist(),
        "has_date_column": has_date_column,
        "date_range": {
            "start": str(analysis_df["__date__"].min().date()) if has_date_column else None,
            "end": str(analysis_df["__date__"].max().date()) if has_date_column else None
        },
        "products": products,
        "data_quality": _sanitize(data_quality),
        "file_size_mb": round(len(file_content) / 1024 / 1024, 2),
    }

@app.get("/api/datasets", tags=["Data"])
async def list_datasets(current_user: User = Depends(get_current_user), db=Depends(get_db)):
    datasets = db.query(Dataset).filter(Dataset.owner_id == current_user.id).all()
    valid = []
    for d in datasets:
        if not os.path.exists(d.filepath):
            db.delete(d)
            db.commit()
            continue
        valid.append(d)
    return [{
        "id": d.id, "name": d.name, "row_count": d.row_count,
        "date_range": {"start": d.date_range_start, "end": d.date_range_end},
        "products": d.products, "uploaded_at": d.uploaded_at,
        "file_size_mb": round((d.file_size_bytes or 0) / 1024 / 1024, 2),
    } for d in valid]

@app.get("/api/datasets/{dataset_id}/preview", tags=["Data"])
async def preview_dataset(
    dataset_id: int,
    rows: int = 20,
    current_user: User = Depends(get_current_user),
    db=Depends(get_db)
):
    dataset = db.query(Dataset).filter(
        Dataset.id == dataset_id, Dataset.owner_id == current_user.id
    ).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = pd.read_csv(dataset.filepath)
    analysis_df, has_date_column = _build_analysis_frame(df)
    duplicate_rows = int(df.duplicated().sum())

    return {
        "columns": df.columns.tolist(),
        "preview": df.head(rows).to_dict(orient="records"),
        "shape": [len(df), len(df.columns)],
        "dtypes": df.dtypes.astype(str).to_dict(),
        "stats": df.describe(include="all").to_dict(),
        "has_date_column": has_date_column,
        "date_range": {
            "start": str(analysis_df["__date__"].min().date()) if has_date_column else None,
            "end": str(analysis_df["__date__"].max().date()) if has_date_column else None,
        },
        "null_counts": df.isnull().sum().to_dict(),
        "duplicate_rows": duplicate_rows,
        "data_quality": _compute_data_quality(df),
    }

@app.get("/api/datasets/sample", tags=["Data"])
async def get_sample_dataset():
    sample_path = os.path.join("../data", "sample_demand.csv")
    if not os.path.exists(sample_path):
        from data.generate_sample_data import generate_demand_data
        generate_demand_data(output_path=sample_path)
    return FileResponse(sample_path, filename="sample_demand.csv", media_type="text/csv")

def run_training_job(job_id: str, dataset_path: str, product: str, models: List[str], db_session):
    active_jobs[job_id]["status"] = "training"
    logger.info(f"Starting training job {job_id} for {product}")

    try:
        raw_df = pd.read_csv(dataset_path)
        analysis_df, cleaning_report = _prepare_training_dataframe(raw_df)

        pipeline = DemandForecastingPipeline(model_dir=MODELS_DIR)
        comparison = pipeline.train_all(analysis_df, product=product, models=models)
        model_path = pipeline.save(product)

        if "product_category" in analysis_df.columns:
            series = analysis_df[analysis_df["product_category"] == product]["demand"].values
        else:
            series = analysis_df["demand"].values
        stats = compute_demand_stats(series)

        job = db_session.query(TrainingJob).filter(TrainingJob.job_id == job_id).first()
        if job:
            job.status = ModelStatus.COMPLETED
            job.model_path = model_path
            job.best_model = pipeline.best_model_name
            job.completed_at = datetime.utcnow()
            job.training_time_seconds = pipeline.training_metadata.get("training_time_seconds")
            job.train_samples = pipeline.training_metadata.get("train_samples")
            job.test_samples = pipeline.training_metadata.get("test_samples")

            for model_name in ["ARIMA", "SARIMA", "Prophet", "LSTM"]:
                m = pipeline.metrics.get(model_name, {})
                prefix = model_name.lower()
                setattr(job, f"{prefix}_rmse", m.get("rmse"))
                setattr(job, f"{prefix}_mae", m.get("mae"))
                setattr(job, f"{prefix}_mape", m.get("mape"))
                setattr(job, f"{prefix}_r2", m.get("r2"))

            if pipeline.best_model_name:
                best_m = pipeline.metrics.get(pipeline.best_model_name, {})
                job.best_rmse = best_m.get("rmse")
                job.best_mape = best_m.get("mape")

            db_session.commit()

        active_jobs[job_id].update({
            "status": "completed",
            "best_model": pipeline.best_model_name,
            "comparison": comparison,
            "metadata": pipeline.training_metadata,
            "demand_stats": stats,
            "cleaning_report": cleaning_report,
            "selected_model": models[0] if models else pipeline.best_model_name,
            "metrics": pipeline.metrics.get(pipeline.best_model_name, {}),
            "evaluation": {
                "dates": pipeline.training_metadata.get("test_dates", []),
                "actual": pipeline.training_metadata.get("test_actuals", []),
                "predicted": pipeline.training_metadata.get(f"{pipeline.best_model_name}_predictions", []),
            },
            "completed_at": datetime.now().isoformat(),
        })
        logger.info(f"✅ Training job {job_id} completed. Best: {pipeline.best_model_name}")

    except Exception as e:
        logger.error(f"Training job {job_id} failed: {e}", exc_info=True)
        active_jobs[job_id]["status"] = "failed"
        active_jobs[job_id]["error"] = str(e)

        job = db_session.query(TrainingJob).filter(TrainingJob.job_id == job_id).first()
        if job:
            job.status = ModelStatus.FAILED
            job.error_message = str(e)
            db_session.commit()
    finally:
        db_session.close()

@app.post("/api/models/train", tags=["Models"])
async def train_model(
    request: TrainRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db=Depends(get_db)
):
    dataset = db.query(Dataset).filter(
        Dataset.id == request.dataset_id, Dataset.owner_id == current_user.id
    ).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if not os.path.exists(dataset.filepath):
        db.delete(dataset)
        db.commit()
        raise HTTPException(status_code=404, detail="Dataset file missing — please re-upload it")

    job_id = generate_job_id()
    job = TrainingJob(
        job_id=job_id,
        product=request.product,
        status=ModelStatus.PENDING,
        dataset_id=dataset.id,
        user_id=current_user.id,
    )
    db.add(job)
    db.commit()

    active_jobs[job_id] = {
        "job_id": job_id,
        "product": request.product,
        "status": "pending",
        "started_at": datetime.now().isoformat(),
    }

    background_db = SessionLocal()
    background_tasks.add_task(
        run_training_job, job_id, dataset.filepath, request.product, request.models or ["ARIMA"], background_db
    )

    logger.info(f"Training job queued: {job_id} for {request.product}")
    return {
        "message": "Training started",
        "job_id": job_id,
        "product": request.product,
        "status": "pending",
        "poll_url": f"/api/models/status/{job_id}",
    }

@app.get("/api/models/status/{job_id}", tags=["Models"])
async def get_training_status(job_id: str, current_user: User = Depends(get_current_user)):
    job_info = active_jobs.get(job_id)
    if not job_info:
        raise HTTPException(status_code=404, detail="Job not found")

    def _safe_value(value: Any):
        if isinstance(value, float):
            if value != value or value == float('inf') or value == float('-inf'):
                return None
            return value
        if isinstance(value, dict):
            return {str(k): _safe_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_safe_value(v) for v in value]
        if isinstance(value, tuple):
            return [_safe_value(v) for v in value]
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            v = float(value)
            if v != v or v == float('inf') or v == float('-inf'):
                return None
            return v
        if isinstance(value, (np.ndarray,)):
            return value.tolist()
        if isinstance(value, (pd.Timestamp, datetime)):
            return value.isoformat()
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    safe_payload = {
        "job_id": _safe_value(job_info.get("job_id")),
        "product": _safe_value(job_info.get("product")),
        "status": _safe_value(job_info.get("status")),
        "started_at": _safe_value(job_info.get("started_at")),
        "completed_at": _safe_value(job_info.get("completed_at")),
        "best_model": _safe_value(job_info.get("best_model")),
        "comparison": _safe_value(job_info.get("comparison", [])),
        "metadata": _safe_value(job_info.get("metadata", {})),
        "metrics": _safe_value(job_info.get("metrics", {})),
        "evaluation": _safe_value(job_info.get("evaluation", {})),
        "cleaning_report": _safe_value(job_info.get("cleaning_report", {})),
        "selected_model": _safe_value(job_info.get("selected_model")),
        "error": _safe_value(job_info.get("error")),
    }
    return safe_payload

@app.get("/api/models/jobs", tags=["Models"])
async def list_training_jobs(current_user: User = Depends(get_current_user), db=Depends(get_db)):
    jobs = db.query(TrainingJob).filter(TrainingJob.user_id == current_user.id).all()
    return [{
        "job_id": j.job_id, "product": j.product, "status": j.status,
        "best_model": j.best_model, "best_mape": j.best_mape,
        "started_at": j.started_at, "completed_at": j.completed_at,
    } for j in jobs]

@app.post("/api/forecast", tags=["Forecasting"])
async def generate_forecast(
    request: ForecastRequest,
    current_user: User = Depends(get_current_user),
    db=Depends(get_db)
):
    job_info = active_jobs.get(request.job_id)
    if not job_info or job_info.get("status") != "completed":
        raise HTTPException(status_code=400, detail="Training job not completed yet")

    try:
        pipeline = DemandForecastingPipeline.load(request.product, model_dir=MODELS_DIR)
        forecast = pipeline.forecast(
            product=request.product,
            steps=request.steps,
            model_name=request.model_name
        )

        demand_stats = job_info.get("demand_stats", {})
        demand_stats["change_pct"] = (
            (sum(forecast["predictions"]) / len(forecast["predictions"]) - demand_stats.get("mean", 1))
            / max(demand_stats.get("mean", 1), 1) * 100
        )

        try:
            insights_gen = InsightsGenerator(api_key=os.getenv("GEMINI_API_KEY"), provider="gemini")
            insights = insights_gen.generate(
                product=request.product,
                metrics={**forecast["metrics"], "best_model": forecast["model"]},
                demand_stats=demand_stats,
                forecast=forecast
            )
        except Exception as e:
            logger.warning(f"Insights generation failed: {e}. Using rule-based fallback.")
            insights_gen = InsightsGenerator(api_key=None)
            insights = insights_gen._rule_based_insights({
                "product": request.product,
                "best_model": forecast["model"],
                "rmse": float(forecast["metrics"].get("rmse") or 0),
                "mape": float(forecast["metrics"].get("mape") or 0),
                "mae": float(forecast["metrics"].get("mae") or 0),
                "r2": float(forecast["metrics"].get("r2") or 0),
                "avg_demand": float(demand_stats.get("mean") or 0),
                "peak_demand": float(demand_stats.get("max") or 0),
                "min_demand": float(demand_stats.get("min") or 0),
                "trend": demand_stats.get("trend", "stable"),
                "forecast_avg": sum(forecast.get("predictions", [0])) / max(len(forecast.get("predictions", [1])), 1),
                "change_pct": float(demand_stats.get("change_pct") or 0),
            })

        return {
            **forecast,
            "insights": insights,
            "demand_stats": demand_stats,
        }

    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No trained model found. Train first.")
    except Exception as e:
        logger.error(f"Forecast error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Forecast failed: {str(e)}")

@app.get("/api/analytics/dashboard", tags=["Analytics"])
async def get_dashboard(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db=Depends(get_db)
):
    dataset = db.query(Dataset).filter(
        Dataset.id == dataset_id, Dataset.owner_id == current_user.id
    ).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    raw_df = pd.read_csv(dataset.filepath)
    quality = _compute_data_quality(raw_df)
    df, has_date_column = _build_analysis_frame(raw_df)
    demand_col = _resolve_column(df, ["demand", "sales", "target", "y", "quantity", "qty"])
    if demand_col and demand_col != "demand":
        df = df.rename(columns={demand_col: "demand"})
    elif not demand_col:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            df["demand"] = pd.to_numeric(df[numeric_cols[0]], errors="coerce").fillna(0)
        else:
            df["demand"] = 0.0
    df["demand"] = pd.to_numeric(df["demand"], errors="coerce").fillna(0)

    df["month"] = df["__date__"].dt.to_period("M").astype(str)
    df["year"] = df["__date__"].dt.year
    df["week"] = df["__date__"].dt.isocalendar().week.astype(int)
    df["day_of_week"] = df["__date__"].dt.day_name()

    total_demand = float(df["demand"].sum())
    avg_daily = float(df["demand"].mean())
    peak_day = df.loc[df["demand"].idxmax()]

    monthly = df.groupby("month")["demand"].sum().reset_index()
    monthly_list = monthly.to_dict(orient="records")

    if "product_category" in df.columns:
        by_product = df.groupby("product_category")["demand"].agg(
            ["sum", "mean", "max", "std"]
        ).round(2).to_dict(orient="index")
    else:
        by_product = {"All": {"sum": total_demand, "mean": avg_daily}}

    dow_pattern = df.groupby("day_of_week")["demand"].mean().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    ).fillna(0).to_dict()

    yearly = df.groupby("year")["demand"].sum().to_dict()

    recent = df.sort_values("__date__").tail(90)
    recent_list = recent[["__date__", "demand"]].copy()
    recent_list["date"] = recent_list["__date__"].astype(str)
    recent_list = recent_list.drop(columns=["__date__"])
    recent_list = recent_list.to_dict(orient="records")

    return {
        "kpis": {
            "total_demand": total_demand,
            "avg_daily_demand": avg_daily,
            "peak_demand": float(peak_day["demand"]),
            "peak_date": str(peak_day["__date__"].date()),
            "data_points": len(df),
            "products": len(by_product),
            "date_range_days": (df["__date__"].max() - df["__date__"].min()).days,
            "has_date_column": has_date_column,
        },
        "monthly_trend": monthly_list,
        "by_product": by_product,
        "day_of_week_pattern": dow_pattern,
        "yearly_comparison": yearly,
        "recent_trend": recent_list,
        "promotions_effect": df.groupby("promotion")["demand"].mean().to_dict() if "promotion" in df.columns else {},
        "data_quality": quality,
    }

@app.get("/api/analytics/seasonality/{dataset_id}", tags=["Analytics"])
async def get_seasonality(
    dataset_id: int,
    product: Optional[str] = None,
    current_user: User = Depends(get_current_user),
    db=Depends(get_db)
):
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    raw_df = pd.read_csv(dataset.filepath)
    df, has_date_column = _build_analysis_frame(raw_df)
    demand_col = _resolve_column(df, ["demand", "sales", "target", "y", "quantity", "qty"])
    if demand_col and demand_col != "demand":
        df = df.rename(columns={demand_col: "demand"})
    elif not demand_col:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            df["demand"] = pd.to_numeric(df[numeric_cols[0]], errors="coerce").fillna(0)
        else:
            df["demand"] = 0.0
    df["demand"] = pd.to_numeric(df["demand"], errors="coerce").fillna(0)

    if product and "product_category" in df.columns:
        df = df[df["product_category"] == product]

    df = df.sort_values("__date__").set_index("__date__")
    daily = df["demand"].resample("D").mean().ffill()

    try:
        from statsmodels.tsa.seasonal import seasonal_decompose
        decomp = seasonal_decompose(daily, model="additive", period=7, extrapolate_trend="freq")
        return {
            "dates": daily.index.astype(str).tolist(),
            "observed": daily.tolist(),
            "trend": decomp.trend.fillna(0).tolist(),
            "seasonal": decomp.seasonal.fillna(0).tolist(),
            "residual": decomp.resid.fillna(0).tolist(),
            "has_date_column": has_date_column,
        }
    except Exception as e:
        return {"dates": daily.index.astype(str).tolist(), "observed": daily.tolist(),
                "has_date_column": has_date_column, "error": str(e)}

@app.get("/api/health", tags=["System"])
async def health_check():
    return {
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat(),
        "models_available": len(os.listdir(MODELS_DIR)),
        "active_jobs": len(active_jobs),
    }

@app.get("/api/system/stats", tags=["System"])
async def system_stats(current_user: User = Depends(require_admin), db=Depends(get_db)):
    return {
        "total_users": db.query(User).count(),
        "total_datasets": db.query(Dataset).count(),
        "total_jobs": db.query(TrainingJob).count(),
        "completed_jobs": db.query(TrainingJob).filter(TrainingJob.status == ModelStatus.COMPLETED).count(),
        "active_jobs": sum(1 for j in active_jobs.values() if j["status"] in ["pending", "training"]),
    }

if os.path.exists("../frontend"):
    app.mount("/", StaticFiles(directory="../frontend", html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("ENV", "development") == "development",
        workers=int(os.getenv("WORKERS", "1")),
        log_level="info"
    )

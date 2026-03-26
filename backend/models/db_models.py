"""
Database Models — SQLAlchemy ORM
==================================
WHY: Structured data storage enables audit trails, analytics, and multi-user support.
HOW: ORM maps Python classes to PostgreSQL tables. Fallback to SQLite for dev.
REAL-WORLD: Every SaaS product stores operational data in relational databases.
"""

from datetime import datetime
from typing import Optional
import json
import os

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Text,
    Boolean, DateTime, ForeignKey, JSON, Enum as SAEnum
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
import enum

# Database URL — use PostgreSQL in prod, SQLite for local dev
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./demand_forecast.db"  # SQLite default for dev
)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ─── Enums ───────────────────────────────────────────────────────────────────

class UserRole(str, enum.Enum):
    ADMIN = "admin"
    BUSINESS = "business"
    VIEWER = "viewer"


class ModelStatus(str, enum.Enum):
    PENDING = "pending"
    TRAINING = "training"
    COMPLETED = "completed"
    FAILED = "failed"


# ─── User Model ───────────────────────────────────────────────────────────────

class User(Base):
    """
    User accounts with role-based access control.
    REAL-WORLD: Multi-tenant SaaS — each company has their own data namespace.
    """
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    username = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(200))
    role = Column(SAEnum(UserRole), default=UserRole.BUSINESS)
    is_active = Column(Boolean, default=True)
    company = Column(String(200))
    created_at = Column(DateTime, default=datetime.utcnow)
    last_login = Column(DateTime)

    # Relationships
    datasets = relationship("Dataset", back_populates="owner")
    training_jobs = relationship("TrainingJob", back_populates="user")

    def __repr__(self):
        return f"<User {self.email} [{self.role}]>"


# ─── Dataset Model ────────────────────────────────────────────────────────────

class Dataset(Base):
    """
    Uploaded CSV datasets with metadata.
    WHY: Track data lineage — know which data produced which model.
    """
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    filename = Column(String(500), nullable=False)
    filepath = Column(String(1000))
    file_size_bytes = Column(Integer)
    row_count = Column(Integer)
    column_count = Column(Integer)
    columns_json = Column(Text)      # JSON list of column names
    date_range_start = Column(String(50))
    date_range_end = Column(String(50))
    products_json = Column(Text)     # JSON list of product categories
    description = Column(Text)
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    owner_id = Column(Integer, ForeignKey("users.id"))

    # Relationships
    owner = relationship("User", back_populates="datasets")
    training_jobs = relationship("TrainingJob", back_populates="dataset")

    @property
    def columns(self):
        return json.loads(self.columns_json) if self.columns_json else []

    @property
    def products(self):
        return json.loads(self.products_json) if self.products_json else []


# ─── Training Job Model ────────────────────────────────────────────────────────

class TrainingJob(Base):
    """
    Tracks each ML model training run with full audit trail.
    WHY: Production ML needs reproducibility — what model, what data, what result.
    REAL-WORLD: MLflow, Weights & Biases provide similar experiment tracking.
    """
    __tablename__ = "training_jobs"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(String(100), unique=True, index=True)  # UUID
    product = Column(String(200), nullable=False)
    status = Column(SAEnum(ModelStatus), default=ModelStatus.PENDING)
    model_path = Column(String(500))

    # Metrics for each model
    arima_rmse = Column(Float)
    arima_mae = Column(Float)
    arima_mape = Column(Float)
    arima_r2 = Column(Float)

    sarima_rmse = Column(Float)
    sarima_mae = Column(Float)
    sarima_mape = Column(Float)
    sarima_r2 = Column(Float)

    prophet_rmse = Column(Float)
    prophet_mae = Column(Float)
    prophet_mape = Column(Float)
    prophet_r2 = Column(Float)

    lstm_rmse = Column(Float)
    lstm_mae = Column(Float)
    lstm_mape = Column(Float)
    lstm_r2 = Column(Float)

    best_model = Column(String(50))
    best_rmse = Column(Float)
    best_mape = Column(Float)

    training_time_seconds = Column(Float)
    train_samples = Column(Integer)
    test_samples = Column(Integer)
    error_message = Column(Text)

    started_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime)

    dataset_id = Column(Integer, ForeignKey("datasets.id"))
    user_id = Column(Integer, ForeignKey("users.id"))

    # Relationships
    dataset = relationship("Dataset", back_populates="training_jobs")
    user = relationship("User", back_populates="training_jobs")
    forecasts = relationship("ForecastResult", back_populates="job")


# ─── Forecast Result Model ────────────────────────────────────────────────────

class ForecastResult(Base):
    """
    Stores generated forecasts for historical comparison and serving.
    WHY: Pre-computed forecasts enable instant API response without recomputing.
    """
    __tablename__ = "forecast_results"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(String(100), index=True)
    product = Column(String(200))
    model_name = Column(String(50))
    forecast_horizon = Column(Integer)  # days
    dates_json = Column(Text)           # JSON list of date strings
    predictions_json = Column(Text)     # JSON list of predicted values
    lower_bound_json = Column(Text)
    upper_bound_json = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)

    training_job_id = Column(Integer, ForeignKey("training_jobs.id"))
    job = relationship("TrainingJob", back_populates="forecasts")

    @property
    def dates(self):
        return json.loads(self.dates_json) if self.dates_json else []

    @property
    def predictions(self):
        return json.loads(self.predictions_json) if self.predictions_json else []


# ─── Activity Log ─────────────────────────────────────────────────────────────

class ActivityLog(Base):
    """
    User activity audit log.
    WHY: Compliance, security, and debugging require knowing who did what when.
    """
    __tablename__ = "activity_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    action = Column(String(100))     # "upload_dataset", "train_model", "get_forecast"
    resource = Column(String(200))   # What resource was affected
    details = Column(Text)           # JSON with extra context
    ip_address = Column(String(45))
    timestamp = Column(DateTime, default=datetime.utcnow)


# ─── DB Initialization ────────────────────────────────────────────────────────

def init_db():
    """Create all tables and seed default admin user."""
    Base.metadata.create_all(bind=engine)

    db = SessionLocal()
    try:
        # Create default admin if not exists
        existing = db.query(User).filter(User.email == "admin@forecastai.com").first()
        if not existing:
            from utils.helpers import hash_password
            admin = User(
                email="admin@forecastai.com",
                username="admin",
                hashed_password=hash_password("Admin@123!"),
                full_name="System Administrator",
                role=UserRole.ADMIN,
                company="ForecastAI"
            )
            db.add(admin)
            db.commit()
            print("✅ Default admin created: admin@forecastai.com / Admin@123!")
    except Exception as e:
        print(f"⚠️  DB seed skipped: {e}")
    finally:
        db.close()


def get_db():
    """Dependency injection for FastAPI routes."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

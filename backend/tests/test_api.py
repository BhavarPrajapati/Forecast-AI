"""
tests/test_api.py
=================
Unit tests for ForecastAI backend.
Covers auth endpoints, dataset endpoints,
model training trigger, and forecast endpoint.

Run with:
    pytest backend/tests/ -v
"""

import pytest
import json
import os
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Use SQLite in-memory for tests
os.environ.setdefault("DATABASE_URL", "sqlite:///./test.db")
os.environ.setdefault("SECRET_KEY", "test-secret-key-for-pytest")
os.environ.setdefault("JWT_SECRET_KEY", "test-jwt-key-for-pytest")
os.environ.setdefault("APP_ENV", "testing")

from fastapi.testclient import TestClient
from backend.app import app
from backend.models.db_models import init_db, get_db

# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture(scope="session", autouse=True)
def setup_database():
    """Initialize test database before all tests."""
    init_db()
    yield
    # Cleanup test DB
    if Path("test.db").exists():
        Path("test.db").unlink()


@pytest.fixture(scope="module")
def client():
    """Create a test client for the FastAPI app."""
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def auth_headers(client):
    """Get JWT token for test user (auto-registers if needed)."""
    # Try registering
    reg_resp = client.post("/api/auth/register", json={
        "email": "pytest@forecastai.com",
        "password": "Test@1234!",
        "full_name": "Pytest User",
        "company": "Test Corp",
    })

    if reg_resp.status_code == 200:
        token = reg_resp.json()["access_token"]
    else:
        # Already registered — log in
        login_resp = client.post("/api/auth/login", json={
            "email": "pytest@forecastai.com",
            "password": "Test@1234!",
        })
        assert login_resp.status_code == 200, f"Login failed: {login_resp.text}"
        token = login_resp.json()["access_token"]

    return {"Authorization": f"Bearer {token}"}


# ─────────────────────────────────────────────
# Health Check
# ─────────────────────────────────────────────

class TestHealth:
    def test_health_returns_200(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200

    def test_health_payload(self, client):
        data = client.get("/api/health").json()
        assert data["status"] == "healthy"
        assert "version" in data


# ─────────────────────────────────────────────
# Authentication
# ─────────────────────────────────────────────

class TestAuth:
    def test_register_success(self, client):
        resp = client.post("/api/auth/register", json={
            "email": "newuser@test.com",
            "password": "Secure@123!",
            "full_name": "New User",
            "company": "Acme",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "access_token" in data
        assert data["user"]["email"] == "newuser@test.com"

    def test_register_duplicate_email(self, client):
        # Register once
        client.post("/api/auth/register", json={
            "email": "dup@test.com", "password": "Pwd@1234!", "full_name": "Dup"
        })
        # Register again with same email
        resp = client.post("/api/auth/register", json={
            "email": "dup@test.com", "password": "Pwd@1234!", "full_name": "Dup2"
        })
        assert resp.status_code == 400

    def test_login_success(self, client, auth_headers):
        resp = client.post("/api/auth/login", json={
            "email": "pytest@forecastai.com",
            "password": "Test@1234!",
        })
        assert resp.status_code == 200
        assert "access_token" in resp.json()

    def test_login_wrong_password(self, client):
        resp = client.post("/api/auth/login", json={
            "email": "pytest@forecastai.com",
            "password": "WrongPassword!",
        })
        assert resp.status_code == 401

    def test_me_endpoint(self, client, auth_headers):
        resp = client.get("/api/auth/me", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["email"] == "pytest@forecastai.com"

    def test_me_without_token(self, client):
        resp = client.get("/api/auth/me")
        assert resp.status_code == 401


# ─────────────────────────────────────────────
# Datasets
# ─────────────────────────────────────────────

class TestDatasets:
    def test_list_datasets_empty(self, client, auth_headers):
        resp = client.get("/api/datasets", headers=auth_headers)
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_load_sample_dataset(self, client, auth_headers):
        resp = client.get("/api/datasets/sample", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "dataset_id" in data
        assert data["rows"] > 0

    def test_dataset_preview(self, client, auth_headers):
        # Load sample first
        sample = client.get("/api/datasets/sample", headers=auth_headers).json()
        did = sample["dataset_id"]

        resp = client.get(f"/api/datasets/{did}/preview", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "rows" in data
        assert len(data["rows"]) > 0

    def test_upload_csv(self, client, auth_headers):
        """Upload a minimal valid CSV."""
        csv_content = b"date,product_id,demand\n2024-01-01,Electronics,100\n2024-01-02,Electronics,110\n"
        resp = client.post(
            "/api/datasets/upload",
            headers=auth_headers,
            files={"file": ("test.csv", csv_content, "text/csv")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "dataset_id" in data

    def test_upload_invalid_format(self, client, auth_headers):
        """Non-CSV file should be rejected."""
        resp = client.post(
            "/api/datasets/upload",
            headers=auth_headers,
            files={"file": ("test.txt", b"not a csv", "text/plain")},
        )
        assert resp.status_code == 400


# ─────────────────────────────────────────────
# Model Training
# ─────────────────────────────────────────────

class TestTraining:
    @pytest.fixture(autouse=True)
    def load_sample(self, client, auth_headers):
        """Ensure a dataset exists before training tests."""
        resp = client.get("/api/datasets/sample", headers=auth_headers)
        self.dataset_id = resp.json()["dataset_id"]

    def test_trigger_training(self, client, auth_headers):
        resp = client.post("/api/models/train", headers=auth_headers, json={
            "dataset_id": self.dataset_id,
            "product": "all",
            "forecast_horizon": 7,
            "models": ["ARIMA"],        # fast — only ARIMA for test speed
            "test_split": 0.2,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "job_id" in data
        self.__class__.job_id = data["job_id"]

    def test_job_status(self, client, auth_headers):
        if not hasattr(self.__class__, 'job_id'):
            pytest.skip("No job ID available")
        resp = client.get(f"/api/models/status/{self.__class__.job_id}", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data
        assert data["status"] in ("pending", "training", "completed", "failed")

    def test_list_jobs(self, client, auth_headers):
        resp = client.get("/api/models/jobs", headers=auth_headers)
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)


# ─────────────────────────────────────────────
# Analytics
# ─────────────────────────────────────────────

class TestAnalytics:
    def test_dashboard(self, client, auth_headers):
        resp = client.get("/api/analytics/dashboard", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "kpis" in data
        assert "trend_data" in data

    def test_seasonality(self, client, auth_headers):
        # Load a sample dataset first
        sample = client.get("/api/datasets/sample", headers=auth_headers).json()
        did = sample["dataset_id"]
        resp = client.get(f"/api/analytics/seasonality/{did}", headers=auth_headers)
        assert resp.status_code == 200

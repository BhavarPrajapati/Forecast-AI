"""
Utility Helpers
================
WHY: Shared utility functions prevent code duplication across routes.
HOW: Pure functions for auth, validation, formatting.
"""

import hashlib
import hmac
import os
import re
import uuid
import json
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

# JWT Secret — load from env in production
SECRET_KEY = os.getenv("SECRET_KEY", "your-super-secret-key-change-in-production-min-32-chars")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))  # 24h


# ─── Password Hashing ────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    """
    Hash password using SHA-256 + salt.
    WHY: Never store plain text passwords.
    PRODUCTION: Use bcrypt or argon2 for better security.
    """
    salt = os.getenv("PASSWORD_SALT", "forecastai_salt_2024")
    return hashlib.sha256(f"{password}{salt}".encode()).hexdigest()


def verify_password(plain: str, hashed: str) -> bool:
    """Constant-time comparison to prevent timing attacks."""
    return hmac.compare_digest(hash_password(plain), hashed)


# ─── JWT Tokens ──────────────────────────────────────────────────────────────

def create_access_token(data: Dict[str, Any], expires_delta: Optional[timedelta] = None) -> str:
    """
    Create JWT token for authenticated API access.
    WHY: Stateless auth — server doesn't need to store sessions.
    HOW: Payload + expiry encoded with HMAC-SHA256 signature.
    """
    try:
        import jwt
        to_encode = data.copy()
        expire = datetime.utcnow() + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
        to_encode.update({"exp": expire, "iat": datetime.utcnow()})
        return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    except ImportError:
        # Fallback: simple token (NOT production-safe)
        import base64
        payload = json.dumps({**data, "exp": (datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)).isoformat()})
        return base64.urlsafe_b64encode(payload.encode()).decode()


def decode_token(token: str) -> Optional[Dict]:
    """Decode and validate JWT token."""
    try:
        import jwt
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except Exception as e:
        logger.warning(f"Token decode failed: {e}")
        return None


# ─── Validation ──────────────────────────────────────────────────────────────

def validate_email(email: str) -> bool:
    """Basic email format validation."""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))


def validate_password_strength(password: str) -> tuple[bool, str]:
    """
    Enforce password policy.
    WHY: Weak passwords are the #1 cause of account breaches.
    """
    if len(password) < 8:
        return False, "Password must be at least 8 characters"
    if not re.search(r'[A-Z]', password):
        return False, "Password must contain at least one uppercase letter"
    if not re.search(r'[0-9]', password):
        return False, "Password must contain at least one digit"
    return True, "OK"


def generate_job_id() -> str:
    """Generate unique training job identifier."""
    return f"job_{uuid.uuid4().hex[:12]}_{int(datetime.utcnow().timestamp())}"


# ─── File Validation ─────────────────────────────────────────────────────────

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "50"))


def validate_upload_file(filename: str, file_size: int) -> tuple[bool, str]:
    """Validate uploaded file type and size."""
    ext = os.path.splitext(filename.lower())[1]
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"File type '{ext}' not allowed. Use: {', '.join(ALLOWED_EXTENSIONS)}"
    if file_size > MAX_FILE_SIZE_MB * 1024 * 1024:
        return False, f"File too large. Max: {MAX_FILE_SIZE_MB}MB"
    return True, "OK"


# ─── Data Statistics ─────────────────────────────────────────────────────────

def compute_demand_stats(series, trend_window: int = 30) -> dict:
    """
    Compute comprehensive demand statistics for the analytics dashboard.
    """
    import numpy as np
    import pandas as pd

    arr = np.array(series, dtype=float)
    if len(arr) == 0:
        return {}

    # Trend direction
    if len(arr) >= trend_window * 2:
        recent = arr[-trend_window:].mean()
        older = arr[-trend_window*2:-trend_window].mean()
        change_pct = ((recent - older) / (older + 1e-8)) * 100
        trend = "increasing" if change_pct > 5 else "decreasing" if change_pct < -5 else "stable"
    else:
        change_pct = 0.0
        trend = "stable"

    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "total": float(np.sum(arr)),
        "cv": float(np.std(arr) / (np.mean(arr) + 1e-8)),  # Coefficient of variation
        "trend": trend,
        "change_pct": float(change_pct),
        "count": len(arr),
    }


def format_number(n: float, precision: int = 2) -> str:
    """Format large numbers with K/M suffixes for display."""
    if n >= 1_000_000:
        return f"{n/1_000_000:.{precision}f}M"
    elif n >= 1_000:
        return f"{n/1_000:.{precision}f}K"
    return f"{n:.{precision}f}"


# ─── Logging Setup ────────────────────────────────────────────────────────────

def setup_logging(log_dir: str = "logs", level: str = "INFO"):
    """Configure structured logging for production."""
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(log_dir, f"app_{datetime.now().strftime('%Y%m%d')}.log")),
        ]
    )
    return logging.getLogger(__name__)

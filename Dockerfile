# ================================================
# Dockerfile — ForecastAI Backend
# Multi-stage build for lean production image
# ================================================

# ---- Stage 1: Builder ----
# Heavy dependencies (prophet, tensorflow) compiled here
FROM python:3.11-slim AS builder

WORKDIR /build

# System build deps for numpy, scipy, prophet
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc g++ libgomp1 libffi-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY backend/requirements.txt .
RUN pip install --upgrade pip \
    && pip install --prefix=/install --no-cache-dir -r requirements.txt


# ---- Stage 2: Runtime ----
FROM python:3.11-slim AS runtime

LABEL maintainer="ForecastAI Team"
LABEL description="AI Demand Forecasting & Business Analytics Platform"
LABEL version="1.0.0"

WORKDIR /app

# Runtime-only system libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder stage
COPY --from=builder /install /usr/local

# Create non-root user for security
RUN groupadd -r forecastai && useradd -r -g forecastai -d /app -s /sbin/nologin forecastai

# Copy application code
COPY backend/ ./backend/
COPY data/ ./data/

# Create runtime directories with correct ownership
RUN mkdir -p saved_models uploads logs \
    && chown -R forecastai:forecastai /app

# Switch to non-root user
USER forecastai

# Expose API port
EXPOSE 8000

# Health check — hits /api/health every 30s
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# Environment defaults (overridden by docker-compose / k8s)
ENV APP_ENV=production \
    APP_PORT=8000 \
    LOG_LEVEL=INFO \
    MODELS_DIR=/app/saved_models \
    UPLOAD_DIR=/app/uploads

# Start FastAPI with Uvicorn
# Use gunicorn + uvicorn workers in production for multi-core utilisation
CMD ["python", "-m", "uvicorn", "backend.app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--log-level", "info", \
     "--access-log"]

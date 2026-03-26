"""
Forecasting Service - Core ML/DL Engine
========================================
WHY: One interface to train, compare, and predict with 4 different models.
HOW: Each model wrapped in a class with unified .fit() / .predict() interface.
REAL-WORLD: Inspired by Amazon Forecast, Google Cloud AI, and Azure AutoML.

Models:
  1. ARIMA    - Classic statistical model, great for stationary series
  2. SARIMA   - ARIMA + seasonal component, better for recurring patterns
  3. Prophet  - Facebook's model, handles holidays + changepoints automatically
  4. LSTM     - Deep learning, captures complex non-linear patterns
"""

import numpy as np
import pandas as pd
import warnings
import os
import pickle
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ─── Evaluation Metrics ──────────────────────────────────────────────────────

def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root Mean Square Error — penalizes large errors heavily."""
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))

def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Error — average magnitude of errors."""
    return float(np.mean(np.abs(actual - predicted)))

def mse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Squared Error."""
    return float(np.mean((actual - predicted) ** 2))

def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Percentage Error — scale-independent, intuitive for business."""
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)

def r2_score_custom(actual: np.ndarray, predicted: np.ndarray) -> float:
    """R² score — proportion of variance explained by the model."""
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-8))

def evaluate_all(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    """Compute all metrics in one call."""
    mape_val = mape(actual, predicted)
    return {
        "mse": mse(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mae": mae(actual, predicted),
        "mape": mape_val,
        "accuracy": float(max(0.0, 100.0 - mape_val)),
        "r2": r2_score_custom(actual, predicted),
    }


# ─── ARIMA Model ─────────────────────────────────────────────────────────────

class ARIMAForecaster:
    """
    ARIMA(p,d,q) — AutoRegressive Integrated Moving Average.
    WHY: Best for stationary time series with no seasonal component.
    HOW: p=AR lags, d=differencing for stationarity, q=MA smoothing.
    REAL-WORLD: Central banks use ARIMA for economic indicator forecasting.
    """

    def __init__(self, order: Tuple = (5, 1, 2)):
        self.order = order
        self.model = None
        self.model_fit = None
        self.name = "ARIMA"

    def fit(self, series: np.ndarray, auto_tune: bool = True) -> "ARIMAForecaster":
        try:
            from statsmodels.tsa.arima.model import ARIMA

            if auto_tune:
                # Grid search for best (p, d, q) — simplified AIC selection
                best_aic = np.inf
                best_order = self.order
                for p in range(0, 4):
                    for d in range(0, 2):
                        for q in range(0, 3):
                            try:
                                m = ARIMA(series, order=(p, d, q))
                                result = m.fit()
                                if result.aic < best_aic:
                                    best_aic = result.aic
                                    best_order = (p, d, q)
                            except Exception:
                                continue
                self.order = best_order
                logger.info(f"ARIMA auto-tuned order: {best_order} (AIC={best_aic:.2f})")

            model = ARIMA(series, order=self.order)
            self.model_fit = model.fit()
            self.fitted_values = self.model_fit.fittedvalues
            logger.info(f"ARIMA fitted. AIC={self.model_fit.aic:.2f}")
        except ImportError:
            logger.warning("statsmodels not available. Using naive forecast.")
            self.model_fit = None
            self.fitted_values = series
        return self

    def predict(self, steps: int) -> np.ndarray:
        if self.model_fit is None:
            return np.array([self.fitted_values[-1]] * steps)
        forecast = self.model_fit.forecast(steps=steps)
        return np.array(forecast)

    def predict_in_sample(self, n: int) -> np.ndarray:
        """Predict last n points in-sample for evaluation."""
        if self.model_fit is None:
            return self.fitted_values[-n:]
        return np.array(self.model_fit.predict(start=len(self.fitted_values) - n,
                                               end=len(self.fitted_values) - 1))


# ─── SARIMA Model ────────────────────────────────────────────────────────────

class SARIMAForecaster:
    """
    SARIMA(p,d,q)(P,D,Q,s) — Seasonal ARIMA.
    WHY: ARIMA can't capture seasonal patterns. SARIMA adds seasonal AR+MA.
    HOW: Extra (P,D,Q,s) terms model the seasonal component.
    REAL-WORLD: Retail chains use SARIMA for weekly/monthly sales patterns.
    s=7 for weekly, s=12 for monthly, s=365 for yearly seasonality.
    """

    def __init__(self, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7)):
        self.order = order
        self.seasonal_order = seasonal_order
        self.model_fit = None
        self.name = "SARIMA"

    def fit(self, series: np.ndarray) -> "SARIMAForecaster":
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            model = SARIMAX(
                series,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            self.model_fit = model.fit(disp=False)
            self.n_train = len(series)
            logger.info(f"SARIMA fitted. AIC={self.model_fit.aic:.2f}")
        except Exception as e:
            logger.error(f"SARIMA fit error: {e}")
            self.model_fit = None
            self.n_train = len(series)
            self.last_value = series[-1] if len(series) > 0 else 0
        return self

    def predict(self, steps: int) -> np.ndarray:
        if self.model_fit is None:
            return np.array([self.last_value] * steps)
        forecast = self.model_fit.forecast(steps=steps)
        return np.maximum(0, np.array(forecast))

    def predict_in_sample(self, n: int) -> np.ndarray:
        if self.model_fit is None:
            return np.array([self.last_value] * n)
        pred = self.model_fit.predict(start=self.n_train - n, end=self.n_train - 1)
        return np.maximum(0, np.array(pred))


# ─── Prophet Model ───────────────────────────────────────────────────────────

class ProphetForecaster:
    """
    Facebook Prophet.
    WHY: Handles holidays, missing data, changepoints automatically.
         Works well even for non-experts (business-friendly).
    HOW: Additive model: y(t) = trend + seasonality + holidays + noise.
    REAL-WORLD: Used at Facebook/Meta for all internal business metric forecasting.
    """

    def __init__(self, country_holidays: str = "IN"):
        self.country_holidays = country_holidays
        self.model = None
        self.name = "Prophet"

    def fit(self, df: pd.DataFrame, date_col: str = "date",
            target_col: str = "demand") -> "ProphetForecaster":
        try:
            from prophet import Prophet
            prophet_df = df[[date_col, target_col]].rename(
                columns={date_col: "ds", target_col: "y"}
            )
            self.model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False,
                changepoint_prior_scale=0.1,  # Flexibility of trend changes
                seasonality_prior_scale=10,    # Flexibility of seasonality
                interval_width=0.95,           # 95% prediction interval
            )
            if self.country_holidays:
                self.model.add_country_holidays(country_name=self.country_holidays)
            self.model.fit(prophet_df)
            self.train_end = prophet_df["ds"].max()
            logger.info("Prophet model fitted successfully")
        except ImportError:
            logger.warning("Prophet not installed. Skipping.")
            self.model = None
        return self

    def predict(self, steps: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (forecast, lower_bound, upper_bound)."""
        if self.model is None:
            return np.zeros(steps), np.zeros(steps), np.zeros(steps)
        future = self.model.make_future_dataframe(periods=steps, include_history=False)
        forecast = self.model.predict(future)
        return (
            np.maximum(0, forecast["yhat"].values),
            np.maximum(0, forecast["yhat_lower"].values),
            np.maximum(0, forecast["yhat_upper"].values),
        )

    def predict_in_sample(self, df: pd.DataFrame, date_col: str = "date") -> np.ndarray:
        if self.model is None:
            return np.zeros(len(df))
        future = df[[date_col]].rename(columns={date_col: "ds"})
        forecast = self.model.predict(future)
        return np.maximum(0, forecast["yhat"].values)

    def get_components(self, steps: int = 30) -> pd.DataFrame:
        """Get trend + seasonality decomposition for visualization."""
        if self.model is None:
            return pd.DataFrame()
        future = self.model.make_future_dataframe(periods=steps, include_history=True)
        return self.model.predict(future)[["ds", "trend", "weekly", "yearly", "yhat"]]


# ─── LSTM Model ──────────────────────────────────────────────────────────────

class LSTMForecaster:
    """
    Long Short-Term Memory Neural Network.
    WHY: LSTM retains long-term memory patterns (learned over hundreds of time steps).
         Captures complex non-linear relationships that statistical models miss.
    HOW: LSTM cells have gates (forget/input/output) that learn what to remember.
    REAL-WORLD: Google uses LSTM for YouTube views forecasting; Uber for ride demand.
    Architecture: Input(lookback,1) → LSTM(128) → Dropout → LSTM(64) → Dense(1)
    """

    def __init__(self, lookback: int = 30, epochs: int = 50, batch_size: int = 32):
        self.lookback = lookback
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.history = None
        self.scaler = None
        self.name = "LSTM"

    def _build_model(self, input_shape: Tuple) -> Any:
        """Build bidirectional LSTM architecture."""
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import (LSTM, Dense, Dropout,
                                                  BatchNormalization, Bidirectional)
            from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
            from tensorflow.keras.optimizers import Adam

            model = Sequential([
                # Bidirectional LSTM: reads sequence forward AND backward
                Bidirectional(LSTM(128, return_sequences=True, input_shape=input_shape)),
                Dropout(0.2),             # Prevents overfitting
                BatchNormalization(),     # Stabilizes training

                LSTM(64, return_sequences=True),
                Dropout(0.2),

                LSTM(32, return_sequences=False),
                Dropout(0.1),

                Dense(16, activation="relu"),
                Dense(1, activation="linear"),  # Linear output for regression
            ])
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss="huber",        # Robust to outliers vs MSE
                metrics=["mae"]
            )
            logger.info(f"LSTM built: {model.count_params():,} parameters")
            return model
        except ImportError:
            logger.error("TensorFlow not installed.")
            return None

    def fit(self, series: np.ndarray) -> "LSTMForecaster":
        """
        Train LSTM on scaled univariate time series.
        WHY: Scale to [0,1] — neural networks train better on normalized data.
        """
        try:
            from sklearn.preprocessing import MinMaxScaler

            # Scale data
            self.scaler = MinMaxScaler(feature_range=(0, 1))
            scaled = self.scaler.fit_transform(series.reshape(-1, 1)).ravel()

            # Create sequences
            X, y = [], []
            for i in range(self.lookback, len(scaled)):
                X.append(scaled[i - self.lookback:i])
                y.append(scaled[i])
            X, y = np.array(X), np.array(y)
            X = X.reshape(X.shape[0], X.shape[1], 1)

            self.model = self._build_model((self.lookback, 1))
            if self.model is None:
                return self

            # Callbacks for smart training
            callbacks = [
                __import__("tensorflow").keras.callbacks.EarlyStopping(
                    patience=10, restore_best_weights=True, monitor="val_loss"
                ),
                __import__("tensorflow").keras.callbacks.ReduceLROnPlateau(
                    factor=0.5, patience=5, min_lr=1e-6
                )
            ]

            self.history = self.model.fit(
                X, y,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=0.1,
                callbacks=callbacks,
                verbose=0
            )
            self.last_sequence = scaled[-self.lookback:]
            logger.info(f"LSTM trained. Final val_loss: {min(self.history.history['val_loss']):.6f}")
        except Exception as e:
            logger.error(f"LSTM training error: {e}")
            self.model = None
        return self

    def predict(self, steps: int) -> np.ndarray:
        """Autoregressive prediction: each prediction feeds into the next."""
        if self.model is None or self.scaler is None:
            return np.zeros(steps)

        sequence = self.last_sequence.copy().tolist()
        predictions = []

        for _ in range(steps):
            x = np.array(sequence[-self.lookback:]).reshape(1, self.lookback, 1)
            pred_scaled = self.model.predict(x, verbose=0)[0][0]
            predictions.append(pred_scaled)
            sequence.append(pred_scaled)

        # Inverse scale
        preds = np.array(predictions).reshape(-1, 1)
        return np.maximum(0, self.scaler.inverse_transform(preds).ravel())

    def predict_in_sample(self, series: np.ndarray, n: int) -> np.ndarray:
        """Evaluate LSTM on held-out test data."""
        if self.model is None or self.scaler is None:
            return np.zeros(n)

        scaled = self.scaler.transform(series.reshape(-1, 1)).ravel()
        start = max(0, len(scaled) - n - self.lookback)
        predictions = []

        for i in range(self.lookback, len(scaled) - start):
            x = scaled[start + i - self.lookback:start + i].reshape(1, self.lookback, 1)
            pred = self.model.predict(x, verbose=0)[0][0]
            predictions.append(pred)

        preds = np.array(predictions[-n:]).reshape(-1, 1)
        return np.maximum(0, self.scaler.inverse_transform(preds).ravel())

    def get_training_history(self) -> Dict:
        """Return training loss curves for visualization."""
        if self.history is None:
            return {}
        return {
            "train_loss": self.history.history.get("loss", []),
            "val_loss": self.history.history.get("val_loss", []),
            "train_mae": self.history.history.get("mae", []),
            "val_mae": self.history.history.get("val_mae", []),
        }


class NaiveForecaster:
    """Fallback forecaster that repeats recent mean."""

    def __init__(self):
        self.name = "NAIVE"
        self.level = 0.0

    def fit(self, series: np.ndarray) -> "NaiveForecaster":
        if len(series) == 0:
            self.level = 0.0
        else:
            self.level = float(np.mean(series[-min(7, len(series)):]))
        return self

    def predict(self, steps: int) -> np.ndarray:
        return np.array([self.level] * steps)

    def predict_in_sample(self, n: int) -> np.ndarray:
        return np.array([self.level] * n)


class _LagModelBase:
    """Shared lag-based forecasting utilities."""

    def __init__(self, lags: int = 7):
        self.lags = lags
        self.train_series = None

    def _to_supervised(self, series: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(self.lags, len(series)):
            X.append(series[i - self.lags:i])
            y.append(series[i])
        return np.array(X), np.array(y)

    def _recursive_predict(self, steps: int, seed_window: Optional[np.ndarray] = None) -> np.ndarray:
        raise NotImplementedError


class LinearRegressionForecaster(_LagModelBase):
    def __init__(self, lags: int = 7):
        super().__init__(lags=lags)
        self.name = "LINEAR_REGRESSION"
        self.model = LinearRegression()

    def fit(self, series: np.ndarray) -> "LinearRegressionForecaster":
        self.train_series = np.array(series, dtype=float)
        X, y = self._to_supervised(self.train_series)
        if len(X) == 0:
            self.fallback = NaiveForecaster().fit(self.train_series)
            return self
        self.model.fit(X, y)
        self.fallback = None
        return self

    def _recursive_predict(self, steps: int, seed_window: Optional[np.ndarray] = None) -> np.ndarray:
        if getattr(self, "fallback", None) is not None:
            return self.fallback.predict(steps)
        window = np.array(seed_window if seed_window is not None else self.train_series[-self.lags:], dtype=float)
        preds = []
        for _ in range(steps):
            p = float(self.model.predict(window.reshape(1, -1))[0])
            preds.append(max(0.0, p))
            window = np.append(window[1:], p)
        return np.array(preds)

    def predict(self, steps: int) -> np.ndarray:
        return self._recursive_predict(steps)

    def predict_in_sample(self, n: int) -> np.ndarray:
        return self._recursive_predict(n)


class RandomForestForecaster(_LagModelBase):
    def __init__(self, lags: int = 14):
        super().__init__(lags=lags)
        self.name = "RANDOM_FOREST"
        self.model = RandomForestRegressor(n_estimators=200, random_state=42)

    def fit(self, series: np.ndarray) -> "RandomForestForecaster":
        self.train_series = np.array(series, dtype=float)
        X, y = self._to_supervised(self.train_series)
        if len(X) == 0:
            self.fallback = NaiveForecaster().fit(self.train_series)
            return self
        self.model.fit(X, y)
        self.fallback = None
        return self

    def _recursive_predict(self, steps: int, seed_window: Optional[np.ndarray] = None) -> np.ndarray:
        if getattr(self, "fallback", None) is not None:
            return self.fallback.predict(steps)
        window = np.array(seed_window if seed_window is not None else self.train_series[-self.lags:], dtype=float)
        preds = []
        for _ in range(steps):
            p = float(self.model.predict(window.reshape(1, -1))[0])
            preds.append(max(0.0, p))
            window = np.append(window[1:], p)
        return np.array(preds)

    def predict(self, steps: int) -> np.ndarray:
        return self._recursive_predict(steps)

    def predict_in_sample(self, n: int) -> np.ndarray:
        return self._recursive_predict(n)


class LogisticRegressionForecaster(_LagModelBase):
    """
    Logistic regression based trend forecaster.
    Predicts up/down probability, then converts direction to demand level.
    """

    def __init__(self, lags: int = 7):
        super().__init__(lags=lags)
        self.name = "LOGISTIC_REGRESSION"
        self.model = LogisticRegression(max_iter=200)
        self.avg_step = 1.0

    def fit(self, series: np.ndarray) -> "LogisticRegressionForecaster":
        self.train_series = np.array(series, dtype=float)
        X, y_raw = self._to_supervised(self.train_series)
        if len(X) == 0:
            self.fallback = NaiveForecaster().fit(self.train_series)
            return self
        prev = np.array([x[-1] for x in X])
        direction = (y_raw >= prev).astype(int)
        if len(np.unique(direction)) < 2:
            self.fallback = NaiveForecaster().fit(self.train_series)
            return self
        self.model.fit(X, direction)
        diffs = np.abs(np.diff(self.train_series))
        self.avg_step = float(np.mean(diffs)) if len(diffs) else 1.0
        self.fallback = None
        return self

    def _recursive_predict(self, steps: int, seed_window: Optional[np.ndarray] = None) -> np.ndarray:
        if getattr(self, "fallback", None) is not None:
            return self.fallback.predict(steps)
        window = np.array(seed_window if seed_window is not None else self.train_series[-self.lags:], dtype=float)
        preds = []
        for _ in range(steps):
            up = int(self.model.predict(window.reshape(1, -1))[0])
            base = float(window[-1])
            nxt = max(0.0, base + self.avg_step if up == 1 else base - self.avg_step)
            preds.append(nxt)
            window = np.append(window[1:], nxt)
        return np.array(preds)

    def predict(self, steps: int) -> np.ndarray:
        return self._recursive_predict(steps)

    def predict_in_sample(self, n: int) -> np.ndarray:
        return self._recursive_predict(n)


# ─── Model Selector (AutoML) ─────────────────────────────────────────────────

class DemandForecastingPipeline:
    """
    Orchestrates all models, compares performance, selects the best.
    WHY: No single model wins on all datasets. Auto-selection maximizes accuracy.
    HOW: Train all → evaluate on held-out test → rank by RMSE → use winner.
    REAL-WORLD: Amazon Forecast, Azure AutoML, H2O.ai work this way.
    """

    def __init__(self, model_dir: str = "saved_models"):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.models: Dict[str, Any] = {}
        self.metrics: Dict[str, Dict] = {}
        self.best_model_name: Optional[str] = None
        self.preprocessor = None
        self.training_metadata: Dict = {}

    def train_all(self, df: pd.DataFrame, product: str,
                  date_col: str = "date", target_col: str = "demand",
                  models: Optional[List[str]] = None) -> Dict:
        """
        Train all 4 models and return comparison metrics.
        REAL-WORLD: Run nightly in batch for all SKUs, update predictions.
        """
        from services.preprocessing import DataPreprocessor

        logger.info(f"Starting training pipeline for product: {product}")
        start_time = datetime.now()

        # Filter product data
        if "product_category" in df.columns and product:
            pdf = df[df["product_category"] == product].copy()
        else:
            pdf = df.copy()

        pdf = pdf.sort_values(date_col).reset_index(drop=True)
        series = pdf[target_col].values.astype(float)
        dates = pd.to_datetime(pdf[date_col])
        if len(series) < 2:
            # Create minimal workable series for extremely tiny datasets.
            pad = series[0] if len(series) else 0.0
            series = np.array([pad, pad], dtype=float)
            pdf = pd.DataFrame({date_col: [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02")], target_col: series})

        # Time-aware split
        split_idx = max(1, int(len(series) * 0.8))
        if split_idx >= len(series):
            split_idx = len(series) - 1
        train_series = series[:split_idx]
        test_series = series[split_idx:]
        train_df = pdf.iloc[:split_idx]
        test_df = pdf.iloc[split_idx:]

        results = {}

        def _canonical(name: str) -> str:
            x = (name or "").strip().upper().replace("-", "_").replace(" ", "_")
            x = x.replace("__", "_")
            aliases = {
                "LINEAR": "LINEAR_REGRESSION",
                "LINEARREGRESSION": "LINEAR_REGRESSION",
                "LOGISTIC": "LOGISTIC_REGRESSION",
                "LOGISTICREGRESSION": "LOGISTIC_REGRESSION",
                "RANDOMFOREST": "RANDOM_FOREST",
                "RANDOMFORESTREGRESSOR": "RANDOM_FOREST",
                "RF": "RANDOM_FOREST",
            }
            return aliases.get(x, x)

        requested = {_canonical(m) for m in (models or ["ARIMA", "SARIMA", "Prophet", "LSTM"])}

        # ── 1. ARIMA ──────────────────────────────────────────────────
        if "ARIMA" in requested:
            logger.info("Training ARIMA...")
            try:
                arima = ARIMAForecaster()
                arima.fit(train_series, auto_tune=False)
                arima_pred = arima.predict_in_sample(len(test_series))
                arima_pred = np.clip(arima_pred, 0, None)
                m = evaluate_all(test_series, arima_pred)
                results["ARIMA"] = {**m, "model": arima, "predictions": arima_pred.tolist()}
                logger.info(f"  ARIMA RMSE={m['rmse']:.2f}, MAPE={m['mape']:.2f}%")
            except Exception as e:
                logger.error(f"  ARIMA failed: {e}")

        # ── 2. SARIMA ──────────────────────────────────────────────────
        if "SARIMA" in requested:
            logger.info("Training SARIMA...")
            try:
                sarima = SARIMAForecaster(order=(1, 1, 1), seasonal_order=(1, 1, 1, 7))
                sarima.fit(train_series)
                sarima_pred = sarima.predict_in_sample(len(test_series))
                sarima_pred = np.clip(sarima_pred, 0, None)
                m = evaluate_all(test_series, sarima_pred)
                results["SARIMA"] = {**m, "model": sarima, "predictions": sarima_pred.tolist()}
                logger.info(f"  SARIMA RMSE={m['rmse']:.2f}, MAPE={m['mape']:.2f}%")
            except Exception as e:
                logger.error(f"  SARIMA failed: {e}")

        # ── 3. Prophet ──────────────────────────────────────────────────
        if "Prophet" in requested:
            logger.info("Training Prophet...")
            try:
                prophet = ProphetForecaster()
                prophet.fit(train_df, date_col=date_col, target_col=target_col)
                prophet_pred = prophet.predict_in_sample(test_df, date_col=date_col)
                prophet_pred = np.clip(prophet_pred, 0, None)
                m = evaluate_all(test_series, prophet_pred)
                results["Prophet"] = {**m, "model": prophet, "predictions": prophet_pred.tolist()}
                logger.info(f"  Prophet RMSE={m['rmse']:.2f}, MAPE={m['mape']:.2f}%")
            except Exception as e:
                logger.error(f"  Prophet failed: {e}")

        # ── 4. LSTM ──────────────────────────────────────────────────
        if "LSTM" in requested:
            logger.info("Training LSTM...")
            try:
                import signal

                def _timeout_handler(signum, frame):
                    raise TimeoutError("LSTM training timed out")

                # Only use signal on Unix
                import platform
                use_timeout = platform.system() != "Windows"
                if use_timeout:
                    signal.signal(signal.SIGALRM, _timeout_handler)
                    signal.alarm(120)  # 2 minute max for LSTM

                lstm = LSTMForecaster(lookback=min(30, len(train_series)//3),
                                      epochs=20, batch_size=32)
                lstm.fit(train_series)
                if use_timeout:
                    signal.alarm(0)  # cancel alarm

                lstm_pred = lstm.predict_in_sample(series, len(test_series))
                lstm_pred = np.clip(lstm_pred, 0, None)
                m = evaluate_all(test_series, lstm_pred)
                results["LSTM"] = {**m, "model": lstm, "predictions": lstm_pred.tolist()}
                logger.info(f"  LSTM RMSE={m['rmse']:.2f}, MAPE={m['mape']:.2f}%")
            except (TimeoutError, Exception) as e:
                logger.warning(f"  LSTM skipped: {e}. Using ARIMA fallback metrics.")
                try:
                    signal.alarm(0)
                except Exception:
                    pass

        if "LINEAR_REGRESSION" in requested:
            logger.info("Training Linear Regression...")
            try:
                lr = LinearRegressionForecaster(lags=7)
                lr.fit(train_series)
                lr_pred = np.clip(lr.predict_in_sample(len(test_series)), 0, None)
                m = evaluate_all(test_series, lr_pred)
                results["LINEAR_REGRESSION"] = {**m, "model": lr, "predictions": lr_pred.tolist()}
                logger.info(f"  Linear Regression RMSE={m['rmse']:.2f}, MAPE={m['mape']:.2f}%")
            except Exception as e:
                logger.error(f"  Linear Regression failed: {e}")

        if "RANDOM_FOREST" in requested:
            logger.info("Training Random Forest...")
            try:
                rf = RandomForestForecaster(lags=14)
                rf.fit(train_series)
                rf_pred = np.clip(rf.predict_in_sample(len(test_series)), 0, None)
                m = evaluate_all(test_series, rf_pred)
                results["RANDOM_FOREST"] = {**m, "model": rf, "predictions": rf_pred.tolist()}
                logger.info(f"  Random Forest RMSE={m['rmse']:.2f}, MAPE={m['mape']:.2f}%")
            except Exception as e:
                logger.error(f"  Random Forest failed: {e}")

        if "LOGISTIC_REGRESSION" in requested:
            logger.info("Training Logistic Regression...")
            try:
                logi = LogisticRegressionForecaster(lags=7)
                logi.fit(train_series)
                logi_pred = np.clip(logi.predict_in_sample(len(test_series)), 0, None)
                m = evaluate_all(test_series, logi_pred)
                results["LOGISTIC_REGRESSION"] = {**m, "model": logi, "predictions": logi_pred.tolist()}
                logger.info(f"  Logistic Regression RMSE={m['rmse']:.2f}, MAPE={m['mape']:.2f}%")
            except Exception as e:
                logger.error(f"  Logistic Regression failed: {e}")

        if not results:
            logger.warning("All requested models failed. Using NAIVE fallback model.")
            naive = NaiveForecaster().fit(train_series)
            naive_pred = naive.predict_in_sample(len(test_series))
            m = evaluate_all(test_series, naive_pred)
            results["NAIVE"] = {**m, "model": naive, "predictions": naive_pred.tolist()}

        # ── Select Best Model (lowest RMSE) ────────────────────────────
        self.best_model_name = min(results, key=lambda k: results[k].get("rmse", np.inf))
        logger.info(f"🏆 Best model: {self.best_model_name}")

        # Store models and metrics
        for name, res in results.items():
            self.models[name] = res.pop("model")
            self.metrics[name] = {k: v for k, v in res.items() if k != "predictions"}

        self.training_metadata = {
            "product": product,
            "train_samples": len(train_series),
            "test_samples": len(test_series),
            "train_end": str(train_df[date_col].iloc[-1]) if len(train_df) else None,
            "test_end": str(test_df[date_col].iloc[-1]) if len(test_df) else None,
            "best_model": self.best_model_name,
            "training_time_seconds": (datetime.now() - start_time).total_seconds(),
            "trained_at": datetime.now().isoformat(),
            "test_actuals": test_series.tolist(),
            "test_dates": test_df[date_col].astype(str).tolist(),
        }

        # Add predictions back for API response
        for name, res in results.items():
            self.training_metadata[f"{name}_predictions"] = res.get("predictions", [])

        for name, res in {**results, **{k: {"predictions": self.training_metadata.get(f"{k}_predictions", [])} for k in self.models}}.items():
            pass  # already stored

        return self.get_comparison_table()

    def forecast(self, product: str, steps: int = 30,
                 model_name: Optional[str] = None) -> Dict:
        """
        Generate future forecast using best (or specified) model.
        Returns predictions with confidence intervals.
        """
        model_name = model_name or self.best_model_name
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Train first.")

        model = self.models[model_name]

        if isinstance(model, ProphetForecaster):
            pred, lower, upper = model.predict(steps)
        elif isinstance(model, (ARIMAForecaster, SARIMAForecaster, NaiveForecaster,
                                LinearRegressionForecaster, RandomForestForecaster,
                                LogisticRegressionForecaster)):
            pred = model.predict(steps)
            # Approximate confidence intervals using ±1.96 * RMSE
            rmse_val = self.metrics.get(model_name, {}).get("rmse", pred.std())
            lower = np.maximum(0, pred - 1.96 * rmse_val)
            upper = pred + 1.96 * rmse_val
        else:  # LSTM
            pred = model.predict(steps)
            rmse_val = self.metrics.get(model_name, {}).get("rmse", pred.std())
            lower = np.maximum(0, pred - 1.96 * rmse_val)
            upper = pred + 1.96 * rmse_val

        # Generate future dates
        last_date = pd.to_datetime(self.training_metadata.get("test_end", datetime.now()))
        future_dates = [
            (last_date + timedelta(days=i + 1)).strftime("%Y-%m-%d")
            for i in range(steps)
        ]

        return {
            "model": model_name,
            "product": product,
            "steps": steps,
            "dates": future_dates,
            "predictions": pred.tolist(),
            "lower_bound": lower.tolist(),
            "upper_bound": upper.tolist(),
            "metrics": self.metrics.get(model_name, {}),
        }

    def get_comparison_table(self) -> List[Dict]:
        """Return sorted model comparison for UI display."""
        def _safe_round(v, n=2):
            try:
                f = float(v)
                if f != f or abs(f) == float('inf'):
                    return 0.0
                return round(f, n)
            except Exception:
                return 0.0

        comparison = []
        for name, m in self.metrics.items():
            comparison.append({
                "model": name,
                "accuracy": _safe_round(m.get("accuracy", 0)),
                "mse":      _safe_round(m.get("mse", 0)),
                "rmse":     _safe_round(m.get("rmse", 0)),
                "mae":      _safe_round(m.get("mae", 0)),
                "mape":     _safe_round(m.get("mape", 0)),
                "r2":       _safe_round(m.get("r2", 0), 4),
                "is_best":  name == self.best_model_name,
            })
        return sorted(comparison, key=lambda x: x["rmse"])

    def save(self, product: str) -> str:
        """Persist pipeline to disk for serving."""
        safe_name = product.replace(" ", "_").lower()
        path = os.path.join(self.model_dir, f"pipeline_{safe_name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Pipeline saved to {path}")
        return path

    @classmethod
    def load(cls, product: str, model_dir: str = "saved_models") -> "DemandForecastingPipeline":
        """Load a previously trained pipeline."""
        safe_name = product.replace(" ", "_").lower()
        path = os.path.join(model_dir, f"pipeline_{safe_name}.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No saved model for product: {product}")
        with open(path, "rb") as f:
            return pickle.load(f)

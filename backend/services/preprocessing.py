"""
Data Preprocessing Service
===========================
WHY: Raw data is messy. ML models need clean, structured, feature-rich data.
HOW: Pipeline of steps: clean → normalize → feature engineer → split.
REAL-WORLD: Amazon, Flipkart run similar pipelines on petabytes of SKU data.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")


class DataPreprocessor:
    """
    Production-grade time series data preprocessor.
    Handles all common real-world data quality issues.
    """

    def __init__(self, target_col: str = "demand", date_col: str = "date"):
        self.target_col = target_col
        self.date_col = date_col
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy="median")
        self.feature_columns = []
        self.is_fitted = False

    def load_and_validate(self, filepath: str) -> pd.DataFrame:
        """
        Load CSV and run validation checks.
        WHY: Bad data causes silent model failures in production.
        """
        df = pd.read_csv(filepath)

        # Validate required columns
        if self.date_col not in df.columns:
            raise ValueError(f"Dataset must contain '{self.date_col}' column")
        if self.target_col not in df.columns:
            raise ValueError(f"Dataset must contain '{self.target_col}' (demand) column")

        # Parse dates robustly
        df[self.date_col] = pd.to_datetime(df[self.date_col], infer_datetime_format=True)
        df = df.sort_values(self.date_col).reset_index(drop=True)

        # Remove duplicates
        initial_len = len(df)
        df = df.drop_duplicates(subset=[self.date_col] if "product_category" not in df.columns
                                else [self.date_col, "product_category"])
        if len(df) < initial_len:
            print(f"⚠️  Removed {initial_len - len(df)} duplicate rows")

        # Remove negative demand (data errors)
        df = df[df[self.target_col] >= 0]

        print(f"✅ Loaded dataset: {len(df):,} rows, {len(df.columns)} columns")
        print(f"   Date range: {df[self.date_col].min()} → {df[self.date_col].max()}")
        return df

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values using time-aware strategies.
        WHY: Missing values break model training.
        HOW: For time series, forward-fill preserves temporal continuity.
        """
        # Forward fill for time series (use last known value)
        df[self.target_col] = df[self.target_col].fillna(method="ffill").fillna(method="bfill")

        # For numeric features, use median imputation
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(df[col].median())

        missing = df.isnull().sum().sum()
        print(f"✅ Missing values handled. Remaining nulls: {missing}")
        return df

    def handle_outliers(self, df: pd.DataFrame, method: str = "iqr") -> pd.DataFrame:
        """
        Detect and cap outliers using IQR method.
        WHY: Extreme outliers distort model weights, especially in neural networks.
        HOW: IQR-based winsorization caps extreme values instead of removing them.
        REAL-WORLD: Flash sales cause spikes — cap rather than remove to keep trend signal.
        """
        Q1 = df[self.target_col].quantile(0.05)
        Q3 = df[self.target_col].quantile(0.95)
        IQR = Q3 - Q1
        lower = Q1 - 3 * IQR
        upper = Q3 + 3 * IQR

        outliers = ((df[self.target_col] < lower) | (df[self.target_col] > upper)).sum()
        df[self.target_col] = df[self.target_col].clip(lower=max(0, lower), upper=upper)

        if outliers > 0:
            print(f"⚠️  Capped {outliers} outliers in demand column (IQR method)")
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create powerful time-based and lag features.
        WHY: Raw date provides no signal. Extracted features encode temporal patterns.
        HOW: Calendar features + lag features + rolling stats.
        REAL-WORLD: This is what separates good from great demand forecasting models.
        """
        df = df.copy()
        date = df[self.date_col]

        # === Calendar Features ===
        df["year"] = date.dt.year
        df["month"] = date.dt.month
        df["day"] = date.dt.day
        df["day_of_week"] = date.dt.dayofweek       # 0=Mon, 6=Sun
        df["day_of_year"] = date.dt.dayofyear
        df["week_of_year"] = date.dt.isocalendar().week.astype(int)
        df["quarter"] = date.dt.quarter
        df["is_weekend"] = (date.dt.dayofweek >= 5).astype(int)
        df["is_month_start"] = date.dt.is_month_start.astype(int)
        df["is_month_end"] = date.dt.is_month_end.astype(int)
        df["is_quarter_end"] = date.dt.is_quarter_end.astype(int)

        # === Cyclical Encoding (preserves circular nature of time) ===
        # WHY: Month 12 is close to month 1, but numeric encoding says 12 >> 1
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

        # === Lag Features (past values as predictors) ===
        # WHY: Yesterday's demand is the strongest predictor of today's
        group_col = "product_category" if "product_category" in df.columns else None
        if group_col:
            grp = df.groupby(group_col)[self.target_col]
        else:
            grp = df[self.target_col]

        for lag in [1, 7, 14, 21, 28, 30, 60, 90]:
            col_name = f"lag_{lag}"
            if group_col:
                df[col_name] = grp.shift(lag).values
            else:
                df[col_name] = df[self.target_col].shift(lag)

        # === Rolling Statistics ===
        # WHY: Captures local trends and volatility patterns
        for window in [7, 14, 30, 60]:
            if group_col:
                rolled = grp.shift(1).rolling(window=window)
            else:
                rolled = df[self.target_col].shift(1).rolling(window=window)
            df[f"rolling_mean_{window}"] = rolled.mean().values if group_col else rolled.mean()
            df[f"rolling_std_{window}"] = rolled.std().values if group_col else rolled.std()

        # === Exponential Weighted Mean ===
        # WHY: Recent data matters more than older data
        if group_col:
            df["ewm_7"] = grp.shift(1).ewm(span=7).mean().values
            df["ewm_30"] = grp.shift(1).ewm(span=30).mean().values
        else:
            df["ewm_7"] = df[self.target_col].shift(1).ewm(span=7).mean()
            df["ewm_30"] = df[self.target_col].shift(1).ewm(span=30).mean()

        print(f"✅ Feature engineering complete. New shape: {df.shape}")
        return df

    def prepare_for_model(self, df: pd.DataFrame, product: str = None,
                          test_size: float = 0.2) -> dict:
        """
        Final preparation: filter, drop NaN lag rows, split, scale.
        Returns dict with train/test arrays ready for model consumption.
        """
        if product and "product_category" in df.columns:
            df = df[df["product_category"] == product].copy()

        # Drop rows with NaN from lag features (first 90 rows)
        df = df.dropna().reset_index(drop=True)

        # Time-aware split (NEVER shuffle time series!)
        # WHY: Shuffling leaks future data into training — classic ML mistake
        split_idx = int(len(df) * (1 - test_size))
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        # Feature columns (exclude date, target, categorical)
        exclude = [self.date_col, self.target_col, "product_category"]
        self.feature_columns = [c for c in df.columns if c not in exclude
                                 and df[c].dtype in [np.float64, np.int64, np.int32, float, int]]

        X_train = train_df[self.feature_columns].values
        y_train = train_df[self.target_col].values
        X_test = test_df[self.feature_columns].values
        y_test = test_df[self.target_col].values

        # Scale features
        X_train_scaled = self.feature_scaler.fit_transform(X_train)
        X_test_scaled = self.feature_scaler.transform(X_test)

        # Scale target separately (for inverse transform later)
        y_train_scaled = self.scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
        y_test_scaled = self.scaler.transform(y_test.reshape(-1, 1)).ravel()
        self.is_fitted = True

        print(f"✅ Data split complete:")
        print(f"   Train: {len(train_df):,} rows ({train_df[self.date_col].min()} → {train_df[self.date_col].max()})")
        print(f"   Test:  {len(test_df):,} rows ({test_df[self.date_col].min()} → {test_df[self.date_col].max()})")

        return {
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "y_train": y_train_scaled,
            "y_test": y_test_scaled,
            "y_train_raw": y_train,
            "y_test_raw": y_test,
            "train_dates": train_df[self.date_col].values,
            "test_dates": test_df[self.date_col].values,
            "train_df": train_df,
            "test_df": test_df,
            "feature_columns": self.feature_columns,
        }

    def create_lstm_sequences(self, data: np.ndarray, lookback: int = 30) -> tuple:
        """
        Convert time series into [samples, timesteps, features] for LSTM.
        WHY: LSTM needs sequences (sliding windows) not individual points.
        HOW: Sliding window of `lookback` days to predict day `lookback+1`.
        """
        X, y = [], []
        for i in range(lookback, len(data)):
            X.append(data[i - lookback:i])
            y.append(data[i])
        return np.array(X), np.array(y)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        """Convert scaled predictions back to original demand units."""
        return self.scaler.inverse_transform(values.reshape(-1, 1)).ravel()


class FeatureImportanceAnalyzer:
    """Analyze which features matter most for demand prediction."""

    @staticmethod
    def get_correlations(df: pd.DataFrame, target: str = "demand") -> dict:
        """Compute feature-target correlations for insight generation."""
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()[target].drop(target).sort_values(ascending=False)
        return {
            "top_positive": corr.head(5).to_dict(),
            "top_negative": corr.tail(5).to_dict(),
            "all": corr.to_dict()
        }

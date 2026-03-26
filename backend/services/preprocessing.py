import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")

class DataPreprocessor:

    def __init__(self, target_col: str = "demand", date_col: str = "date"):
        self.target_col = target_col
        self.date_col = date_col
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy="median")
        self.feature_columns = []
        self.is_fitted = False

    def load_and_validate(self, filepath: str) -> pd.DataFrame:
        df = pd.read_csv(filepath)

        if self.date_col not in df.columns:
            raise ValueError(f"Dataset must contain '{self.date_col}' column")
        if self.target_col not in df.columns:
            raise ValueError(f"Dataset must contain '{self.target_col}' (demand) column")

        df[self.date_col] = pd.to_datetime(df[self.date_col], infer_datetime_format=True)
        df = df.sort_values(self.date_col).reset_index(drop=True)

        initial_len = len(df)
        df = df.drop_duplicates(subset=[self.date_col] if "product_category" not in df.columns
                                else [self.date_col, "product_category"])
        if len(df) < initial_len:
            print(f"⚠️  Removed {initial_len - len(df)} duplicate rows")

        df = df[df[self.target_col] >= 0]

        print(f"✅ Loaded dataset: {len(df):,} rows, {len(df.columns)} columns")
        print(f"   Date range: {df[self.date_col].min()} → {df[self.date_col].max()}")
        return df

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        df[self.target_col] = df[self.target_col].fillna(method="ffill").fillna(method="bfill")

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(df[col].median())

        missing = df.isnull().sum().sum()
        print(f"✅ Missing values handled. Remaining nulls: {missing}")
        return df

    def handle_outliers(self, df: pd.DataFrame, method: str = "iqr") -> pd.DataFrame:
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
        df = df.copy()
        date = df[self.date_col]

        df["year"] = date.dt.year
        df["month"] = date.dt.month
        df["day"] = date.dt.day
        df["day_of_week"] = date.dt.dayofweek
        df["day_of_year"] = date.dt.dayofyear
        df["week_of_year"] = date.dt.isocalendar().week.astype(int)
        df["quarter"] = date.dt.quarter
        df["is_weekend"] = (date.dt.dayofweek >= 5).astype(int)
        df["is_month_start"] = date.dt.is_month_start.astype(int)
        df["is_month_end"] = date.dt.is_month_end.astype(int)
        df["is_quarter_end"] = date.dt.is_quarter_end.astype(int)

        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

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

        for window in [7, 14, 30, 60]:
            if group_col:
                rolled = grp.shift(1).rolling(window=window)
            else:
                rolled = df[self.target_col].shift(1).rolling(window=window)
            df[f"rolling_mean_{window}"] = rolled.mean().values if group_col else rolled.mean()
            df[f"rolling_std_{window}"] = rolled.std().values if group_col else rolled.std()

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
        if product and "product_category" in df.columns:
            df = df[df["product_category"] == product].copy()

        df = df.dropna().reset_index(drop=True)

        split_idx = int(len(df) * (1 - test_size))
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        exclude = [self.date_col, self.target_col, "product_category"]
        self.feature_columns = [c for c in df.columns if c not in exclude
                                 and df[c].dtype in [np.float64, np.int64, np.int32, float, int]]

        X_train = train_df[self.feature_columns].values
        y_train = train_df[self.target_col].values
        X_test = test_df[self.feature_columns].values
        y_test = test_df[self.target_col].values

        X_train_scaled = self.feature_scaler.fit_transform(X_train)
        X_test_scaled = self.feature_scaler.transform(X_test)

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
        X, y = [], []
        for i in range(lookback, len(data)):
            X.append(data[i - lookback:i])
            y.append(data[i])
        return np.array(X), np.array(y)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return self.scaler.inverse_transform(values.reshape(-1, 1)).ravel()

class FeatureImportanceAnalyzer:

    @staticmethod
    def get_correlations(df: pd.DataFrame, target: str = "demand") -> dict:
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()[target].drop(target).sort_values(ascending=False)
        return {
            "top_positive": corr.head(5).to_dict(),
            "top_negative": corr.tail(5).to_dict(),
            "all": corr.to_dict()
        }

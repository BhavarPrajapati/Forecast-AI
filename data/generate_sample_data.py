"""
Sample Dataset Generator for AI Demand Forecasting System
Generates realistic retail/e-commerce demand data with:
- Seasonality (weekly + yearly)
- Trend
- Promotions effect
- Holiday spikes
- Random noise
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_demand_data(
    start_date="2020-01-01",
    end_date="2024-12-31",
    products=None,
    output_path="sample_demand.csv"
):
    """
    Generate synthetic but realistic demand data.
    WHY: Real datasets are proprietary. This gives a realistic starting point.
    HOW: Uses sine waves for seasonality + linear trend + random shocks.
    REAL-WORLD: Mirrors Walmart/Amazon SKU-level demand patterns.
    """
    if products is None:
        products = ["Electronics", "Clothing", "Food", "Home_Appliances", "Sports"]

    np.random.seed(42)
    date_range = pd.date_range(start=start_date, end=end_date, freq="D")
    records = []

    for product in products:
        # Product-specific base demand
        base_demand = {
            "Electronics": 500,
            "Clothing": 300,
            "Food": 1200,
            "Home_Appliances": 150,
            "Sports": 200,
        }.get(product, 300)

        # Trend coefficient (some products grow, some decline)
        trend_coef = np.random.uniform(-0.02, 0.08)

        for i, date in enumerate(date_range):
            # 1. Linear trend component
            trend = base_demand + (trend_coef * i)

            # 2. Weekly seasonality (weekends higher for most categories)
            day_of_week = date.dayofweek
            weekly_effect = {
                "Electronics": [1.0, 0.9, 0.95, 1.0, 1.1, 1.3, 1.2],
                "Clothing": [0.9, 0.85, 0.9, 1.0, 1.2, 1.4, 1.3],
                "Food": [0.95, 1.0, 1.0, 1.05, 1.1, 1.2, 1.15],
                "Home_Appliances": [1.0, 0.9, 0.95, 0.95, 1.05, 1.2, 1.1],
                "Sports": [0.85, 0.9, 0.95, 1.0, 1.1, 1.3, 1.25],
            }.get(product, [1.0] * 7)[day_of_week]

            # 3. Yearly seasonality (Q4 holiday season)
            day_of_year = date.dayofyear
            yearly_effect = 1 + 0.3 * np.sin(2 * np.pi * (day_of_year - 80) / 365)

            # 4. Holiday spikes (Diwali, Christmas, New Year, etc.)
            holiday_boost = 1.0
            month, day = date.month, date.day
            if (month == 12 and day >= 20) or (month == 1 and day <= 5):
                holiday_boost = 2.5  # Christmas/New Year
            elif month == 11 and 1 <= day <= 15:
                holiday_boost = 1.8  # Diwali season
            elif month == 7 and 4 <= day <= 7:
                holiday_boost = 1.4  # Independence Day sale
            elif month == 2 and 12 <= day <= 15:
                holiday_boost = 1.3  # Valentine's Day

            # 5. Random promotions (flash sales)
            promotion = np.random.choice([1.0, 1.5, 2.0], p=[0.92, 0.05, 0.03])

            # 6. Random noise (real-world unpredictability)
            noise = np.random.normal(1.0, 0.08)

            # Combine all factors
            demand = max(0, int(
                trend * weekly_effect * yearly_effect * holiday_boost * promotion * noise
            ))

            # Additional features for ML
            records.append({
                "date": date.strftime("%Y-%m-%d"),
                "product_category": product,
                "demand": demand,
                "price": round(np.random.uniform(50, 500) * (1 / promotion), 2),
                "promotion": int(promotion > 1.0),
                "is_holiday": int(holiday_boost > 1.0),
                "temperature": round(20 + 15 * np.sin(2 * np.pi * (day_of_year - 172) / 365) + np.random.normal(0, 3), 1),
                "competitor_price": round(np.random.uniform(45, 520), 2),
                "stock_level": np.random.randint(0, 500),
                "marketing_spend": round(np.random.uniform(100, 5000) * promotion, 2),
            })

    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    print(f"✅ Generated {len(df):,} records for {len(products)} products")
    print(f"   Date range: {start_date} → {end_date}")
    print(f"   Saved to: {output_path}")
    return df


if __name__ == "__main__":
    df = generate_demand_data(output_path=os.path.join(os.path.dirname(__file__), "sample_demand.csv"))
    print("\nSample Preview:")
    print(df.head(10).to_string())
    print("\nStats:")
    print(df.groupby("product_category")["demand"].describe())

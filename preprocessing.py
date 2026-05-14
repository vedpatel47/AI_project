"""
Data Preprocessing Module
Handles data loading, cleaning, and feature engineering for demand prediction.
"""

from pathlib import Path
import numpy as np
import pandas as pd


# Configuration
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

TOP_N_PRODUCTS = 150
MIN_UNITS_SOLD = 5
OUTLIER_QUANTILE = 0.98

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

TARGET = "units_sold"

NUMERIC_FEATURES = [
    "price", "log_price", "avg_price_product", "price_ratio", "lag_price_1",
    "price_change", "price_change_pct", "price_x_lag", "price_rolling_mean_7",
    "price_vs_rolling_7", "day_of_week", "month", "week_of_year", "is_weekend",
    "lag_1", "lag_7", "lag_14", "rolling_mean_7", "rolling_mean_14",
    "rolling_mean_28", "rolling_std_7", "rolling_std_14",
    "product_avg_demand", "product_median_demand",
    "transaction_count", "transaction_count_lag_1", "rolling_transaction_count_7"
]

CATEGORICAL_FEATURES = ["product_id"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def resolve_column(df, possible_names, required=True):
    """
    Resolve column names flexibly to handle different naming conventions.
    """
    normalized = {
        str(c).lower().replace(" ", "").replace("_", ""): c
        for c in df.columns
    }

    for name in possible_names:
        key = name.lower().replace(" ", "").replace("_", "")
        if key in normalized:
            return normalized[key]

    if required:
        raise ValueError(
            f"Could not find any of these columns: {possible_names}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def load_raw_dataset(path):
    """
    Load and standardize raw retail dataset.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n\n"
            "Make sure your file is located at:\ndata/online_retail_cleaned.csv"
        )

    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    col_map = {
        "invoice_date": resolve_column(
            df, ["InvoiceDate", "Invoice Date", "date", "Date"]
        ),
        "product_id": resolve_column(
            df, ["StockCode", "Stock Code", "product_id", "ProductID", "item_id", "ItemID"]
        ),
        "quantity": resolve_column(
            df, ["Quantity", "quantity", "Qty", "units_sold", "Sales"]
        ),
        "unit_price": resolve_column(
            df, ["UnitPrice", "Unit Price", "price", "Price"]
        ),
        "revenue": resolve_column(
            df, ["Revenue", "revenue", "SalesRevenue"], required=False
        ),
        "invoice_no": resolve_column(
            df, ["InvoiceNo", "Invoice No", "Invoice", "transaction_id"], required=False
        ),
        "description": resolve_column(
            df, ["Description", "description"], required=False
        ),
        "country": resolve_column(
            df, ["Country", "country"], required=False
        ),
        "customer_id": resolve_column(
            df, ["CustomerID", "Customer ID", "customer_id"], required=False
        )
    }

    print("Resolved columns:")
    for key, value in col_map.items():
        print(f"  {key}: {value}")

    return df, col_map


def prepare_daily_dataset(raw_df, col_map, output_path=None):
    """
    Convert transaction-level data to daily product-level data with features.
    """
    df = raw_df.copy()

    invoice_date_col = col_map["invoice_date"]
    product_col = col_map["product_id"]
    quantity_col = col_map["quantity"]
    price_col = col_map["unit_price"]
    revenue_col = col_map["revenue"]
    invoice_no_col = col_map["invoice_no"]

    # Standardize columns
    df["InvoiceDate_std"] = pd.to_datetime(df[invoice_date_col], errors="coerce")
    df["product_id"] = df[product_col].astype(str)
    df["Quantity_std"] = pd.to_numeric(df[quantity_col], errors="coerce")
    df["UnitPrice_std"] = pd.to_numeric(df[price_col], errors="coerce")

    if revenue_col is not None:
        df["Revenue_std"] = pd.to_numeric(df[revenue_col], errors="coerce")
        df["Revenue_std"] = df["Revenue_std"].fillna(
            df["Quantity_std"] * df["UnitPrice_std"]
        )
    else:
        df["Revenue_std"] = df["Quantity_std"] * df["UnitPrice_std"]

    # Defensive cleaning
    df = df.dropna(
        subset=["InvoiceDate_std", "product_id", "Quantity_std", "UnitPrice_std", "Revenue_std"]
    )

    df = df[df["Quantity_std"] > 0]
    df = df[df["UnitPrice_std"] > 0]
    df = df[df["Revenue_std"] > 0]

    df["date"] = df["InvoiceDate_std"].dt.floor("D")

    if invoice_no_col is not None:
        df["InvoiceNo_std"] = df[invoice_no_col].astype(str)
        transaction_count_agg = ("InvoiceNo_std", "nunique")
    else:
        transaction_count_agg = ("Quantity_std", "count")

    # Convert to product-day data
    daily = (
        df.groupby(["product_id", "date"])
        .agg(
            units_sold=("Quantity_std", "sum"),
            revenue=("Revenue_std", "sum"),
            transaction_count=transaction_count_agg
        )
        .reset_index()
    )

    daily["price"] = daily["revenue"] / daily["units_sold"]
    daily = daily[daily["price"] > 0].copy()

    # Keep top products by coverage
    product_stats = (
        daily.groupby("product_id")
        .agg(
            active_days=("date", "nunique"),
            total_units=("units_sold", "sum"),
            avg_units=("units_sold", "mean")
        )
        .reset_index()
        .sort_values(["active_days", "total_units"], ascending=False)
    )

    top_products = product_stats.head(TOP_N_PRODUCTS)["product_id"].tolist()
    daily = daily[daily["product_id"].isin(top_products)].copy()

    # Time features
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["month"] = daily["date"].dt.month
    daily["week_of_year"] = daily["date"].dt.isocalendar().week.astype(int)
    daily["is_weekend"] = daily["day_of_week"].isin([5, 6]).astype(int)

    daily = daily.sort_values(["product_id", "date"]).reset_index(drop=True)

    group = daily.groupby("product_id", group_keys=False)

    # Demand lag features
    daily["lag_1"] = group["units_sold"].shift(1)
    daily["lag_7"] = group["units_sold"].shift(7)
    daily["lag_14"] = group["units_sold"].shift(14)

    # Rolling demand features
    daily["rolling_mean_7"] = group["units_sold"].transform(
        lambda s: s.shift(1).rolling(window=7, min_periods=3).mean()
    )
    daily["rolling_mean_14"] = group["units_sold"].transform(
        lambda s: s.shift(1).rolling(window=14, min_periods=5).mean()
    )
    daily["rolling_mean_28"] = group["units_sold"].transform(
        lambda s: s.shift(1).rolling(window=28, min_periods=7).mean()
    )
    daily["rolling_std_7"] = group["units_sold"].transform(
        lambda s: s.shift(1).rolling(window=7, min_periods=3).std()
    )
    daily["rolling_std_14"] = group["units_sold"].transform(
        lambda s: s.shift(1).rolling(window=14, min_periods=5).std()
    )

    # Product-level demand statistics
    daily["product_avg_demand"] = group["units_sold"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    daily["product_median_demand"] = group["units_sold"].transform(
        lambda s: s.shift(1).expanding().median()
    )

    # Transaction activity features
    daily["transaction_count_lag_1"] = group["transaction_count"].shift(1)
    daily["rolling_transaction_count_7"] = group["transaction_count"].transform(
        lambda s: s.shift(1).rolling(window=7, min_periods=3).mean()
    )

    # Price learning features
    daily["lag_price_1"] = group["price"].shift(1)
    daily["avg_price_product"] = group["price"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    daily["price_rolling_mean_7"] = group["price"].transform(
        lambda s: s.shift(1).rolling(window=7, min_periods=3).mean()
    )

    product_median_price = daily.groupby("product_id")["price"].transform("median")
    product_mean_demand = daily.groupby("product_id")["units_sold"].transform("mean")
    product_median_demand = daily.groupby("product_id")["units_sold"].transform("median")

    # Fill missing values
    daily["lag_price_1"] = daily["lag_price_1"].fillna(product_median_price)
    daily["avg_price_product"] = daily["avg_price_product"].fillna(product_median_price)
    daily["price_rolling_mean_7"] = daily["price_rolling_mean_7"].fillna(product_median_price)
    daily["rolling_std_7"] = daily["rolling_std_7"].fillna(0)
    daily["rolling_std_14"] = daily["rolling_std_14"].fillna(0)
    daily["product_avg_demand"] = daily["product_avg_demand"].fillna(product_mean_demand)
    daily["product_median_demand"] = daily["product_median_demand"].fillna(product_median_demand)
    daily["transaction_count_lag_1"] = daily["transaction_count_lag_1"].fillna(
        daily["transaction_count"]
    )
    daily["rolling_transaction_count_7"] = daily["rolling_transaction_count_7"].fillna(
        daily["transaction_count"]
    )

    # Derived price features
    eps = 1e-6
    daily["log_price"] = np.log1p(daily["price"])
    daily["price_ratio"] = daily["price"] / (daily["avg_price_product"] + eps)
    daily["price_change"] = daily["price"] - daily["lag_price_1"]
    daily["price_change_pct"] = daily["price_change"] / (daily["lag_price_1"] + eps)
    daily["price_x_lag"] = daily["price"] * daily["lag_1"]
    daily["price_vs_rolling_7"] = daily["price"] / (daily["price_rolling_mean_7"] + eps)

    # Drop rows missing required features
    model_df = daily.dropna(subset=FEATURES + [TARGET, "date"]).copy()

    # Filter noisy observations
    model_df = model_df[model_df["units_sold"] >= MIN_UNITS_SOLD]

    # Remove extreme outliers
    upper_limit = model_df["units_sold"].quantile(OUTLIER_QUANTILE)
    model_df = model_df[model_df["units_sold"] <= upper_limit]

    model_df = model_df.sort_values(["date", "product_id"]).reset_index(drop=True)

    if model_df.empty:
        raise ValueError(
            "Processed dataset is empty. Try lowering MIN_UNITS_SOLD, "
            "reducing lag features, or increasing TOP_N_PRODUCTS."
        )

    if output_path:
        model_df.to_csv(output_path, index=False)
        print(f"Processed dataset saved to: {output_path}")

    print(f"Final shape: {model_df.shape}")
    print(f"Unique products: {model_df['product_id'].nunique()}")
    print(f"Date range: {model_df['date'].min()} to {model_df['date'].max()}")
    print(f"Average units sold: {model_df['units_sold'].mean():.2f}")

    return model_df


def split_by_time(df):
    """
    Time-based train/validation/test split.
    """
    df = df.sort_values("date").reset_index(drop=True)

    unique_dates = np.array(sorted(df["date"].unique()))

    if len(unique_dates) < 10:
        raise ValueError("Not enough unique dates for time-based split.")

    train_end = int(len(unique_dates) * TRAIN_RATIO)
    validation_end = int(len(unique_dates) * (TRAIN_RATIO + VALIDATION_RATIO))

    train_dates = unique_dates[:train_end]
    validation_dates = unique_dates[train_end:validation_end]
    test_dates = unique_dates[validation_end:]

    train_df = df[df["date"].isin(train_dates)].copy()
    validation_df = df[df["date"].isin(validation_dates)].copy()
    test_df = df[df["date"].isin(test_dates)].copy()

    return train_df, validation_df, test_df

"""
Streamlit App for Demand Prediction and Price Optimization
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import streamlit as st

from preprocessing import FEATURES


class PricingEngine:
    """
    Pricing optimization engine using demand predictions.
    """

    def __init__(self, model, features, use_elasticity=True, elasticity=-1.20, price_multipliers=None):
        self.model = model
        self.features = features
        self.use_elasticity = use_elasticity
        self.elasticity = elasticity
        self.price_multipliers = price_multipliers or [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15]

    def _elasticity_adjustment(self, base_price, candidate_price):
        """
        Apply price elasticity adjustment to demand.
        """
        if not self.use_elasticity:
            return 1.0

        relative_change = (candidate_price - base_price) / max(base_price, 1e-6)
        adjustment = 1 + (self.elasticity * relative_change)

        return float(np.clip(adjustment, 0.50, 1.50))

    def _make_candidate_row(self, scenario_row, base_price, candidate_price):
        """
        Create feature row for a candidate price.
        """
        row = scenario_row.copy()
        avg_price = max(float(row["avg_price_product"]), 1e-6)
        prev_price = max(float(base_price), 1e-6)

        row["price"] = candidate_price
        row["log_price"] = np.log1p(candidate_price)
        row["price_ratio"] = candidate_price / avg_price
        row["lag_price_1"] = prev_price
        row["price_change"] = candidate_price - prev_price
        row["price_change_pct"] = row["price_change"] / prev_price
        row["price_x_lag"] = candidate_price * row["lag_1"]
        row["price_vs_rolling_7"] = candidate_price / max(
            float(row["price_rolling_mean_7"]), 1e-6
        )

        return row

    def simulate_price_curve(self, scenario_row, current_price=None):
        """
        Simulate demand for different price points.
        """
        if current_price is not None:
            base_price = float(current_price)
        else:
            base_price = float(scenario_row["price"])

        results = []

        for multiplier in self.price_multipliers:
            candidate_price = base_price * multiplier

            candidate_row = self._make_candidate_row(
                scenario_row, base_price, candidate_price
            )

            feature_df = pd.DataFrame([candidate_row[self.features]])
            raw_demand = float(np.clip(self.model.predict(feature_df)[0], 0, None))

            elasticity_adj = self._elasticity_adjustment(base_price, candidate_price)
            adjusted_demand = raw_demand * elasticity_adj

            revenue = candidate_price * adjusted_demand

            results.append({
                "price": round(candidate_price, 2),
                "demand": round(adjusted_demand, 2),
                "revenue": round(revenue, 2)
            })

        curve_df = pd.DataFrame(results)
        best_idx = curve_df["revenue"].idxmax()
        curve_df["optimal"] = False
        curve_df.loc[best_idx, "optimal"] = True

        return curve_df


def load_model_and_metadata(models_dir="models"):
    """
    Load trained model and metadata.
    """
    models_path = Path(models_dir)
    model_path = models_path / "best_model.pkl"
    metadata_path = models_path / "metadata.json"

    if not model_path.exists():
        st.error(f"Model not found at {model_path}")
        return None, None

    if not metadata_path.exists():
        st.error(f"Metadata not found at {metadata_path}")
        return None, None

    model = joblib.load(model_path)
    with open(metadata_path) as f:
        metadata = json.load(f)

    return model, metadata


def main():
    """
    Main Streamlit app.
    """
    st.set_page_config(page_title="Demand Forecasting & Price Optimization", layout="wide")

    st.title("📊 Demand Forecasting & Price Optimization")

    st.sidebar.header("Settings")
    mode = st.sidebar.radio("Select Mode", ["📈 Predictions", "💰 Price Optimization"])

    # Load model
    model, metadata = load_model_and_metadata()

    if model is None or metadata is None:
        st.error("Could not load model. Please ensure model files exist in the 'models' directory.")
        return

    st.sidebar.info(
        f"**Model:** {metadata['best_model']}\n\n"
        f"**Test R²:** {metadata['test_metrics']['r2']:.3f}\n\n"
        f"**Test MAE:** {metadata['test_metrics']['mae']:.2f}"
    )

    # --- MODE: PREDICTIONS ---
    if mode == "📈 Predictions":
        st.subheader("Make Demand Predictions")

        col1, col2 = st.columns(2)

        with col1:
            product_id = st.text_input("Product ID", "1001")
            day_of_week = st.slider("Day of Week", 0, 6, 3)
            month = st.slider("Month", 1, 12, 6)
            week_of_year = st.slider("Week of Year", 1, 52, 26)

        with col2:
            price = st.number_input("Price", min_value=0.01, value=10.0, step=0.5)
            lag_1 = st.number_input("Previous Day Units Sold", min_value=0.0, value=50.0, step=5.0)
            transaction_count = st.slider("Transaction Count", 1, 100, 10)
            product_avg_demand = st.number_input("Product Avg Demand", min_value=0.0, value=50.0, step=5.0)

        is_weekend = 1 if day_of_week in [5, 6] else 0

        if st.button("🔮 Predict Demand"):
            try:
                # Create feature row
                feature_row = {f: 0 for f in FEATURES}
                feature_row.update({
                    "product_id": product_id,
                    "price": price,
                    "log_price": np.log1p(price),
                    "avg_price_product": price,
                    "price_ratio": 1.0,
                    "lag_price_1": price,
                    "price_change": 0,
                    "price_change_pct": 0,
                    "price_x_lag": price * lag_1,
                    "price_vs_rolling_7": 1.0,
                    "day_of_week": day_of_week,
                    "month": month,
                    "week_of_year": week_of_year,
                    "is_weekend": is_weekend,
                    "lag_1": lag_1,
                    "lag_7": lag_1,
                    "lag_14": lag_1,
                    "rolling_mean_7": lag_1,
                    "rolling_mean_14": lag_1,
                    "rolling_mean_28": lag_1,
                    "rolling_std_7": 0,
                    "rolling_std_14": 0,
                    "product_avg_demand": product_avg_demand,
                    "product_median_demand": product_avg_demand,
                    "transaction_count": transaction_count,
                    "transaction_count_lag_1": transaction_count,
                    "rolling_transaction_count_7": transaction_count,
                    "price_rolling_mean_7": price
                })

                X = pd.DataFrame([feature_row])
                prediction = np.clip(model.predict(X)[0], 0, None)

                st.success(f"### 📍 Predicted Demand: **{prediction:.0f} units**")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Base Price", f"${price:.2f}")
                with col2:
                    st.metric("Expected Revenue", f"${price * prediction:.2f}")
                with col3:
                    st.metric("Previous Day Demand", f"{lag_1:.0f} units")

            except Exception as e:
                st.error(f"Prediction failed: {str(e)}")

    # --- MODE: PRICE OPTIMIZATION ---
    else:
        st.subheader("Price Optimization Analysis")

        col1, col2 = st.columns(2)

        with col1:
            current_price = st.number_input("Current Price", min_value=0.01, value=10.0, step=0.5)
            lag_1 = st.number_input("Previous Day Units", min_value=0.0, value=50.0, step=5.0)
            product_avg_demand = st.number_input("Product Avg Demand", min_value=0.0, value=50.0, step=5.0)

        with col2:
            day_of_week = st.slider("Day of Week", 0, 6, 3)
            month = st.slider("Month", 1, 12, 6)
            transaction_count = st.slider("Transaction Count", 1, 100, 10)

        is_weekend = 1 if day_of_week in [5, 6] else 0

        if st.button("💡 Optimize Price"):
            try:
                feature_row = {f: 0 for f in FEATURES}
                feature_row.update({
                    "product_id": "1001",
                    "price": current_price,
                    "log_price": np.log1p(current_price),
                    "avg_price_product": current_price,
                    "price_ratio": 1.0,
                    "lag_price_1": current_price,
                    "price_change": 0,
                    "price_change_pct": 0,
                    "price_x_lag": current_price * lag_1,
                    "price_vs_rolling_7": 1.0,
                    "day_of_week": day_of_week,
                    "month": month,
                    "week_of_year": 26,
                    "is_weekend": is_weekend,
                    "lag_1": lag_1,
                    "lag_7": lag_1,
                    "lag_14": lag_1,
                    "rolling_mean_7": lag_1,
                    "rolling_mean_14": lag_1,
                    "rolling_mean_28": lag_1,
                    "rolling_std_7": 0,
                    "rolling_std_14": 0,
                    "product_avg_demand": product_avg_demand,
                    "product_median_demand": product_avg_demand,
                    "transaction_count": transaction_count,
                    "transaction_count_lag_1": transaction_count,
                    "rolling_transaction_count_7": transaction_count,
                    "price_rolling_mean_7": current_price
                })

                engine = PricingEngine(model, FEATURES, use_elasticity=True, elasticity=-1.20)
                price_curve = engine.simulate_price_curve(pd.Series(feature_row), current_price)

                # Display table
                st.dataframe(
                    price_curve.rename(columns={"optimal": "🎯 Optimal"}),
                    use_container_width=True,
                    hide_index=True
                )

                # Find optimal
                optimal_row = price_curve[price_curve["optimal"]]
                if not optimal_row.empty:
                    opt_price = optimal_row.iloc[0]["price"]
                    opt_revenue = optimal_row.iloc[0]["revenue"]

                    st.success(f"### 🎯 Optimal Price: ${opt_price:.2f}")
                    st.metric("Optimized Revenue", f"${opt_revenue:.2f}")

                # Chart
                st.line_chart(price_curve.set_index("price")[["demand", "revenue"]])

            except Exception as e:
                st.error(f"Optimization failed: {str(e)}")

    st.divider()
    st.caption("Built with Streamlit | ML Model: Demand Forecasting")


if __name__ == "__main__":
    main()

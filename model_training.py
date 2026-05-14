"""
Model Training Module
Trains and evaluates multiple ML models for demand prediction.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, VotingRegressor
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
)
from sklearn.inspection import permutation_importance

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except Exception:
    LIGHTGBM_AVAILABLE = False
    print("LightGBM not available. Install with: pip install lightgbm")

warnings.filterwarnings("ignore")

from preprocessing import (
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, FEATURES, TARGET,
    RANDOM_STATE, split_by_time
)


class ModelTrainer:
    """
    Handles model training, evaluation, and selection.
    """

    def __init__(self, output_dir="outputs", models_dir="models"):
        self.output_dir = Path(output_dir)
        self.models_dir = Path(models_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)

    def get_candidate_models(self):
        """
        Get dictionary of candidate models.
        """
        models = {
            "Ridge Regression": Ridge(alpha=10.0, random_state=RANDOM_STATE),
            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                max_depth=20,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),
            "HistGradientBoosting": HistGradientBoostingRegressor(
                max_iter=200,
                max_depth=8,
                learning_rate=0.1,
                random_state=RANDOM_STATE
            )
        }

        if LIGHTGBM_AVAILABLE:
            models["LightGBM"] = LGBMRegressor(
                n_estimators=150,
                max_depth=8,
                learning_rate=0.1,
                random_state=RANDOM_STATE,
                verbose=-1
            )

        return models

    def create_model_pipeline(self, estimator):
        """
        Create preprocessing + model pipeline.
        """
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_FEATURES),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES)
            ]
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", TransformedTargetRegressor(
                    regressor=estimator,
                    transformer=StandardScaler()
                ))
            ]
        )

        return pipeline

    def compute_metrics(self, y_true, y_pred):
        """
        Compute evaluation metrics.
        """
        return {
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "medae": float(median_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred))
        }

    def train_and_evaluate(self, model_df):
        """
        Train all candidate models and return comparison metrics.
        """
        train_df, validation_df, test_df = split_by_time(model_df)

        X_train = train_df[FEATURES]
        y_train = train_df[TARGET]
        X_validation = validation_df[FEATURES]
        y_validation = validation_df[TARGET]
        X_test = test_df[FEATURES]
        y_test = test_df[TARGET]

        # Naive baseline
        naive_pred = np.tile(y_validation.mean(), len(y_validation))
        naive_metrics = self.compute_metrics(y_validation.values, naive_pred)

        metrics_list = [
            {**naive_metrics, "model": "Naive Lag-1 Baseline"}
        ]

        candidates = self.get_candidate_models()

        for model_name, estimator in candidates.items():
            print(f"\nTraining {model_name}...")

            pipeline = self.create_model_pipeline(estimator)
            pipeline.fit(X_train, y_train)

            val_pred = np.clip(pipeline.predict(X_validation), 0, None)
            val_metrics = self.compute_metrics(y_validation.values, val_pred)

            metrics_list.append({**val_metrics, "model": model_name})
            print(f"  MAE: {val_metrics['mae']:.2f}")

        metrics_df = pd.DataFrame(metrics_list).sort_values("mae")
        metrics_df.to_csv(self.output_dir / "model_comparison_metrics.csv", index=False)

        print("\nModel Comparison:")
        print(metrics_df.to_string(index=False))

        return metrics_df, train_df, validation_df, test_df, X_train, y_train, X_validation, y_validation, X_test, y_test

    def finalize_model(self, metrics_df, X_train, y_train, X_validation, y_validation, X_test, y_test):
        """
        Train final model and save it.
        """
        ml_metrics = metrics_df[metrics_df["model"] != "Naive Lag-1 Baseline"]
        best_model_name = ml_metrics.iloc[0]["model"]

        print(f"\nBest model: {best_model_name}")

        best_estimator = self.get_candidate_models()[best_model_name]
        best_model = self.create_model_pipeline(best_estimator)

        X_train_val = pd.concat([X_train, X_validation])
        y_train_val = pd.concat([y_train, y_validation])

        best_model.fit(X_train_val, y_train_val)

        test_pred = np.clip(best_model.predict(X_test), 0, None)
        test_metrics = self.compute_metrics(y_test.values, test_pred)

        print("\nTest Metrics:")
        print(json.dumps(test_metrics, indent=2))

        # Save model
        model_path = self.models_dir / "best_model.pkl"
        joblib.dump(best_model, model_path)
        print(f"\nModel saved to: {model_path}")

        # Save metadata
        metadata = {
            "best_model": best_model_name,
            "test_metrics": test_metrics,
            "features": FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "target": TARGET,
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_validation)),
            "test_rows": int(len(X_test)),
            "split_strategy": "Time-based: 70% train, 15% validation, 15% test"
        }

        metadata_path = self.models_dir / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"Metadata saved to: {metadata_path}")

        # Save predictions
        test_df_with_pred = pd.DataFrame({
            "actual": y_test.values,
            "predicted": test_pred,
            "error": np.abs(y_test.values - test_pred)
        })
        pred_path = self.output_dir / "test_predictions.csv"
        test_df_with_pred.to_csv(pred_path, index=False)

        return best_model, best_model_name, test_metrics

    def compute_feature_importance(self, best_model, X_test, y_test, top_n=15):
        """
        Compute and save feature importance.
        """
        print("\nComputing feature importance...")

        sample_size = min(500, len(X_test))
        X_sample = X_test.sample(sample_size, random_state=RANDOM_STATE)
        y_sample = y_test.loc[X_sample.index]

        perm = permutation_importance(
            best_model, X_sample, y_sample,
            n_repeats=5, random_state=RANDOM_STATE,
            scoring="neg_mean_absolute_error"
        )

        importance_df = pd.DataFrame({
            "feature": FEATURES,
            "importance": perm.importances_mean
        }).sort_values("importance", ascending=False)

        importance_path = self.output_dir / "feature_importance.csv"
        importance_df.to_csv(importance_path, index=False)

        print(f"Top {top_n} features:")
        print(importance_df.head(top_n).to_string(index=False))

        return importance_df

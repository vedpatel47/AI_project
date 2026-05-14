"""
Main training script to run the full ML pipeline.
"""

from pathlib import Path
from preprocessing import load_raw_dataset, prepare_daily_dataset
from model_training import ModelTrainer


def main():
    """
    Execute the full training pipeline.
    """
    # Setup directories
    data_dir = Path("data")
    models_dir = Path("models")
    output_dir = Path("outputs")

    data_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    # Load and preprocess data
    print("=" * 60)
    print("STEP 1: Loading and Preprocessing Data")
    print("=" * 60)

    raw_data_path = data_dir / "online_retail_cleaned.csv"
    processed_data_path = data_dir / "processed_daily_retail.csv"

    raw_df, col_map = load_raw_dataset(raw_data_path)
    print(f"Raw dataset shape: {raw_df.shape}\n")

    model_df = prepare_daily_dataset(
        raw_df, col_map,
        output_path=processed_data_path
    )

    # Train models
    print("\n" + "=" * 60)
    print("STEP 2: Training and Evaluating Models")
    print("=" * 60 + "\n")

    trainer = ModelTrainer(
        output_dir=str(output_dir),
        models_dir=str(models_dir)
    )

    metrics_df, train_df, val_df, test_df, X_train, y_train, X_val, y_val, X_test, y_test = trainer.train_and_evaluate(
        model_df
    )

    # Finalize and save best model
    print("\n" + "=" * 60)
    print("STEP 3: Finalizing Best Model")
    print("=" * 60 + "\n")

    best_model, best_name, test_metrics = trainer.finalize_model(
        metrics_df, X_train, y_train, X_val, y_val, X_test, y_test
    )

    # Compute feature importance
    print("\n" + "=" * 60)
    print("STEP 4: Computing Feature Importance")
    print("=" * 60 + "\n")

    importance_df = trainer.compute_feature_importance(best_model, X_test, y_test, top_n=15)

    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE")
    print("=" * 60)
    print(f"Model: {best_name}")
    print(f"Test MAE: {test_metrics['mae']:.2f}")
    print(f"Test R²: {test_metrics['r2']:.3f}")
    print(f"\nTo run the app, execute: streamlit run app.py")


if __name__ == "__main__":
    main()

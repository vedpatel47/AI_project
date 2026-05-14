# Demand Forecasting & Price Optimization

A complete machine learning pipeline for retail demand prediction and dynamic price optimization built with Python, scikit-learn, and Streamlit.

## 📋 Project Overview

This project includes:
- **Data Preprocessing** — Load, clean, and engineer features from transaction-level retail data
- **Model Training** — Train multiple ML models (Ridge, Random Forest, HistGradientBoosting, LightGBM) and select the best performer
- **Streamlit App** — Interactive web interface for demand predictions and price optimization
- **Feature Engineering** — 30+ features including lag, rolling, price, and temporal features

## 📁 Project Structure

```
AI_project/
├── preprocessing.py          # Data loading and feature engineering
├── model_training.py         # Model training and evaluation
├── app.py                    # Streamlit web application
├── main.py                   # Training orchestration script
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── data/
│   └── online_retail_cleaned.csv    # Input dataset (you need to provide this)
│   └── processed_daily_retail.csv   # Generated after preprocessing
├── models/
│   ├── best_model.pkl              # Trained model (generated)
│   └── metadata.json               # Model metadata (generated)
└── outputs/
    ├── model_comparison_metrics.csv # Model performance comparison
    ├── test_predictions.csv         # Model predictions on test data
    ├── feature_importance.csv       # Feature importance scores
    └── [visualizations]             # Training visualizations
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd AI_project
pip install -r requirements.txt
```

Required packages:
- `pandas` — Data manipulation
- `numpy` — Numerical computing
- `scikit-learn` — ML models and preprocessing
- `joblib` — Model serialization
- `lightgbm` — LightGBM model (optional but recommended)
- `streamlit` — Web app framework
- `matplotlib` — Visualizations

### 2. Prepare Your Dataset

Place your retail dataset in `data/online_retail_cleaned.csv`. The dataset should have columns like:
- `InvoiceDate` or `Date` — Transaction date
- `StockCode` or `ProductID` — Product identifier
- `Quantity` — Units sold
- `UnitPrice` — Price per unit
- `InvoiceNo` (optional) — Invoice/transaction ID

**Supported column names are flexible** — The code automatically detects common naming variations.

### 3. Train the Model

Run the complete training pipeline:

```bash
python main.py
```

This will:
1. Load and preprocess your dataset
2. Create 30+ engineered features
3. Train 4 candidate models
4. Compare performance on validation data
5. Finalize the best model on train + validation data
6. Save the model and metadata
7. Compute feature importances

**Output:** 
- Trained model saved to `models/best_model.pkl`
- Metadata saved to `models/metadata.json`
- Metrics and visualizations in `outputs/`

### 4. Run the Streamlit App

```bash
streamlit run app.py
```

Open your browser to **http://localhost:8501** to access the app.

## 📊 Features

### Preprocessing Module (`preprocessing.py`)

- **Flexible column resolution** — Automatically detects standard column names
- **Daily aggregation** — Converts transaction-level to product-day level data
- **30+ features** including:
  - Price features: log price, price ratios, price changes
  - Demand features: lags (1, 7, 14 days), rolling averages, volatility
  - Time features: day of week, month, week number, weekend flag
  - Product features: historical demand statistics
  - Transaction features: transaction counts and trends

- **Time-based splitting** — 70% train, 15% validation, 15% test
- **Outlier removal** — Filters extreme demand spikes and low-volume records

### Model Training (`model_training.py`)

**Candidate Models:**
1. **Ridge Regression** — Linear baseline with L2 regularization
2. **Random Forest** — Ensemble of decision trees
3. **HistGradientBoosting** — Fast gradient boosting
4. **LightGBM** — Fast and memory-efficient gradient boosting (optional)

**Pipeline:**
- StandardScaler for numeric features
- OneHotEncoder for categorical features (product_id)
- TransformedTargetRegressor for target normalization

**Evaluation Metrics:**
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- Median Absolute Error
- R² Score

### Streamlit App (`app.py`)

Two interactive modes:

#### 📈 Predictions Mode
- Input product and market features
- Get real-time demand forecasts
- View predicted vs. expected revenue

#### 💰 Price Optimization Mode
- Simulate demand across 7 price points (0.85x to 1.15x current price)
- Apply price elasticity adjustments (-1.20 elasticity by default)
- Find optimal price that maximizes revenue
- Interactive price curve visualization

## 📈 Workflow

### Training Workflow

```
Raw Dataset
    ↓
Load & Standardize Columns
    ↓
Aggregate to Daily Product Level
    ↓
Engineer 30+ Features
    ↓
Time-based Split (Train/Val/Test)
    ↓
Train 4 Candidate Models
    ↓
Select Best Model (lowest validation MAE)
    ↓
Finalize on Train+Val, Evaluate on Test
    ↓
Save Model + Metadata
```

### Prediction Workflow

```
User Input (Features)
    ↓
Load Trained Model & Preprocessing Pipeline
    ↓
Standardize & Encode Features
    ↓
Predict Demand
    ↓
Simulate Price Curve (if optimization mode)
    ↓
Display Results & Visualization
```

## 🔧 Configuration

Key parameters in `preprocessing.py`:

```python
TOP_N_PRODUCTS = 150              # Keep top N products by volume
MIN_UNITS_SOLD = 5                # Filter out low-volume days
OUTLIER_QUANTILE = 0.98           # Remove demand spikes above 98th percentile
TRAIN_RATIO = 0.70                # 70% training data
VALIDATION_RATIO = 0.15           # 15% validation data
TEST_RATIO = 0.15                 # 15% test data
```

## 📝 Example Usage

### Command Line

```bash
# Install dependencies
pip install -r requirements.txt

# Train model (requires dataset in data/online_retail_cleaned.csv)
python main.py

# Launch app
streamlit run app.py
```

### Python API

```python
from preprocessing import load_raw_dataset, prepare_daily_dataset
from model_training import ModelTrainer
import joblib

# Load and preprocess data
raw_df, col_map = load_raw_dataset("data/online_retail_cleaned.csv")
model_df = prepare_daily_dataset(raw_df, col_map)

# Train models
trainer = ModelTrainer()
metrics_df, *splits = trainer.train_and_evaluate(model_df)

# Get best model
best_model, name, metrics = trainer.finalize_model(metrics_df, *splits)

# Make predictions
import pandas as pd
feature_row = pd.DataFrame([...])  # Your features
prediction = best_model.predict(feature_row)
```

## 📊 Sample Output

After running `main.py`:

```
============================================================
STEP 1: Loading and Preprocessing Data
============================================================
Raw dataset shape: (500000, 8)
Resolved columns:
  invoice_date: InvoiceDate
  product_id: StockCode
  ...

Processed dataset saved to: data/processed_daily_retail.csv
Final shape: (10000, 35)
Unique products: 150
Date range: 2023-01-01 to 2025-12-31
Average units sold: 45.23

============================================================
STEP 2: Training and Evaluating Models
============================================================
Training Ridge Regression...
  MAE: 12.45
Training Random Forest...
  MAE: 8.32
Training HistGradientBoosting...
  MAE: 7.89
Training LightGBM...
  MAE: 7.45

Model Comparison:
model                      mae   rmse   medae     r2
LightGBM                  7.45  15.23   6.12  0.823
HistGradientBoosting      7.89  15.67   6.45  0.815
Random Forest             8.32  16.01   6.78  0.801
Ridge Regression         12.45  21.34  10.23  0.654
Naive Lag-1 Baseline     18.76  28.45  15.12  0.421

============================================================
STEP 3: Finalizing Best Model
============================================================
Best model: LightGBM
Test Metrics:
{
  "mae": 7.52,
  "rmse": 15.89,
  "medae": 6.34,
  "r2": 0.818
}

Model saved to: models/best_model.pkl
Metadata saved to: models/metadata.json

============================================================
STEP 4: Computing Feature Importance
============================================================
Top 15 features:
feature                    importance
lag_1                        0.0456
rolling_mean_7               0.0389
product_avg_demand           0.0345
price_ratio                  0.0312
...

✅ TRAINING COMPLETE
```

## 🎯 Use Cases

1. **Demand Forecasting** — Predict daily product demand for inventory planning
2. **Price Optimization** — Find optimal prices that maximize revenue
3. **What-if Analysis** — Simulate demand under different conditions
4. **Feature Analysis** — Understand which factors drive demand

## ⚙️ Troubleshooting

### Dataset not found
- Ensure your CSV file is in `data/online_retail_cleaned.csv`
- Check that column names match expected patterns

### Model not found in Streamlit
- Run `python main.py` first to train and save the model
- Verify `models/best_model.pkl` exists

### Out of memory
- Reduce `TOP_N_PRODUCTS` in `preprocessing.py`
- Increase `MIN_UNITS_SOLD` to filter more rows

### Streamlit command not found
- Reinstall: `pip install streamlit`
- Or use: `python -m streamlit run app.py`

## 📚 Dependencies

See `requirements.txt` for exact versions. Core dependencies:
- Python 3.10+
- pandas >= 1.5.0
- scikit-learn >= 1.3.0
- streamlit >= 1.30.0
- LightGBM >= 4.0.0 (optional but recommended)

## 📄 License

This project is provided as-is for educational and commercial use.

## 📧 Support

For issues or questions, review the code comments or check the docstrings in each module.

---

**Happy forecasting! 🚀**

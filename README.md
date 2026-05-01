# 🏠 HouseIQ — House Price Prediction ML Pipeline v2.1

> XGBoost · LightGBM · SHAP · FastAPI · HTML Dashboard

---

## Project Structure

```
house_price_project/
├── main.py                   ← Pipeline entry point (run this first)
├── requirements.txt
├── index.html                ← Frontend dashboard (open in browser)
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py ← DataPreprocessor + DataValidator
│   ├── model_training.py     ← ModelTrainer (Ridge/RF/XGBoost/LightGBM + SHAP)
│   └── visualization.py      ← EDA, model comparison, residuals, SHAP charts
│
├── serving/
│   └── app.py                ← FastAPI inference server
│
├── data/                     ← Auto-created: houses.parquet / houses.csv
├── models/                   ← Auto-created: transformer.joblib, best_model.joblib, meta.json
├── images/                   ← Auto-created: EDA + model plots
└── outputs/                  ← Auto-created: sample_predictions.csv, summary.json
```

---

## How to Run

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Train the pipeline

```bash
python main.py
```

This will:
- Generate a synthetic housing dataset (2,000 rows) if no data exists
- Validate, clean, and feature-engineer the data
- Train Ridge, Random Forest, XGBoost, and LightGBM models
- Run 5-fold CV and pick the best model by R²
- Compute SHAP feature importances
- Save all artefacts to `models/` and plots to `images/`
- Run demo predictions (Starter / Family / Luxury)

### Step 3 — Start the API

```bash
uvicorn serving.app:app --reload --port 8000
```

Test it:
```bash
curl http://localhost:8000/health
```

### Step 4 — Open the dashboard

Just open `index.html` in any browser. It will automatically call the API. If the API is offline, it falls back to a local linear estimator so you can still see the UI.

---

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/health` | Server health + loaded model |
| GET | `/models` | All model metrics |
| POST | `/predict` | Predict price for a house |
| POST | `/explain` | SHAP global drivers + sensitivity |
| POST | `/whatif` | Compare base vs scenario |

### Example: /predict

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "LotArea": 9000, "OverallQual": 7, "OverallCond": 5,
    "YearBuilt": 2005, "YearRemodAdd": 2012,
    "TotalBsmtSF": 950, "FirstFlrSF": 1100, "SecondFlrSF": 600,
    "GrLivArea": 1700, "FullBath": 2, "HalfBath": 1,
    "TotRmsAbvGrd": 7, "Fireplaces": 1, "GarageCars": 2, "GarageArea": 480,
    "Neighborhood": "NridgHt", "KitchenQual": "Gd"
  }'
```

Response:
```json
{
  "predicted_price": 234500.00,
  "model_used": "XGBoost",
  "latency_ms": 4.2,
  "confidence_interval": { "low": 211050.00, "high": 257950.00 }
}
```

### Example: /whatif

```bash
curl -X POST http://localhost:8000/whatif \
  -H "Content-Type: application/json" \
  -d '{
    "house": { "LotArea": 9000, "OverallQual": 7, "GrLivArea": 1700 },
    "scenario": { "OverallQual": 9, "KitchenQual": "Ex" }
  }'
```

---

## Key Improvements vs v1

| Area | v1 | v2.1 |
|------|----|------|
| Logging | bare `print()` | `logging` module with timestamps |
| Type hints | partial | Full `from __future__ import annotations` |
| Data validation | none | `DataValidator` with schema + range checks |
| YearRemodAdd < YearBuilt | silent bug | auto-corrected + `model_validator` in API |
| MAPE | divides by zero risk | guarded with `y_true > 0` mask |
| ModelTrainer results | plain dict | typed `ModelMetrics` dataclass |
| FastAPI startup | deprecated `@on_event` | `lifespan` context manager |
| `/whatif` body | `dict` (broken in FastAPI) | proper `WhatIfRequest` Pydantic model |
| Sensitivity bumps | always +10% | discrete +1 for counts, +10% for continuous |
| Dashboard | purple gradient aesthetic | blueprint/architectural theme, Space Mono font |
| Residual analysis | basic | Shapiro-Wilk normality test printed |

---

## Extending with Real Data

Replace the synthetic dataset by dropping your own `data/houses.csv` before running `main.py`. The expected columns match the Kaggle Ames Housing dataset. The `DataValidator` will warn you of any schema mismatches.

---

## Bring Your Own Real Estate Data

If you have your own CSV:
1. Ensure it has at least the columns listed in `data_preprocessing.py → NUMERICAL_FEATURES + CATEGORICAL_FEATURES + SalePrice`
2. Place it at `data/houses.csv`
3. Run `python main.py` — it will load your file automatically
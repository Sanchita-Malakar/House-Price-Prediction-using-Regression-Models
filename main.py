"""
🏠 House Price Prediction — Production ML Pipeline v2
Entry point: python main.py
"""

import json
import logging
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from src.data_preprocessing import DataPreprocessor
from src.model_training import ModelTrainer
from src.visualization import Visualizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║  🏠  HOUSE PRICE PREDICTION  ·  Production ML Pipeline v2       ║
║  XGBoost · LightGBM · SHAP · FastAPI · HTML Dashboard           ║
╚══════════════════════════════════════════════════════════════════╝"""

DEMO_HOUSES = {
    "Starter": {
        "LotArea": 6000, "OverallQual": 5, "OverallCond": 5,
        "YearBuilt": 1985, "YearRemodAdd": 2000, "TotalBsmtSF": 600,
        "FirstFlrSF": 900, "SecondFlrSF": 0, "GrLivArea": 1100,
        "FullBath": 1, "HalfBath": 0, "TotRmsAbvGrd": 5,
        "Fireplaces": 0, "GarageCars": 1.0, "GarageArea": 200,
    },
    "Family": {
        "LotArea": 10_000, "OverallQual": 7, "OverallCond": 6,
        "YearBuilt": 2005, "YearRemodAdd": 2010, "TotalBsmtSF": 1000,
        "FirstFlrSF": 1200, "SecondFlrSF": 800, "GrLivArea": 2000,
        "FullBath": 2, "HalfBath": 1, "TotRmsAbvGrd": 8,
        "Fireplaces": 1, "GarageCars": 2.0, "GarageArea": 440,
    },
    "Luxury": {
        "LotArea": 18_000, "OverallQual": 10, "OverallCond": 8,
        "YearBuilt": 2018, "YearRemodAdd": 2020, "TotalBsmtSF": 2000,
        "FirstFlrSF": 2200, "SecondFlrSF": 1500, "GrLivArea": 3700,
        "FullBath": 4, "HalfBath": 1, "TotRmsAbvGrd": 12,
        "Fireplaces": 3, "GarageCars": 3.0, "GarageArea": 800,
    },
}

DEFAULT_CATEGORICALS = {
    "MSZoning": "RL", "Neighborhood": "NAmes", "BldgType": "1Fam",
    "HouseStyle": "2Story", "Exterior1st": "VinylSd",
    "KitchenQual": "TA", "ExterQual": "TA", "Foundation": "PConc",
    "CentralAir": "Y", "PavedDrive": "Y", "HeatingQC": "Ex",
}

CURRENT_YEAR = 2025


def _predict_demo(label: str, feats: dict, prep: DataPreprocessor, trainer: ModelTrainer) -> float:
    df = pd.DataFrame([{**feats, **DEFAULT_CATEGORICALS}])
    df["Age"]             = CURRENT_YEAR - df["YearBuilt"]
    df["RemodAge"]        = CURRENT_YEAR - df["YearRemodAdd"]
    df["BathsTotal"]      = df["FullBath"] + 0.5 * df["HalfBath"]
    df["RoomsPerArea"]    = df["TotRmsAbvGrd"] / df["GrLivArea"]
    df["GarageQualScore"] = df["GarageCars"] * (df["GarageArea"] / 200)
    X_t   = prep.transformer.transform(df)
    price = float(np.expm1(trainer.best_model.predict(X_t)[0]))
    return price


def main() -> None:
    print(BANNER)
    for d in ("data", "models", "images", "outputs"):
        os.makedirs(d, exist_ok=True)

    # ── 1. Preprocessing ─────────────────────────────────────────────────────
    log.info("PHASE 1 — Data Preprocessing")
    prep = DataPreprocessor()
    X_train, X_test, y_train, y_test, X_train_raw, X_test_raw = prep.preprocess_pipeline()

    # ── 2. Training ──────────────────────────────────────────────────────────
    log.info("PHASE 2 — Model Training & Evaluation")
    trainer = ModelTrainer()
    results = trainer.train_models(X_train, X_test, y_train, y_test)

    print("\n📋 Results Summary:")
    print(trainer.results_dataframe().to_string())
    trainer.print_feature_importance(prep.feature_names_out)

    # ── 3. SHAP ──────────────────────────────────────────────────────────────
    log.info("PHASE 3 — SHAP Explanations")
    tree_order = ["XGBoost", "LightGBM", "Random Forest"]
    shap_target = trainer.best_model_name

    if shap_target not in tree_order:
        shap_target = next((m for m in tree_order if m in trainer.models), None)
        if shap_target:
            log.info("Best model is Ridge — computing SHAP on %s instead", shap_target)
            orig = trainer.best_model
            trainer.best_model = trainer.models[shap_target]
            trainer.compute_shap(X_test, prep.feature_names_out)
            trainer.best_model = orig
        else:
            log.warning("No tree model available for SHAP")
    else:
        trainer.compute_shap(X_test, prep.feature_names_out)

    # ── 4. Visualizations ────────────────────────────────────────────────────
    log.info("PHASE 4 — Visualizations")
    raw_df = prep.load_data()
    raw_df = prep.clean_data(raw_df)
    raw_df = prep.add_features(raw_df)

    Visualizer.create_eda_plots(raw_df)
    Visualizer.plot_model_comparison(results)

    y_pred_log = trainer.best_model.predict(X_test)
    y_pred     = np.expm1(y_pred_log)
    y_true     = np.expm1(y_test)
    Visualizer.plot_residuals(y_true, y_pred, trainer.best_model_name)

    shap_summary = trainer.get_shap_summary()
    if shap_summary:
        Visualizer.plot_shap_bar(shap_summary)

    # ── 5. Save ──────────────────────────────────────────────────────────────
    log.info("PHASE 5 — Saving Artefacts")
    trainer.save(prep)

    # ── 6. Demo Predictions ──────────────────────────────────────────────────
    log.info("PHASE 6 — Demo Predictions")
    rows = []
    for label, feats in DEMO_HOUSES.items():
        price = _predict_demo(label, feats, prep, trainer)
        rows.append({"Type": label, **feats, "Predicted_Price": round(price, 2)})
        log.info("  %10s: $%.0f", label, price)

    pd.DataFrame(rows).to_csv("outputs/sample_predictions.csv", index=False)

    summary = {
        "timestamp":    datetime.now().isoformat(),
        "best_model":   trainer.best_model_name,
        "results":      results,
        "shap_summary": shap_summary,
    }
    with open("outputs/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 62)
    print("🎉  PIPELINE COMPLETE")
    print("   models/          ← trained artefacts + meta.json")
    print("   images/          ← EDA + model plots")
    print("   outputs/         ← predictions CSV + summary JSON")
    print()
    print("   To start the API:")
    print("   uvicorn serving.app:app --reload --port 8000")
    print()
    print("   Then open index.html in your browser.")
    print("=" * 62)


if __name__ == "__main__":
    main()
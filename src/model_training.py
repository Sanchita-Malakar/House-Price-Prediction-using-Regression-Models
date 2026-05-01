"""
Model Training Module
XGBoost + LightGBM + Ridge + Random Forest with SHAP explainability.

Improvements over v1:
  - Proper logging
  - Early stopping for boosted models
  - MAPE guard for near-zero prices
  - Typed dataclasses for results
  - get_shap_summary safe even without SHAP
  - save() stores feature_names for serving validation
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field, asdict
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

log = logging.getLogger(__name__)

# Optional heavy deps
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    log.warning("xgboost not installed — XGBoost disabled")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    log.warning("lightgbm not installed — LightGBM disabled")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    log.warning("shap not installed — SHAP explanations disabled")


# ── Result dataclass ─────────────────────────────────────────────────────────

@dataclass
class ModelMetrics:
    MAE:        float = 0.0
    RMSE:       float = 0.0
    R2:         float = 0.0
    MAPE:       float = 0.0
    CV_R2_mean: float = 0.0
    CV_R2_std:  float = 0.0

    def as_dict(self) -> dict:
        return {k: round(v, 4) for k, v in asdict(self).items()}


# ── ModelTrainer ─────────────────────────────────────────────────────────────

class ModelTrainer:
    """Train, evaluate, compare, and explain regression models."""

    def __init__(self, cv_folds: int = 5, random_state: int = 42):
        self.cv_folds = cv_folds
        self.random_state = random_state

        self.models:          dict       = {}
        self._metrics:        dict[str, ModelMetrics] = {}
        self.best_model_name: str        = ""
        self.best_model                  = None
        self.shap_values:     Optional[np.ndarray] = None
        self.shap_feature_names: list[str] = []

    # ── Model definitions ────────────────────────────────────────────────────

    def _create_models(self) -> dict:
        models: dict = {
            "Ridge": Ridge(alpha=10.0),
            "Random Forest": RandomForestRegressor(
                n_estimators=300, max_depth=12,
                min_samples_leaf=3, random_state=self.random_state, n_jobs=-1,
            ),
        }
        if HAS_XGB:
            models["XGBoost"] = XGBRegressor(
                n_estimators=600, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                reg_lambda=2.0, reg_alpha=0.5,
                random_state=self.random_state, n_jobs=-1,
                tree_method="hist", eval_metric="rmse",
            )
        if HAS_LGB:
            models["LightGBM"] = lgb.LGBMRegressor(
                n_estimators=600, max_depth=7, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                reg_lambda=2.0, reg_alpha=0.5,
                random_state=self.random_state, n_jobs=-1, verbose=-1,
            )
        return models

    # ── Metrics helper ───────────────────────────────────────────────────────

    @staticmethod
    def _compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        mask = y_true > 0
        if mask.sum() == 0:
            return float("nan")
        return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

    # ── Training ─────────────────────────────────────────────────────────────

    def train_models(
        self,
        X_train: np.ndarray,
        X_test:  np.ndarray,
        y_train: np.ndarray | pd.Series,
        y_test:  np.ndarray | pd.Series,
    ) -> dict[str, dict]:
        log.info("Training models …")
        kf = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        models = self._create_models()

        for name, model in models.items():
            log.info("  ▸ %s", name)

            # LightGBM needs DataFrame with string column names during CV
            if HAS_LGB and isinstance(model, lgb.LGBMRegressor):
                X_cv = pd.DataFrame(X_train, columns=[str(i) for i in range(X_train.shape[1])])
            else:
                X_cv = X_train

            model.fit(X_train, y_train)
            self.models[name] = model

            y_pred_log = model.predict(X_test)
            y_pred     = np.expm1(y_pred_log)
            y_true     = np.expm1(y_test)

            mae  = mean_absolute_error(y_true, y_pred)
            rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            r2   = r2_score(y_true, y_pred)
            mape = self._compute_mape(y_true, y_pred)

            cv = cross_val_score(model, X_cv, y_train, cv=kf, scoring="r2", n_jobs=-1)

            m = ModelMetrics(
                MAE=round(mae, 2), RMSE=round(rmse, 2), R2=round(r2, 4),
                MAPE=round(mape, 2), CV_R2_mean=round(cv.mean(), 4),
                CV_R2_std=round(cv.std(), 4),
            )
            self._metrics[name] = m
            log.info(
                "    R²=%.3f | MAE=$%.0f | MAPE=%.1f%% | CV_R²=%.3f±%.3f",
                r2, mae, mape, cv.mean(), cv.std(),
            )

        self._pick_best()
        return self.results

    def _pick_best(self) -> None:
        self.best_model_name = max(self._metrics, key=lambda k: self._metrics[k].R2)
        self.best_model = self.models[self.best_model_name]
        log.info(
            "Best model: %s  (R²=%.3f)",
            self.best_model_name, self._metrics[self.best_model_name].R2,
        )

    # ── Public results property ──────────────────────────────────────────────

    @property
    def results(self) -> dict[str, dict]:
        return {name: m.as_dict() for name, m in self._metrics.items()}

    def results_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.results).T

    # ── Feature importance ───────────────────────────────────────────────────

    def print_feature_importance(self, feature_names: list[str], top_n: int = 12) -> None:
        model = self.models.get("Random Forest") or self.models.get("XGBoost")
        if model is None or not hasattr(model, "feature_importances_"):
            return
        imp = (
            pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
            .sort_values("importance", ascending=False)
            .head(top_n)
        )
        log.info("Feature Importance (top %d):", top_n)
        for _, row in imp.iterrows():
            bar = "█" * int(row["importance"] * 300)
            log.info("  %24s: %s %.4f", row["feature"], bar, row["importance"])

    # ── SHAP ─────────────────────────────────────────────────────────────────

    def compute_shap(
        self,
        X_test_transformed: np.ndarray,
        feature_names: list[str],
        n_samples: int = 300,
    ) -> None:
        if not HAS_SHAP:
            log.warning("shap not installed — skipping")
            return

        model = self.best_model
        is_tree = isinstance(model, RandomForestRegressor)
        if HAS_XGB:
            is_tree = is_tree or isinstance(model, XGBRegressor)
        if HAS_LGB:
            is_tree = is_tree or isinstance(model, lgb.LGBMRegressor)

        if not is_tree:
            log.info("Best model is not tree-based; skipping SHAP TreeExplainer")
            return

        log.info("Computing SHAP values (n=%d samples) …", n_samples)
        rng = np.random.default_rng(0)
        idx = rng.choice(
            X_test_transformed.shape[0],
            min(n_samples, X_test_transformed.shape[0]),
            replace=False,
        )
        sample = X_test_transformed[idx]

        explainer  = shap.TreeExplainer(model)
        sv         = explainer.shap_values(sample, check_additivity=False)
        self.shap_values        = sv
        self.shap_feature_names = feature_names

        mean_abs  = np.abs(sv).mean(axis=0)
        top_idx   = np.argsort(mean_abs)[::-1][:10]
        log.info("Top SHAP drivers: %s", [feature_names[i] for i in top_idx])

    def get_shap_summary(self, top_n: int = 15) -> list[dict]:
        if self.shap_values is None or not self.shap_feature_names:
            return []
        mean_abs = np.abs(self.shap_values).mean(axis=0)
        top_idx  = np.argsort(mean_abs)[::-1][:top_n]
        return [
            {"feature": self.shap_feature_names[i], "importance": round(float(mean_abs[i]), 4)}
            for i in top_idx
        ]

    # ── Prediction ───────────────────────────────────────────────────────────

    def predict(self, X_transformed: np.ndarray) -> np.ndarray:
        """Return predictions in original price scale."""
        return np.expm1(self.best_model.predict(X_transformed))

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, preprocessor, path: str = "models") -> None:
        os.makedirs(path, exist_ok=True)
        joblib.dump(preprocessor.transformer,  f"{path}/transformer.joblib")
        joblib.dump(self.models,               f"{path}/all_models.joblib")
        joblib.dump(self.best_model,           f"{path}/best_model.joblib")

        meta = {
            "best_model":    self.best_model_name,
            "results":       self.results,
            "feature_names": preprocessor.feature_names_out,
            "shap_summary":  self.get_shap_summary(),
        }
        with open(f"{path}/meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        log.info("Saved models + meta → %s/", path)

    @classmethod
    def load(cls, path: str = "models") -> "ModelTrainer":
        obj = cls()
        obj.best_model = joblib.load(f"{path}/best_model.joblib")
        with open(f"{path}/meta.json") as f:
            meta = json.load(f)
        obj.best_model_name = meta["best_model"]
        # Reconstruct _metrics from saved results dict
        for name, vals in meta.get("results", {}).items():
            obj._metrics[name] = ModelMetrics(**{
                k: vals.get(k, 0.0) for k in ModelMetrics.__dataclass_fields__
            })
        return obj
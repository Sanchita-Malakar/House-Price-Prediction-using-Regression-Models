"""
Visualization Module — EDA, model comparison, residuals, SHAP.

Improvements over v1:
  - All functions return Path to saved file
  - figure.savefig always uses facecolor="white" for clean exports
  - Log-scale price axis option
  - Residual normality test printed
  - No global plt.style side-effects (uses context manager)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

log = logging.getLogger(__name__)
os.makedirs("images", exist_ok=True)

_STYLE   = "seaborn-v0_8-whitegrid"
_PALETTE = "deep"


class Visualizer:

    # ── EDA ──────────────────────────────────────────────────────────────────

    @staticmethod
    def create_eda_plots(df: pd.DataFrame) -> Path:
        log.info("Creating EDA plots …")
        with plt.style.context(_STYLE):
            sns.set_palette(_PALETTE)
            fig = plt.figure(figsize=(22, 16))
            fig.suptitle("House Price EDA", fontsize=22, fontweight="bold", y=0.97)
            gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.38, wspace=0.35)

            # 1. Price distribution
            ax = fig.add_subplot(gs[0, 0])
            sns.histplot(df["SalePrice"], bins=35, kde=True, color="#4C72B0", ax=ax)
            ax.axvline(df["SalePrice"].mean(), color="crimson", linestyle="--", label=f"Mean ${df['SalePrice'].mean():,.0f}")
            ax.set_title("Sale Price Distribution", fontweight="bold")
            ax.set_xlabel("Price ($)")
            ax.legend(fontsize=8)

            # 2. Log-price distribution
            ax = fig.add_subplot(gs[0, 1])
            log_price = np.log1p(df["SalePrice"])
            sns.histplot(log_price, bins=35, kde=True, color="#DD8452", ax=ax)
            _, p_value = stats.normaltest(log_price)
            ax.set_title(f"log(1+Price) — normality p={p_value:.3f}", fontweight="bold")
            ax.set_xlabel("log(1+Price)")

            # 3. GrLivArea vs Price
            ax = fig.add_subplot(gs[0, 2])
            sc = ax.scatter(df["GrLivArea"], df["SalePrice"],
                            c=df["OverallQual"], cmap="viridis", alpha=0.5, s=10)
            plt.colorbar(sc, ax=ax, label="OverallQual")
            ax.set_title("Living Area vs Price", fontweight="bold")
            ax.set_xlabel("GrLivArea (sqft)")
            ax.set_ylabel("Price ($)")

            # 4. OverallQual boxplot
            ax = fig.add_subplot(gs[1, 0])
            sns.boxplot(data=df, x="OverallQual", y="SalePrice", ax=ax,
                        hue="OverallQual", palette="YlOrRd", legend=False)
            ax.set_title("Quality vs Price", fontweight="bold")
            ax.set_xlabel("Overall Quality (1–10)")

            # 5. Correlation heatmap
            ax = fig.add_subplot(gs[1, 1])
            num_cols = ["SalePrice", "GrLivArea", "TotalBsmtSF", "OverallQual",
                        "GarageArea", "YearBuilt", "FullBath", "LotArea"]
            avail = [c for c in num_cols if c in df.columns]
            corr  = df[avail].corr()
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                        center=0, square=True, ax=ax, linewidths=0.5,
                        annot_kws={"size": 7})
            ax.set_title("Correlation Matrix", fontweight="bold")

            # 6. Neighborhood median price
            ax = fig.add_subplot(gs[1, 2])
            if "Neighborhood" in df.columns:
                order = (
                    df.groupby("Neighborhood")["SalePrice"]
                    .median()
                    .sort_values(ascending=False)
                    .index[:10]
                )
                sub = df[df["Neighborhood"].isin(order)]
                sns.boxplot(data=sub, x="Neighborhood", y="SalePrice", order=order,
                            ax=ax, hue="Neighborhood", palette="Set2", legend=False)
                ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8)
            ax.set_title("Top-10 Neighborhoods", fontweight="bold")

            # 7. YearBuilt vs Price
            ax = fig.add_subplot(gs[2, 0])
            ax.scatter(df["YearBuilt"], df["SalePrice"], alpha=0.3, s=8, color="#2ca02c")
            ax.set_title("Year Built vs Price", fontweight="bold")
            ax.set_xlabel("Year Built")
            ax.set_ylabel("Price ($)")

            # 8. Garage capacity boxplot
            ax = fig.add_subplot(gs[2, 1])
            if "GarageCars" in df.columns:
                sns.boxplot(data=df, x="GarageCars", y="SalePrice", ax=ax,
                            hue="GarageCars", palette="Blues", legend=False)
            ax.set_title("Garage Capacity vs Price", fontweight="bold")

            # 9. BathsTotal vs Price
            ax = fig.add_subplot(gs[2, 2])
            if "BathsTotal" in df.columns:
                ax.scatter(df["BathsTotal"], df["SalePrice"], alpha=0.3, s=8, color="#9467bd")
            ax.set_title("Total Baths vs Price", fontweight="bold")

            out = Path("images/eda_complete.png")
            plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
            plt.close()
            log.info("Saved %s", out)
            return out

    # ── Model comparison ─────────────────────────────────────────────────────

    @staticmethod
    def plot_model_comparison(results: Dict[str, Any]) -> Path:
        log.info("Creating model comparison chart …")
        with plt.style.context(_STYLE):
            df      = pd.DataFrame(results).T
            metrics = [m for m in ["R2", "MAE", "RMSE", "MAPE"] if m in df.columns]

            fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5))
            if len(metrics) == 1:
                axes = [axes]
            fig.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold")

            colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
            for i, metric in enumerate(metrics):
                vals = df[metric].astype(float)
                bars = axes[i].bar(df.index, vals, color=colors[: len(df)])
                axes[i].set_title(metric, fontweight="bold")
                axes[i].tick_params(axis="x", rotation=30)
                for bar, v in zip(bars, vals):
                    fmt = f"{v:.3f}" if metric in ("R2", "CV_R2_mean") else f"{v:,.0f}"
                    axes[i].text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() * 1.01,
                        fmt, ha="center", va="bottom", fontsize=9,
                    )

            plt.tight_layout()
            out = Path("images/model_comparison.png")
            plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
            plt.close()
            log.info("Saved %s", out)
            return out

    # ── Residuals ────────────────────────────────────────────────────────────

    @staticmethod
    def plot_residuals(
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray,
        model_name: str,
    ) -> Path:
        log.info("Creating residuals plot …")
        residuals = np.array(y_true) - np.array(y_pred)

        # Normality test
        _, p_norm = stats.shapiro(residuals[:min(len(residuals), 5000)])
        log.info("Residual Shapiro-Wilk p=%.4f (>0.05 → approximately normal)", p_norm)

        with plt.style.context(_STYLE):
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            fig.suptitle(
                f"Residual Analysis — {model_name}  (Shapiro p={p_norm:.4f})",
                fontsize=14, fontweight="bold",
            )

            mn = min(float(np.min(y_true)), float(np.min(y_pred)))
            mx = max(float(np.max(y_true)), float(np.max(y_pred)))

            # Actual vs Predicted
            axes[0].scatter(y_true, y_pred, alpha=0.4, s=10, color="#4C72B0")
            axes[0].plot([mn, mx], [mn, mx], "r--", lw=2, label="Perfect")
            axes[0].set_xlabel("Actual Price")
            axes[0].set_ylabel("Predicted Price")
            axes[0].set_title("Actual vs Predicted")
            axes[0].legend()

            # Residuals vs Predicted
            axes[1].scatter(y_pred, residuals, alpha=0.4, s=10, color="#DD8452")
            axes[1].axhline(0, color="crimson", linestyle="--")
            axes[1].set_xlabel("Predicted Price")
            axes[1].set_ylabel("Residual ($)")
            axes[1].set_title(f"Residuals vs Predicted  (mean={residuals.mean():+,.0f})")

            # Distribution
            sns.histplot(residuals, bins=40, kde=True, color="#55A868", ax=axes[2])
            axes[2].axvline(0, color="crimson", linestyle="--")
            axes[2].set_title("Residual Distribution")
            axes[2].set_xlabel("Residual ($)")

            plt.tight_layout()
            out = Path("images/residuals.png")
            plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
            plt.close()
            log.info("Saved %s", out)
            return out

    # ── SHAP bar ─────────────────────────────────────────────────────────────

    @staticmethod
    def plot_shap_bar(shap_summary: List[dict], top_n: int = 12) -> Path | None:
        if not shap_summary:
            log.warning("Empty SHAP summary — skipping plot")
            return None
        log.info("Creating SHAP importance chart …")
        df = pd.DataFrame(shap_summary).head(top_n)
        with plt.style.context(_STYLE):
            fig, ax = plt.subplots(figsize=(10, 6))
            colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(df)))[::-1]
            bars   = ax.barh(df["feature"][::-1], df["importance"][::-1], color=colors)
            ax.set_xlabel("Mean |SHAP value|")
            ax.set_title("Feature Importance (SHAP)", fontsize=14, fontweight="bold")
            for bar, v in zip(bars, df["importance"][::-1]):
                ax.text(
                    bar.get_width() + 0.001,
                    bar.get_y() + bar.get_height() / 2,
                    f"{v:.4f}", va="center", fontsize=9,
                )
            plt.tight_layout()
            out = Path("images/shap_importance.png")
            plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
            plt.close()
            log.info("Saved %s", out)
            return out
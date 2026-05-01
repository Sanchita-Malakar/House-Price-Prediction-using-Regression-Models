"""
Data Preprocessing Module
Handles data ingestion, cleaning, feature engineering, and sklearn pipeline construction.

Improvements over v1:
  - Proper logging instead of bare prints
  - Full type hints
  - DataValidator for schema + range checks
  - Property-level transformer access
  - Reproducible synthetic data with configurable seed
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── Feature groups ──────────────────────────────────────────────────────────

NUMERICAL_FEATURES: list[str] = [
    "LotArea", "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd",
    "TotalBsmtSF", "FirstFlrSF", "SecondFlrSF", "GrLivArea",
    "FullBath", "HalfBath", "TotRmsAbvGrd", "Fireplaces",
    "GarageCars", "GarageArea",
    # Engineered
    "Age", "RemodAge", "BathsTotal", "RoomsPerArea", "GarageQualScore",
]

CATEGORICAL_FEATURES: list[str] = [
    "MSZoning", "Neighborhood", "BldgType", "HouseStyle",
    "Exterior1st", "KitchenQual", "ExterQual",
    "Foundation", "CentralAir", "PavedDrive", "HeatingQC",
]

CURRENT_YEAR = 2025

# Allowed ranges for validation (min, max)
NUMERICAL_RANGES: dict[str, tuple[float, float]] = {
    "LotArea":      (500,    215_000),
    "OverallQual":  (1,      10),
    "OverallCond":  (1,      9),
    "YearBuilt":    (1800,   CURRENT_YEAR),
    "YearRemodAdd": (1800,   CURRENT_YEAR),
    "TotalBsmtSF":  (0,      6_110),
    "GrLivArea":    (100,    5_642),
    "GarageArea":   (0,      1_488),
    "GarageCars":   (0,      4),
    "FullBath":     (0,      4),
}

ALLOWED_CATEGORICALS: dict[str, list[str]] = {
    "MSZoning":   ["RL", "RM", "FV", "RH", "C (all)"],
    "CentralAir": ["Y", "N"],
    "PavedDrive": ["Y", "P", "N"],
    "KitchenQual":["Ex", "Gd", "TA", "Fa", "Po"],
    "ExterQual":  ["Ex", "Gd", "TA", "Fa", "Po"],
    "HeatingQC":  ["Ex", "Gd", "TA", "Fa", "Po"],
}


# ── Data Validator ───────────────────────────────────────────────────────────

@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def __str__(self) -> str:
        lines = []
        for e in self.errors:
            lines.append(f"  ERROR   {e}")
        for w in self.warnings:
            lines.append(f"  WARN    {w}")
        return "\n".join(lines) if lines else "  All checks passed ✓"


def validate_dataframe(df: pd.DataFrame) -> ValidationReport:
    """Check schema, ranges, and obvious data quality issues."""
    report = ValidationReport()

    # Missing columns
    required = set(NUMERICAL_FEATURES[:15]) | set(CATEGORICAL_FEATURES)  # raw cols only
    missing_cols = required - set(df.columns)
    if missing_cols:
        report.errors.append(f"Missing columns: {missing_cols}")

    # Numeric range checks
    for col, (lo, hi) in NUMERICAL_RANGES.items():
        if col not in df.columns:
            continue
        out = df[(df[col] < lo) | (df[col] > hi)]
        if len(out):
            report.warnings.append(
                f"{col}: {len(out)} rows outside [{lo}, {hi}] "
                f"(min={df[col].min():.0f}, max={df[col].max():.0f})"
            )

    # YearRemodAdd < YearBuilt
    if {"YearBuilt", "YearRemodAdd"}.issubset(df.columns):
        bad = df[df["YearRemodAdd"] < df["YearBuilt"]]
        if len(bad):
            report.warnings.append(f"YearRemodAdd < YearBuilt in {len(bad)} rows — will be clipped")

    # Categorical values
    for col, allowed in ALLOWED_CATEGORICALS.items():
        if col not in df.columns:
            continue
        unknown = set(df[col].dropna().unique()) - set(allowed)
        if unknown:
            report.warnings.append(f"{col}: unexpected values {unknown}")

    # Duplicate rows
    n_dup = df.duplicated().sum()
    if n_dup:
        report.warnings.append(f"{n_dup} duplicate rows found")

    return report


# ── DataPreprocessor ─────────────────────────────────────────────────────────

class DataPreprocessor:
    """End-to-end preprocessing: ingest → validate → clean → engineer → split → transform."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.transformer: ColumnTransformer | None = None
        self.feature_names_out: list[str] = []

    # ── Synthetic data ───────────────────────────────────────────────────────

    def create_synthetic_dataset(self, n_samples: int = 2000) -> pd.DataFrame:
        """Generate a realistic synthetic housing dataset and persist it."""
        log.info("Generating synthetic dataset (n=%d) …", n_samples)
        rng = np.random.default_rng(self.random_state)

        neighborhoods = ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst",
                         "NridgHt", "Gilbert", "SawyerW", "NWAmes", "Sawyer"]
        neigh_premium = {n: rng.uniform(0.8, 1.4) for n in neighborhoods}

        mszoning    = rng.choice(["RL","RM","FV","RH"], n_samples, p=[0.70,0.15,0.10,0.05])
        neighborhood = rng.choice(neighborhoods, n_samples)
        bldgtype    = rng.choice(["1Fam","2fmCon","Duplex","TwnhsE"], n_samples, p=[0.70,0.10,0.10,0.10])
        housestyle  = rng.choice(["1Story","2Story","1.5Fin","SLvl"], n_samples, p=[0.40,0.35,0.15,0.10])
        exterior    = rng.choice(["VinylSd","HdBoard","MetalSd","Wd Sdng","Plywood"], n_samples)
        kitchen_qual = rng.choice(["Ex","Gd","TA","Fa"], n_samples, p=[0.15,0.35,0.40,0.10])
        exter_qual  = rng.choice(["Ex","Gd","TA","Fa"], n_samples, p=[0.10,0.35,0.45,0.10])
        foundation  = rng.choice(["PConc","CBlock","BrkTil","Slab"], n_samples, p=[0.50,0.35,0.10,0.05])
        central_air = rng.choice(["Y","N"], n_samples, p=[0.93,0.07])
        paved_drive = rng.choice(["Y","P","N"], n_samples, p=[0.85,0.07,0.08])
        heating_qc  = rng.choice(["Ex","Gd","TA","Fa"], n_samples, p=[0.50,0.30,0.15,0.05])

        year_built = rng.integers(1950, 2020, n_samples)
        year_remod = np.clip(year_built + rng.integers(0, 30, n_samples), year_built, 2023)
        lot_area   = rng.lognormal(np.log(9000), 0.5, n_samples).clip(1500, 50_000)
        gr_liv     = rng.normal(1500, 450, n_samples).clip(600, 4000)
        first_flr  = gr_liv * rng.uniform(0.5, 1.0, n_samples)
        second_flr = np.maximum(0, gr_liv - first_flr)
        total_bsmt = rng.normal(900, 350, n_samples).clip(0, 3000)
        full_bath  = rng.choice([1,2,3], n_samples, p=[0.30,0.55,0.15])
        half_bath  = rng.choice([0,1,2], n_samples, p=[0.40,0.50,0.10])
        tot_rms    = full_bath * 2 + rng.integers(3, 7, n_samples)
        fireplaces = rng.choice([0,1,2], n_samples, p=[0.40,0.45,0.15])
        garage_cars = rng.choice([0,1,2,3], n_samples, p=[0.05,0.30,0.55,0.10])
        garage_area = garage_cars * rng.normal(230, 40, n_samples)
        overall_qual = rng.integers(3, 11, n_samples)
        overall_cond = rng.integers(3, 10, n_samples)

        qual_map = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
        kq  = np.vectorize(qual_map.get)(kitchen_qual, 3)
        eq  = np.vectorize(qual_map.get)(exter_qual, 3)
        hq  = np.vectorize(qual_map.get)(heating_qc, 3)
        ca  = (central_air == "Y").astype(float)
        pd_ = (paved_drive == "Y").astype(float)
        np_ = np.array([neigh_premium[n] for n in neighborhood])

        price = (
            gr_liv * rng.normal(110, 10, n_samples)
            + total_bsmt * 25
            + lot_area * 1.5
            + overall_qual * 8_000
            + kq * 6_000
            + eq * 4_000
            + hq * 2_000
            + fireplaces * 5_000
            + garage_cars * 8_000
            + ca * 12_000
            + pd_ * 4_000
            + (CURRENT_YEAR - year_built) * (-600)
            + (CURRENT_YEAR - year_remod) * (-300)
            + rng.normal(0, 18_000, n_samples)
        ) * np_
        price = np.maximum(price, 50_000)

        df = pd.DataFrame({
            "LotArea": lot_area, "OverallQual": overall_qual, "OverallCond": overall_cond,
            "YearBuilt": year_built, "YearRemodAdd": year_remod,
            "TotalBsmtSF": total_bsmt, "FirstFlrSF": first_flr, "SecondFlrSF": second_flr,
            "GrLivArea": gr_liv, "FullBath": full_bath, "HalfBath": half_bath,
            "TotRmsAbvGrd": tot_rms, "Fireplaces": fireplaces,
            "GarageCars": garage_cars.astype(float), "GarageArea": garage_area,
            "MSZoning": mszoning, "Neighborhood": neighborhood, "BldgType": bldgtype,
            "HouseStyle": housestyle, "Exterior1st": exterior, "KitchenQual": kitchen_qual,
            "ExterQual": exter_qual, "Foundation": foundation, "CentralAir": central_air,
            "PavedDrive": paved_drive, "HeatingQC": heating_qc, "SalePrice": price,
        })

        os.makedirs("data", exist_ok=True)
        df.to_parquet("data/houses.parquet", index=False)
        df.to_csv("data/houses.csv", index=False)
        log.info(
            "Dataset created: %d rows | Price $%.0f – $%.0f",
            len(df), df["SalePrice"].min(), df["SalePrice"].max(),
        )
        return df

    # ── Ingestion ────────────────────────────────────────────────────────────

    def load_data(self) -> pd.DataFrame:
        for path in ["data/houses.parquet", "data/houses.csv"]:
            if os.path.exists(path):
                df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
                log.info("Loaded %d rows from %s", len(df), path)
                return df
        return self.create_synthetic_dataset()

    # ── Cleaning ─────────────────────────────────────────────────────────────

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        log.info("Cleaning …")
        n0 = len(df)

        # Fix impossible year remod
        if {"YearBuilt", "YearRemodAdd"}.issubset(df.columns):
            df["YearRemodAdd"] = df[["YearBuilt", "YearRemodAdd"]].max(axis=1)

        # Drop price outliers (z-score > 3.5)
        z = np.abs((df["SalePrice"] - df["SalePrice"].mean()) / df["SalePrice"].std())
        df = df[z < 3.5].copy()

        # Clip top-1% area extremes
        for col in ["GrLivArea", "LotArea"]:
            cap = df[col].quantile(0.99)
            df = df[df[col] < cap]

        df = df.reset_index(drop=True)
        log.info("Kept %d / %d rows (%.1f%%)", len(df), n0, 100 * len(df) / n0)
        return df

    # ── Feature engineering ──────────────────────────────────────────────────

    def add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["Age"]             = CURRENT_YEAR - df["YearBuilt"]
        df["RemodAge"]        = CURRENT_YEAR - df["YearRemodAdd"]
        df["BathsTotal"]      = df["FullBath"] + 0.5 * df["HalfBath"]
        df["RoomsPerArea"]    = df["TotRmsAbvGrd"] / df["GrLivArea"].replace(0, 1)
        df["GarageQualScore"] = df["GarageCars"].fillna(0) * (df["GarageArea"].fillna(0) / 200)
        log.info("Engineered: Age, RemodAge, BathsTotal, RoomsPerArea, GarageQualScore")
        return df

    # ── Transformer ──────────────────────────────────────────────────────────

    def build_transformer(self) -> ColumnTransformer:
        num_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("pt",  PowerTransformer(method="yeo-johnson")),
            ("sc",  StandardScaler()),
        ])
        cat_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        return ColumnTransformer([
            ("num", num_pipe, NUMERICAL_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ])

    # ── Full pipeline ─────────────────────────────────────────────────────────

    def preprocess_pipeline(
        self, test_size: float = 0.20
    ) -> Tuple[np.ndarray, np.ndarray, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
        df = self.load_data()

        report = validate_dataframe(df)
        log.info("Validation:\n%s", report)
        if not report.ok:
            raise ValueError(f"Data validation failed:\n{report}")

        df = self.clean_data(df)
        df = self.add_features(df)

        X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
        y = np.log1p(df["SalePrice"])  # log-transform → approx-normal target

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )
        log.info("Train %d | Test %d", len(X_train), len(X_test))

        self.transformer = self.build_transformer()
        X_train_t = self.transformer.fit_transform(X_train)
        X_test_t  = self.transformer.transform(X_test)

        num_names = NUMERICAL_FEATURES
        cat_names = list(
            self.transformer.named_transformers_["cat"]
            .named_steps["ohe"]
            .get_feature_names_out(CATEGORICAL_FEATURES)
        )
        self.feature_names_out = num_names + cat_names
        log.info("Feature matrix: %d columns", len(self.feature_names_out))

        return X_train_t, X_test_t, y_train, y_test, X_train, X_test
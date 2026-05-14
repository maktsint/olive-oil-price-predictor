"""Train regression models for olive oil price prediction.

Compares Linear Regression, Random Forest, and Gradient Boosting using a
chronological train/test split (time-aware, no random leakage). The best
model is saved as a single sklearn Pipeline into models/model.pkl.
"""
from __future__ import annotations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "olive_oil_features.csv"
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

CAT_FEATURES = ["MemberState", "Prod"]
NUM_FEATURES = ["Year", "Month", "Week", "lag_1w", "lag_4w", "lag_12w", "rmean_4w", "rstd_4w"]
TARGET = "Price"

SPLIT_DATE = "2024-01-01"


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["ReferenceFrom"])
    return df.sort_values("ReferenceFrom").reset_index(drop=True)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
            ("num", StandardScaler(), NUM_FEATURES),
        ]
    )


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE_pct": mape}


def main() -> None:
    df = load()
    train = df[df["ReferenceFrom"] < SPLIT_DATE]
    test = df[df["ReferenceFrom"] >= SPLIT_DATE]
    print(f"Train rows: {len(train):,}  (until {SPLIT_DATE})")
    print(f"Test rows:  {len(test):,}   (from {SPLIT_DATE})")

    X_train = train[CAT_FEATURES + NUM_FEATURES]
    y_train = train[TARGET].values
    X_test = test[CAT_FEATURES + NUM_FEATURES]
    y_test = test[TARGET].values

    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=None, min_samples_leaf=2,
            n_jobs=-1, random_state=42,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.05, random_state=42,
        ),
    }

    results = {}
    best_name, best_score, best_pipe = None, np.inf, None
    for name, est in candidates.items():
        pipe = Pipeline(steps=[("prep", build_preprocessor()), ("model", est)])
        print(f"\nTraining {name} ...")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        metrics = evaluate(y_test, pred)
        results[name] = metrics
        print(f"  RMSE={metrics['RMSE']:.2f}  MAE={metrics['MAE']:.2f}  "
              f"R2={metrics['R2']:.4f}  MAPE={metrics['MAPE_pct']:.2f}%")
        if metrics["RMSE"] < best_score:
            best_score, best_name, best_pipe = metrics["RMSE"], name, pipe

    print(f"\nBest model by RMSE on hold-out: {best_name} (RMSE={best_score:.2f})")

    model_path = MODELS / "model.pkl"
    joblib.dump(best_pipe, model_path)
    print(f"Saved -> {model_path.relative_to(ROOT)}")

    metadata = {
        "best_model": best_name,
        "split_date": SPLIT_DATE,
        "rows_train": int(len(train)),
        "rows_test": int(len(test)),
        "features_categorical": CAT_FEATURES,
        "features_numeric": NUM_FEATURES,
        "target": TARGET,
        "target_unit": "EUR per 100 kg",
        "metrics_test": results,
        "countries": sorted(df["MemberState"].unique().tolist()),
        "products": sorted(df["Prod"].unique().tolist()),
        "data_source": "European Commission, DG AGRI - olive-oil-market-prices_en.xlsx",
    }
    (MODELS / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved -> models/metadata.json")


if __name__ == "__main__":
    main()

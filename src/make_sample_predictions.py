"""Build a small table of sample predictions across countries and products.

For each (country, product) pair we take the most recent observation in the
processed dataset and feed its lag features to the trained model. The result
shows how the model behaves across the data domain and offers an evaluator a
quick sanity check without having to run the web app.
"""
from __future__ import annotations
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "olive_oil_features.csv"
MODEL = joblib.load(ROOT / "models" / "model.pkl")
META = json.loads((ROOT / "models" / "metadata.json").read_text())
OUT = ROOT / "docs" / "sample_predictions.csv"

PAIRS = [
    ("Spain",    "Extra virgin olive oil"),
    ("Italy",    "Extra virgin olive oil"),
    ("Greece",   "Extra virgin olive oil"),
    ("Portugal", "Extra virgin olive oil"),
    ("Spain",    "Virgin olive oil"),
    ("Spain",    "Lampante olive oil"),
    ("Italy",    "Refined olive oil"),
    ("Greece",   "Lampante olive oil"),
    ("Spain",    "Refined olive-pomace oil"),
    ("Italy",    "Crude olive-pomace oil"),
]


def main() -> None:
    df = pd.read_csv(DATA, parse_dates=["ReferenceFrom"])
    rows = []
    for country, product in PAIRS:
        sub = df[(df["MemberState"] == country) & (df["Prod"] == product)].sort_values("ReferenceFrom")
        if sub.empty:
            continue
        latest = sub.iloc[-1]
        x = pd.DataFrame([{
            "MemberState": country,
            "Prod": product,
            "Year":  int(latest["Year"]),
            "Month": int(latest["Month"]),
            "Week":  int(latest["Week"]),
            "lag_1w":   float(latest["lag_1w"]),
            "lag_4w":   float(latest["lag_4w"]),
            "lag_12w":  float(latest["lag_12w"]),
            "rmean_4w": float(latest["rmean_4w"]),
            "rstd_4w":  float(latest["rstd_4w"]),
        }])
        pred = float(MODEL.predict(x)[0])
        rows.append({
            "Country": country,
            "Product": product,
            "Reference week": latest["ReferenceFrom"].date().isoformat(),
            "Last week (EUR/100kg)":  round(latest["lag_1w"], 2),
            "Actual price (EUR/100kg)":   round(latest["Price"], 2),
            "Predicted price (EUR/100kg)":round(pred, 2),
            "Abs error (EUR/100kg)":      round(abs(pred - latest["Price"]), 2),
            "Pct error (%)":              round(abs(pred - latest["Price"]) / latest["Price"] * 100, 2),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))
    print(f"\nSaved -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

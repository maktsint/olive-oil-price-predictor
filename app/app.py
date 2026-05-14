"""Flask web app for olive oil price prediction.

Loads a trained sklearn pipeline from models/model.pkl and serves a single-page
HTML form. The user picks country, product, recent prices, and date components;
the app returns the predicted producer price in EUR per 100 kg.
"""
from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.pkl"
META_PATH = ROOT / "models" / "metadata.json"

app = Flask(__name__)
model = joblib.load(MODEL_PATH)
metadata = json.loads(META_PATH.read_text())


@app.get("/")
def index():
    return render_template(
        "index.html",
        countries=metadata["countries"],
        products=metadata["products"],
        metrics=metadata["metrics_test"][metadata["best_model"]],
        best_model=metadata["best_model"],
        prediction=None,
        form={},
        error=None,
    )


@app.post("/predict")
def predict():
    form = request.form.to_dict()
    try:
        row = {
            "MemberState": form["country"],
            "Prod": form["product"],
            "Year": int(form["year"]),
            "Month": int(form["month"]),
            "Week": int(form["week"]),
            "lag_1w": float(form["lag_1w"]),
            "lag_4w": float(form["lag_4w"]),
            "lag_12w": float(form["lag_12w"]),
            "rmean_4w": float(form["rmean_4w"]),
            "rstd_4w": float(form["rstd_4w"]),
        }
        X = pd.DataFrame([row])
        pred = float(model.predict(X)[0])
        prediction = round(pred, 2)
        error = None
    except (KeyError, ValueError) as e:
        prediction = None
        error = f"Invalid input: {e}"

    return render_template(
        "index.html",
        countries=metadata["countries"],
        products=metadata["products"],
        metrics=metadata["metrics_test"][metadata["best_model"]],
        best_model=metadata["best_model"],
        prediction=prediction,
        form=form,
        error=error,
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": metadata["best_model"]}, 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

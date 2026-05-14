"""Preprocess the EU Commission olive oil price dataset into a model-ready CSV.

Source file:  data/raw/olive-oil-market-prices_en.xlsx  (sheet "Data")
Output file:  data/processed/olive_oil_features.csv
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "olive-oil-market-prices_en.xlsx"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "olive_oil_features.csv"


def load() -> pd.DataFrame:
    df = pd.read_excel(RAW, sheet_name="Data")
    keep = [
        "MemberState", "Member State", "Product", "Category",
        "ReferenceFrom", "ReferenceTo", "Price", "Market",
        "Prod", "Year", "Month", "Week", "MY",
    ]
    df = df[keep].rename(columns={"Member State": "CountryCode"})
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["Price"]).copy()
    df["ReferenceFrom"] = pd.to_datetime(df["ReferenceFrom"], errors="coerce")
    df["ReferenceTo"] = pd.to_datetime(df["ReferenceTo"], errors="coerce")
    df = df.dropna(subset=["ReferenceFrom"])
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df = df.dropna(subset=["Price"])
    df = df[df["Price"] > 0]
    df["Prod"] = df["Prod"].fillna("Unknown").astype(str).str.strip()
    df["MemberState"] = df["MemberState"].astype(str).str.strip()
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["MemberState", "Prod", "ReferenceFrom"]).reset_index(drop=True)
    grp = df.groupby(["MemberState", "Prod"], group_keys=False)
    df["lag_1w"] = grp["Price"].shift(1)
    df["lag_4w"] = grp["Price"].shift(4)
    df["lag_12w"] = grp["Price"].shift(12)
    df["rmean_4w"] = grp["Price"].transform(lambda s: s.shift(1).rolling(4).mean())
    df["rstd_4w"] = grp["Price"].transform(lambda s: s.shift(1).rolling(4).std())
    needed = ["lag_1w", "lag_4w", "lag_12w", "rmean_4w", "rstd_4w"]
    return df.dropna(subset=needed).reset_index(drop=True)


def main() -> None:
    df = load()
    print(f"Raw rows:          {len(df):>7,}")
    df = clean(df)
    print(f"After cleaning:    {len(df):>7,}")
    df = add_lag_features(df)
    print(f"After lag features:{len(df):>7,}")

    feature_cols = [
        "MemberState", "Prod", "Year", "Month", "Week",
        "lag_1w", "lag_4w", "lag_12w", "rmean_4w", "rstd_4w",
    ]
    out = df[feature_cols + ["Price", "ReferenceFrom"]].copy()
    out.to_csv(OUT, index=False)
    print(f"Saved -> {OUT.relative_to(ROOT)}")
    print(f"Date range: {out['ReferenceFrom'].min().date()} -> {out['ReferenceFrom'].max().date()}")
    print(f"Countries:  {sorted(out['MemberState'].unique())}")
    print(f"Products:   {sorted(out['Prod'].unique())}")


if __name__ == "__main__":
    main()

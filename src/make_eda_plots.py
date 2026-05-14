"""Generate the EDA plots referenced in the portfolio document."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "olive_oil_features.csv"
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="talk")


def main() -> None:
    df = pd.read_csv(DATA, parse_dates=["ReferenceFrom"])

    fig, ax = plt.subplots(figsize=(11, 5))
    for c in ["Spain", "Italy", "Greece", "Portugal"]:
        sub = df[(df["MemberState"] == c) & (df["Prod"] == "Extra virgin olive oil")]
        sub = sub.groupby("ReferenceFrom")["Price"].mean()
        ax.plot(sub.index, sub.values, label=c, linewidth=1.4)
    ax.set_title("Extra Virgin Olive Oil - Weekly Producer Price by Country")
    ax.set_xlabel("Week")
    ax.set_ylabel("Price (EUR / 100 kg)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "price_by_country.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    for p in sorted(df["Prod"].dropna().unique()):
        sub = df[df["Prod"] == p].groupby("ReferenceFrom")["Price"].mean()
        ax.plot(sub.index, sub.values, label=p, linewidth=1.2)
    ax.set_title("Average EU Weekly Price by Product Category")
    ax.set_xlabel("Week")
    ax.set_ylabel("Price (EUR / 100 kg)")
    ax.legend(fontsize=9, loc="upper left")
    plt.tight_layout()
    plt.savefig(OUT / "price_by_product.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    monthly = df.groupby(["Year", "Month"])["Price"].mean().reset_index()
    sns.boxplot(data=monthly, x="Month", y="Price", ax=ax, color="#7CA34A")
    ax.set_title("Seasonal Distribution of Monthly Average Price (all products / countries)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Price (EUR / 100 kg)")
    plt.tight_layout()
    plt.savefig(OUT / "seasonality.png", dpi=130)
    plt.close(fig)

    print("Saved 3 plots to", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()

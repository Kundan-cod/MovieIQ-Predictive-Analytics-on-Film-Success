"""
eda.py  —  Stage 2: Exploratory Data Analysis for MovieIQ
=========================================================

Generates the four EDA charts the brief asks for and saves them to ./assets:
    1. budget_vs_revenue.png    - scatter with the break-even line
    2. genre_trends.png         - genre frequency + success rate by genre
    3. feature_vs_success.png   - popularity / runtime / vote_average vs success
    4. correlation_heatmap.png  - correlation matrix of the numeric features

Each function also RETURNS the numbers behind the chart so the written answers
and the Streamlit app can reuse them (no hard-coded figures anywhere).
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")          # headless backend: save files, never open a window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import data_prep as dp

sns.set_theme(style="whitegrid", context="talk")
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
SUCCESS_PALETTE = {0: "#d1495b", 1: "#2a9d8f"}   # red = failure, green = success


def _save(fig, name: str) -> str:
    os.makedirs(ASSETS_DIR, exist_ok=True)
    path = os.path.join(ASSETS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Q1 — Budget vs Revenue
# --------------------------------------------------------------------------- #
def plot_budget_vs_revenue(df: pd.DataFrame, name: str = "budget_vs_revenue.png") -> dict:
    fig, ax = plt.subplots(figsize=(9, 7))
    for label, sub in df.groupby("success"):
        ax.scatter(sub["budget"] / 1e6, sub["revenue"] / 1e6, s=18, alpha=0.5,
                   color=SUCCESS_PALETTE[label],
                   label=f"{'Success' if label else 'Failure'} ({len(sub)})")
    # Break-even line revenue = budget: points above it are profitable.
    lim = max(df["budget"].max(), df["revenue"].max()) / 1e6
    ax.plot([0, lim], [0, lim], "k--", lw=1.5, label="Break-even (revenue = budget)")
    r = df["budget"].corr(df["revenue"])
    ax.set(xlabel="Budget ($M)", ylabel="Revenue ($M)",
           title=f"Budget vs Revenue  (Pearson r = {r:.3f})")
    ax.legend(fontsize=12, loc="upper left")
    _save(fig, name)
    return {"pearson_r": r, "path": os.path.join(ASSETS_DIR, name)}


# --------------------------------------------------------------------------- #
# Q2 — Genre trends: frequency and success rate
# --------------------------------------------------------------------------- #
def plot_genre_trends(df: pd.DataFrame, name: str = "genre_trends.png") -> pd.DataFrame:
    exploded = df.explode("genre_list")
    exploded = exploded[exploded["genre_list"].notna()]   # drop the "no genre" films
    by_genre = (exploded.groupby("genre_list")
                .agg(count=("success", "size"), success_rate=("success", "mean"))
                .sort_values("count", ascending=False))
    overall = df["success"].mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    sns.barplot(x=by_genre["count"], y=by_genre.index, ax=ax1, color="#4c72b0")
    ax1.set(xlabel="Number of films", ylabel="", title="Genre frequency")

    order = by_genre.sort_values("success_rate", ascending=False)
    sns.barplot(x=order["success_rate"], y=order.index, ax=ax2, color="#2a9d8f")
    ax2.axvline(overall, color="k", ls="--", lw=1.5, label=f"Overall {overall:.1%}")
    ax2.set(xlabel="Success rate", ylabel="", title="Success rate by genre", xlim=(0, 1))
    ax2.legend(fontsize=12)
    _save(fig, name)
    return by_genre


# --------------------------------------------------------------------------- #
# Q3 — Popularity / runtime / vote_average vs success
# --------------------------------------------------------------------------- #
def plot_feature_vs_success(df: pd.DataFrame, name: str = "feature_vs_success.png") -> pd.DataFrame:
    feats = ["popularity", "runtime", "vote_average"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    for ax, f in zip(axes, feats):
        sns.boxplot(data=df, x="success", y=f, ax=ax, hue="success",
                    palette=SUCCESS_PALETTE, legend=False)
        ax.set(xlabel="", ylabel=f, title=f)
    fig.suptitle("Feature distributions by success", y=1.00, fontsize=20)
    fig.supxlabel("success   (0 = failure,  1 = success)", fontsize=14)
    fig.tight_layout()
    _save(fig, name)

    # point-biserial correlation with success + group means = strength of association
    rows = []
    for f in feats:
        rows.append({
            "feature": f,
            "corr_with_success": df[f].corr(df["success"]),
            "mean_fail": df.loc[df.success == 0, f].mean(),
            "mean_success": df.loc[df.success == 1, f].mean(),
        })
    return pd.DataFrame(rows).set_index("feature")


# --------------------------------------------------------------------------- #
# Q4 — Correlation heatmap
# --------------------------------------------------------------------------- #
def plot_correlation_heatmap(df: pd.DataFrame, name: str = "correlation_heatmap.png") -> pd.DataFrame:
    cols = dp.NUMERIC_COLS + ["success"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                vmin=-1, vmax=1, square=True, linewidths=.5, ax=ax,
                cbar_kws={"shrink": .8})
    ax.set_title("Correlation heatmap (numeric features + success)")
    _save(fig, name)
    return corr


def run_all(df: pd.DataFrame) -> dict:
    """Generate every chart; return the stats dict used by the write-up/app."""
    return {
        "budget_vs_revenue": plot_budget_vs_revenue(df),
        "genre_trends": plot_genre_trends(df),
        "feature_vs_success": plot_feature_vs_success(df),
        "correlation": plot_correlation_heatmap(df),
    }


if __name__ == "__main__":
    d = dp.load_prepared()
    run_all(d)
    print("Saved EDA charts to", ASSETS_DIR)

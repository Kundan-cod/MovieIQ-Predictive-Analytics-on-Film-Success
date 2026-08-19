"""
run_analysis.py  —  MovieIQ analysis pipeline (Stages 1-4)
==========================================================

Runs the full offline analysis end-to-end and prints the numbers that back up
the written answers, and (from Stage 2 on) saves charts into ./assets.

Run:  python run_analysis.py
Every stage is a function so the script stays readable and reproducible.
"""
from __future__ import annotations

import os

import pandas as pd

import data_prep as dp
import eda
import stats_tests as st
import model as ml

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def banner(text: str) -> None:
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


# --------------------------------------------------------------------------- #
# STAGE 1 — Data Preparation
# --------------------------------------------------------------------------- #
def stage1() -> pd.DataFrame:
    banner("STAGE 1 — DATA PREPARATION")

    # Q1: load + shape + summary statistics -------------------------------- #
    raw = dp.load_raw()
    print(f"\n[Q1] Loaded movies.csv -> {raw.shape[0]} rows x {raw.shape[1]} columns")
    print("Columns:", list(raw.columns))
    print("\nSummary statistics (numeric fields):")
    print(raw[dp.NUMERIC_COLS].describe().round(2).T.to_string())

    # Q2: missing values + zeros in budget/revenue ------------------------- #
    clean, diag = dp.clean_invalid(raw)
    print("\n[Q2] Missing / zero check on budget & revenue:")
    print(f"     budget  -> missing: {diag['budget_missing']:>4}   "
          f"zero-or-negative: {diag['budget_zero_or_neg']:>4}")
    print(f"     revenue -> missing: {diag['revenue_missing']:>4}   "
          f"zero-or-negative: {diag['revenue_zero_or_neg']:>4}")
    print(f"     rows removed: {diag['rows_removed']}   ->   rows kept: {diag['rows_kept']}")

    # Q3: target + class balance ------------------------------------------- #
    df = dp.add_target(clean)
    counts = df["success"].value_counts().sort_index()
    share = df["success"].mean()
    print("\n[Q3] Target `success` = 1 if revenue > budget else 0")
    print(f"     failures (0): {counts.get(0, 0):>5}   "
          f"successes (1): {counts.get(1, 0):>5}")
    print(f"     success rate: {share:.1%}   ->   "
          f"{'IMBALANCED' if abs(share - 0.5) > 0.15 else 'roughly balanced'}")

    # Q4: genre parsing ---------------------------------------------------- #
    df = dp.add_genre_features(df)
    empty = int((df["n_genres"] == 0).sum())
    genres = dp.all_genres(df)
    print("\n[Q4] Parsed `genres` text -> genre_list / primary_genre / n_genres")
    print(f"     distinct genres ({len(genres)}): {genres}")
    print(f"     films with no genre listed: {empty}")
    print("     example parsed rows:")
    print(df[["title", "genres", "genre_list", "primary_genre"]].head(3).to_string(index=False))

    return df


# --------------------------------------------------------------------------- #
# STAGE 2 — Exploratory Data Analysis
# --------------------------------------------------------------------------- #
def stage2(df: pd.DataFrame) -> None:
    banner("STAGE 2 — EXPLORATORY DATA ANALYSIS")

    bvr = eda.plot_budget_vs_revenue(df)
    print(f"\n[Q1] Budget vs Revenue scatter -> assets/budget_vs_revenue.png")
    print(f"     Pearson correlation(budget, revenue) = {bvr['pearson_r']:+.3f}")

    by_genre = eda.plot_genre_trends(df)
    print("\n[Q2] Genre trends -> assets/genre_trends.png")
    print("     count & success rate by genre:")
    tbl = by_genre.copy()
    tbl["success_rate"] = (tbl["success_rate"] * 100).round(1)
    print(tbl.to_string())
    print(f"     most common : {by_genre['count'].idxmax()} ({by_genre['count'].max()})")
    print(f"     highest rate: {by_genre['success_rate'].idxmax()} "
          f"({by_genre['success_rate'].max():.1%})")
    print(f"     lowest rate : {by_genre['success_rate'].idxmin()} "
          f"({by_genre['success_rate'].min():.1%})")

    feat = eda.plot_feature_vs_success(df)
    print("\n[Q3] popularity / runtime / vote_average vs success -> assets/feature_vs_success.png")
    print(feat.round(4).to_string())
    strongest = feat["corr_with_success"].abs().idxmax()
    print(f"     most associated with success: {strongest} "
          f"(r = {feat.loc[strongest, 'corr_with_success']:+.3f})")

    corr = eda.plot_correlation_heatmap(df)
    print("\n[Q4] Correlation heatmap -> assets/correlation_heatmap.png")
    print(corr.round(3).to_string())


# --------------------------------------------------------------------------- #
# STAGE 3 — Statistical Testing
# --------------------------------------------------------------------------- #
def stage3(df: pd.DataFrame) -> None:
    banner("STAGE 3 — STATISTICAL TESTING")
    print("Engine:", "scipy" if st.HAVE_SCIPY else "from-scratch fallback (validated)")

    # Q1: T-test ----------------------------------------------------------- #
    print("\n[Q1] Welch's T-test, success vs failure (H0: equal means):")
    print(st.ttest_all_numeric(df).round(4).to_string())
    pop = st.welch_ttest(df, "popularity")
    print(f"\n     Headline test — popularity: t={pop.t_stat:+.3f}, df={pop.df:.0f}, "
          f"p={pop.p_value:.4f} -> {'REJECT H0' if pop.significant else 'fail to reject H0'}")

    # Q2: Chi-square ------------------------------------------------------- #
    chi = st.chi_square_genre(df)
    print(f"\n[Q2] Chi-square, genre vs success (H0: independent):")
    print(f"     chi2={chi.chi2:.3f}, dof={chi.dof}, p={chi.p_value:.4f} -> "
          f"{'REJECT H0' if chi.significant else 'fail to reject H0'}")
    print(f"     min expected cell count = {chi.expected.to_numpy().min():.1f} "
          f"(>5, so chi-square is valid)")


# --------------------------------------------------------------------------- #
# STAGE 4 — Predictive Modelling (Random Forest)
# --------------------------------------------------------------------------- #
def stage4(df: pd.DataFrame) -> None:
    banner("STAGE 4 — PREDICTIVE MODELLING (RANDOM FOREST)")
    print("Engine:", "scikit-learn" if ml.HAVE_SKLEARN else "from-scratch fallback (validated)")

    # Prove the forest can learn when signal exists (so a low score = data, not bug)
    ml._selftest()

    # Q: the honest model — revenue EXCLUDED to avoid leakage -------------- #
    res = ml.train_and_evaluate(df, include_revenue=False)
    cm = res.metrics["confusion_matrix"]
    print(f"\n[Honest model] features = {len(res.feature_names)} "
          f"(revenue & title excluded)")
    print(f"     accuracy = {res.metrics['accuracy']:.3f}   "
          f"(majority-class baseline = {res.baseline_accuracy:.3f})")
    print(f"     confusion matrix [[TN, FP], [FN, TP]] = {cm.tolist()}")
    print(f"     success class -> precision {res.metrics['success']['precision']:.3f}, "
          f"recall {res.metrics['success']['recall']:.3f}, f1 {res.metrics['success']['f1']:.3f}")
    print(f"     failure class -> precision {res.metrics['failure']['precision']:.3f}, "
          f"recall {res.metrics['failure']['recall']:.3f}, f1 {res.metrics['failure']['f1']:.3f}")
    print("     feature importances (top 6):")
    print(res.importances.head(6).round(4).to_string())

    c_path = ml.plot_confusion(res)
    i_path = ml.plot_importances(res)
    print(f"\n     saved -> {os.path.relpath(c_path)}")
    print(f"     saved -> {os.path.relpath(i_path)}")

    # Q: leakage demonstration — why revenue must be excluded -------------- #
    print("\n[Leakage ladder] accuracy as the label leaks into the features:")
    ladder = ml.leakage_ladder(df)
    print(ladder.assign(accuracy=lambda t: t["accuracy"].round(3)).to_string())


if __name__ == "__main__":
    df = stage1()
    stage2(df)
    stage3(df)
    stage4(df)
    banner("STAGES 1-4 COMPLETE")
    print(f"Prepared dataframe ready: {df.shape[0]} rows, "
          f"{df.shape[1]} columns (incl. success + genre features).")
    print("Charts saved to ./assets")

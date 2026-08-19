"""
MovieIQ.py  —  Stage 5: Streamlit dashboard for MovieIQ
=======================================================

Interactive dashboard over the film-success analysis. Built with **only
Streamlit and Python** — no custom HTML/CSS. Theming is native (.streamlit/
config.toml).

Tabs:  Explore · EDA · Statistical tests · Predict · About
Below each tab's content sits a short summary and a collapsible "full answer"
(read straight from answers.md, so the app and the report never drift apart).

Run locally:   streamlit run MovieIQ.py
Deploy:        see README.md (Streamlit Community Cloud)
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import data_prep as dp
import eda
import stats_tests as st_tests
import model as ml

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
ANSWERS = os.path.join(HERE, "answers.md")
SUCCESS_COLORS = {0: "#C1416B", 1: "#2A9D8F"}   # red = failure, green = success

st.set_page_config(page_title="MovieIQ — Film Success Analytics",
                   page_icon="🎬", layout="wide")


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    return dp.load_prepared()


@st.cache_data(show_spinner=False)
def load_report_sections() -> dict:
    """Parse answers.md into {section header: markdown body} for the expanders."""
    try:
        with open(ANSWERS, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return {}
    sections = {}
    for chunk in text.split("\n## ")[1:]:
        head, _, body = chunk.partition("\n")
        sections[head.strip()] = body.strip()
    return sections


@st.cache_data(show_spinner=False)
def ensure_charts() -> dict:
    names = ["budget_vs_revenue.png", "genre_trends.png",
             "feature_vs_success.png", "correlation_heatmap.png"]
    if not all(os.path.exists(os.path.join(ASSETS, n)) for n in names):
        eda.run_all(load_data())
    return {n: os.path.join(ASSETS, n) for n in names}


@st.cache_resource(show_spinner=False)
def get_model():
    clf, feats = ml.fit_full_model(load_data(), include_revenue=False)
    return clf, feats


df = load_data()
GENRES = dp.all_genres(df)
BASE_RATE = df["success"].mean()
SECTIONS = load_report_sections()
ENGINE = "scikit-learn" if ml.HAVE_SKLEARN else "from-scratch (validated)"
STATS_ENGINE = "scipy" if st_tests.HAVE_SCIPY else "from-scratch (validated)"


def summary_and_answer(text: str, section_header: str) -> None:
    """A one-line summary, then the full brief Q&A tucked into an expander."""
    st.markdown(f"**In short —** {text}")
    with st.expander("📋  Full brief question & written answer"):
        body = SECTIONS.get(section_header)
        st.markdown(body if body else "See answers.md for the full write-up.")


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("🎬 MovieIQ — Predictive Analytics on Film Success")
st.markdown(
    "Predicting whether a film is **profitable** (*revenue > budget*) from its "
    "key indicators — and being honest about how much the data supports it."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Films analysed", f"{len(df):,}")
c2.metric("Success rate", f"{BASE_RATE:.1%}")
c3.metric("Distinct genres", len(GENRES))
c4.metric("Model features", len(get_model()[1]))
st.divider()


# --------------------------------------------------------------------------- #
# Sidebar — filters for the Explore tab
# --------------------------------------------------------------------------- #
st.sidebar.header("Filters")
st.sidebar.caption("These filter the **Explore** tab.")
picked = st.sidebar.multiselect("Genre", GENRES, default=[],
                                help="Leave empty to include every genre.")
vmin, vmax = float(df["vote_average"].min()), float(df["vote_average"].max())
min_vote = st.sidebar.slider("Minimum average rating", vmin, vmax, vmin, 0.1)

st.sidebar.divider()
st.sidebar.markdown("**Success rule**")
st.sidebar.code("success = 1 if revenue > budget else 0", language="python")
st.sidebar.caption(f"Model engine: {ENGINE}  ·  stats engine: {STATS_ENGINE}")


def apply_filters(data: pd.DataFrame) -> pd.DataFrame:
    out = data
    if picked:
        out = out[out["genre_list"].apply(lambda gs: any(g in picked for g in gs))]
    return out[out["vote_average"] >= min_vote]


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_explore, tab_eda, tab_tests, tab_predict, tab_about = st.tabs(
    ["📊 Explore", "🔍 EDA", "🧪 Statistical tests", "🎬 Predict", "ℹ️ About"]
)

# ---- Explore --------------------------------------------------------------- #
with tab_explore:
    fdf = apply_filters(df)
    st.subheader("Explore the catalogue")
    st.caption((", ".join(picked) if picked else "All genres") +
               f"  ·  rating ≥ {min_vote:.1f}")

    if len(fdf) == 0:
        st.warning("No films match these filters — widen them in the sidebar.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Films", f"{len(fdf):,}", f"{len(fdf) - len(df):,} vs all")
        m2.metric("Success rate", f"{fdf['success'].mean():.1%}",
                  f"{(fdf['success'].mean() - BASE_RATE) * 100:+.1f} pts")
        m3.metric("Median budget", f"${fdf['budget'].median() / 1e6:.0f}M")
        m4.metric("Median revenue", f"${fdf['revenue'].median() / 1e6:.0f}M")

        left, right = st.columns([3, 2])
        with left:
            fig, ax = plt.subplots(figsize=(7, 5.2))
            for lab, sub in fdf.groupby("success"):
                ax.scatter(sub["budget"] / 1e6, sub["revenue"] / 1e6, s=15, alpha=0.5,
                           color=SUCCESS_COLORS[lab],
                           label=f"{'Success' if lab else 'Failure'} ({len(sub)})")
            lim = max(fdf["budget"].max(), fdf["revenue"].max()) / 1e6
            ax.plot([0, lim], [0, lim], "k--", lw=1.2, label="Break-even")
            ax.set(xlabel="Budget ($M)", ylabel="Revenue ($M)",
                   title="Budget vs Revenue (filtered)")
            ax.legend(fontsize=9, loc="upper left")
            st.pyplot(fig)
            plt.close(fig)
        with right:
            show = fdf[["title", "primary_genre", "budget", "revenue",
                        "vote_average", "success"]].copy()
            show["budget"] = (show["budget"] / 1e6).round(1)
            show["revenue"] = (show["revenue"] / 1e6).round(1)
            show = show.rename(columns={"budget": "budget $M", "revenue": "revenue $M",
                                        "primary_genre": "genre"})
            st.dataframe(show, use_container_width=True, height=420, hide_index=True)

    st.divider()
    st.markdown("**In short —** filter films by genre and rating and the charts "
                "update live. The success rate barely moves — an early sign these "
                "features carry little signal.")

# ---- EDA ------------------------------------------------------------------- #
with tab_eda:
    charts = ensure_charts()
    st.subheader("Exploratory data analysis")
    a, b = st.columns(2)
    with a:
        st.image(charts["budget_vs_revenue.png"], use_container_width=True,
                 caption="Budget vs Revenue — strong positive link (r = +0.76).")
        st.image(charts["feature_vs_success.png"], use_container_width=True,
                 caption="Popularity / runtime / rating barely differ between "
                         "hits and flops.")
    with b:
        st.image(charts["genre_trends.png"], use_container_width=True,
                 caption="Genres are evenly represented; success rates are flat "
                         "(~3.7 pts spread).")
        st.image(charts["correlation_heatmap.png"], use_container_width=True,
                 caption="Only budget↔revenue is strong. Nothing correlates with "
                         "success.")
    st.divider()
    summary_and_answer(
        "budget strongly predicts revenue (r = +0.76), but no feature predicts "
        "*success* — genre success rates are almost flat.",
        "Stage 2 — Exploratory Data Analysis")

# ---- Statistical tests ----------------------------------------------------- #
with tab_tests:
    st.subheader("Statistical testing")
    st.markdown("**Welch's T-test** — does a feature differ between hits and "
                "flops? *(H₀: equal means)*")
    tt = st_tests.ttest_all_numeric(df).copy()
    tt = tt.rename(columns={"mean_success": "mean (success)",
                            "mean_failure": "mean (failure)",
                            "t_stat": "t", "p_value": "p",
                            "significant@0.05": "significant?"})
    tt["mean (success)"] = tt["mean (success)"].map(lambda v: f"{v:,.2f}")
    tt["mean (failure)"] = tt["mean (failure)"].map(lambda v: f"{v:,.2f}")
    tt["t"] = tt["t"].round(3)
    tt["p"] = tt["p"].round(4)
    st.dataframe(tt, use_container_width=True)

    st.markdown("**Chi-square** — is genre associated with success? "
                "*(H₀: independent)*")
    chi = st_tests.chi_square_genre(df)
    k1, k2, k3 = st.columns(3)
    k1.metric("χ²", f"{chi.chi2:.3f}")
    k2.metric("Degrees of freedom", chi.dof)
    k3.metric("p-value", f"{chi.p_value:.3f}")
    if chi.significant:
        st.error("Reject H₀ — genre is associated with success.")
    else:
        st.success(f"Fail to reject H₀ — no evidence genre affects success "
                   f"(p = {chi.p_value:.3f}).")

    st.divider()
    summary_and_answer(
        "only popularity is borderline (p = 0.040) and fails after correction; "
        "genre has no link to success (χ² p = 0.99).",
        "Stage 3 — Statistical Testing")

# ---- Predict --------------------------------------------------------------- #
with tab_predict:
    st.subheader("Predict a film's success")
    st.caption("The Random Forest from Stage 4 — trained with **revenue excluded** "
               "so it can't cheat.")
    clf, feats = get_model()
    with st.form("predict"):
        p1, p2 = st.columns(2)
        with p1:
            budget_m = st.number_input("Budget ($M)", 1.0, 500.0, 80.0, 1.0)
            popularity = st.slider("Popularity", 0.0, 100.0, 50.0, 0.5)
            runtime = st.slider("Runtime (min)", 60, 210, 120, 1)
        with p2:
            vote = st.slider("Average rating", 0.0, 10.0, 6.0, 0.1)
            g_pick = st.multiselect("Genre(s)", GENRES, default=["Drama"])
        submitted = st.form_submit_button("Predict", use_container_width=True)

    if submitted:
        prob = ml.predict_success(clf, feats, budget=budget_m * 1e6,
                                  popularity=popularity, runtime=runtime,
                                  vote_average=vote, genres=g_pick)
        r1, r2 = st.columns([1, 2])
        with r1:
            st.metric("P(success)", f"{prob:.0%}")
            st.progress(min(max(prob, 0.0), 1.0))
        with r2:
            if prob >= 0.5:
                st.success(f"Predicted **SUCCESS** — a {prob:.0%} chance of earning "
                           "back its budget.")
            else:
                st.error(f"Predicted **FAILURE** — only a {prob:.0%} chance of "
                         "beating its budget.")

    st.divider()
    summary_and_answer(
        "a Random Forest trained with revenue excluded, so it can't cheat. It "
        f"reaches ≈ {BASE_RATE:.0%} — no better than always guessing “success”, "
        "because the features hold little signal.",
        "Stage 4 — Predictive Modelling (Random Forest)")

# ---- About ----------------------------------------------------------------- #
with tab_about:
    st.subheader("About this project")
    st.markdown(
        f"""
MovieIQ predicts a binary target — **success = 1 if revenue > budget** — from a
film's budget, popularity, runtime, rating and genre, using a Random Forest.

**The honest headline.** The model reaches **≈ {BASE_RATE:.0%} accuracy, the same
as always guessing “success.”** No legitimate feature separates hits from flops
here, so it can't beat the base rate. Reporting that honestly — instead of
leaking `revenue` to fake a 100% — is the point. Everything is reproducible via
`python run_analysis.py`; the full report is `answers.md`.
        """
    )
    with st.expander("📋  Stage 0 — problem statement (full answer)"):
        st.markdown(SECTIONS.get("Stage 0 — Problem Statement", "See answers.md."))
    with st.expander("📋  Stage 1 — data preparation (full answer)"):
        st.markdown(SECTIONS.get("Stage 1 — Data Preparation", "See answers.md."))
    with st.expander("🧭  Project reflection"):
        st.markdown(SECTIONS.get("Reflection", "See answers.md."))

st.divider()
st.caption("MovieIQ · Innovexis internship project · Random Forest with revenue "
           "excluded (no leakage).")

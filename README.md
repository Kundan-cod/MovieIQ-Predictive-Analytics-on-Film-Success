# 🎬 MovieIQ — Predictive Analytics on Film Success

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://movieiq-predictive-analytics-on-film-success-bjdob4uzfgwuzr7et.streamlit.app/)

Predicting whether a film will be **profitable** (`revenue > budget`) from its key
indicators — budget, popularity, runtime, average rating and genre — with an
exploratory analysis, formal statistical tests, a Random Forest classifier, and
an interactive Streamlit dashboard.

**Live App**: [https://movieiq-predictive-analytics-on-film-success-bjdob4uzfgwuzr7et.streamlit.app/](https://movieiq-predictive-analytics-on-film-success-bjdob4uzfgwuzr7et.streamlit.app/)

Built for the **Innovexis internship project**.

---

## The honest headline

The model reaches **≈ 81% accuracy — which is exactly the base rate** of always
guessing "success." It predicts success for nearly every film and almost never
catches a flop. This is not a broken model: the same forest scores ~91% on
synthetic data that *contains* signal. It flatlines here because **none of the
legitimate features actually separates hits from flops** in this dataset (every
correlation with success is |r| ≤ 0.05, and a Chi-square test clears genre
entirely). Reporting that finding honestly — rather than leaking `revenue` to
manufacture a fake 100% — is the point of the project. See `answers.md`.

---

## Repository structure

```
MovieIQ/
├── MovieIQ.py          # Streamlit dashboard (app entry point)
├── run_analysis.py     # runs the full offline analysis, Stages 1–4
├── data_prep.py        # Stage 1 — load / clean / target / genre parsing
├── eda.py              # Stage 2 — the four EDA charts
├── stats_tests.py      # Stage 3 — Welch's T-test + Chi-square
├── model.py            # Stage 4 — Random Forest (revenue excluded)
├── test_data_prep.py   # unit test proving the cleaner works on bad rows
├── answers.md          # written answers to every question in the brief
├── requirements.txt
├── data/
│   └── movies.csv      # dataset (2,000 films)
└── assets/             # generated charts (.png)
```

Every module uses the required library first (scikit-learn, SciPy, Streamlit)
and falls back to a small, validated from-scratch implementation if a library is
missing — so the analysis runs anywhere, and the numbers always match.

---

## Run it locally

Requires Python 3.10+.

```bash
# 1. (recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3a. launch the dashboard
streamlit run MovieIQ.py

# 3b. or run the offline analysis (prints every number, saves charts to assets/)
python run_analysis.py
```

The dashboard opens at <http://localhost:8501>.

To run the tests / self-tests:

```bash
python test_data_prep.py     # data-cleaning unit test
python stats_tests.py        # validates T / Chi-square against reference values
python model.py              # proves the forest learns when signal exists
```

---

## Deploy to Streamlit Community Cloud (free)

The app is deployment-ready: all file paths are resolved relative to the source
files, and **the model is trained in-app and cached** (`@st.cache_resource`), so
there are no pickled model files to break across library versions.

1. **Push this folder to a GitHub repository** (public, or private with Streamlit
   granted access). Make sure `data/movies.csv` is committed.
2. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with
   GitHub.
3. Click **"New app"** → **"Deploy a public app from GitHub"**.
4. Select your **repository**, the **branch** (e.g. `main`), and set
   **Main file path** to `MovieIQ.py`.
5. Click **Deploy**. Streamlit installs `requirements.txt` and launches the app;
   the first build takes a couple of minutes.
6. You'll get a public URL like `https://<your-app>.streamlit.app` — paste it
   below.

> **Live app:** [https://movieiq-predictive-analytics-on-film-success-bjdob4uzfgwuzr7et.streamlit.app/](https://movieiq-predictive-analytics-on-film-success-bjdob4uzfgwuzr7et.streamlit.app/)

---

## What each stage answers

| Stage | File(s) | Deliverable |
|---|---|---|
| 0 — Problem statement | `answers.md` | success rule, stakeholders, objective |
| 1 — Data preparation | `data_prep.py`, `test_data_prep.py` | shape, zeros/missing handling, target, genre parsing |
| 2 — EDA | `eda.py` | budget-vs-revenue, genre trends, feature/success, correlation |
| 3 — Statistical testing | `stats_tests.py` | Welch's T-test, Chi-square, p-value discussion |
| 4 — Modelling | `model.py` | Random Forest, confusion matrix, importances, leakage demo |
| 5 — Dashboard | `MovieIQ.py` | interactive app + deployment |

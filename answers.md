# MovieIQ — Predictive Analytics on Film Success
### Written Answers & Project Report

**Success rule used throughout:** a movie is *successful* when its **revenue is greater than its budget** (`success = 1 if revenue > budget else 0`).

**Dataset:** `movies.csv` — 2,000 movies with columns `budget, revenue, popularity, runtime, vote_average, title, genres`.

---

## Stage 0 — Problem Statement

**1. What makes a movie "successful" here, and the exact labelling rule.**

In this project "success" means the film was **profitable at the most basic level: it earned back more than it cost to make.** I am not judging critical acclaim, awards, or cultural impact — purely whether box-office revenue exceeded production budget. The exact rule I use to label every row is:

```
success = 1   if revenue > budget      (made a profit)
success = 0   if revenue <= budget     (broke even or lost money)
```

Ties (`revenue == budget`) are labelled `0`, since merely breaking even is not "success" — the film did not exceed its cost. This gives a single, unambiguous, reproducible label for every movie.

**2. Why predicting film success is valuable — two stakeholders.**

- **Film studios / production companies.** A studio decides which scripts to greenlight and how much budget to assign. A success prediction helps them prioritise projects most likely to be profitable, size budgets sensibly, and balance the risk across their annual slate — spending big only where the expected payoff justifies it.
- **Investors / financiers.** People putting capital into a film want to estimate risk and return *before* committing money. A model that flags a project as likely-unprofitable lets them negotiate better terms, diversify across multiple films, or walk away — reducing the chance of backing a money-loser.

(Other beneficiaries include streaming platforms deciding acquisition prices and distributors planning release strategy.)

**3. Objective and concrete steps.**

**Objective:** build a reproducible analysis + an interactive, deployable app (MovieIQ) that predicts whether a movie will be profitable (`revenue > budget`) from its key performance indicators, and that explains *which* factors are associated with success.

Concrete steps to get there:
1. **Prepare the data** — load `movies.csv`, check for missing values / zeros, create the `success` target, and parse the multi-genre `genres` column into a usable form.
2. **Explore & test** — run EDA (scatter plots, genre trends, correlation heatmap) and formal statistical tests (T-test, Chi-square) to see which features actually relate to success.
3. **Model** — train and evaluate a Random Forest classifier, being careful to **exclude `revenue`** (which defines the label) so the model doesn't cheat, and judge it with accuracy, precision, recall, and a confusion matrix.
4. **Ship** — wrap the analysis and a live prediction form into a Streamlit dashboard and deploy it publicly.

**4. What "classification problem" means and the target variable.**

A **classification** problem is a supervised-learning task where the model predicts a **discrete category (a label)** rather than a continuous number — the "which bucket does this belong to?" question, as opposed to regression's "how much?" question. Here there are exactly two buckets (profitable vs not), so it is specifically a **binary classification** problem.

The **target variable is `success ∈ {0, 1}`**, derived from the rule above. Every other suitable column (popularity, runtime, vote_average, budget, genre) is a candidate *input feature* the model uses to predict that target.

---

## Stage 1 — Data Preparation

*(All numbers below are produced by `data_prep.py` / `run_analysis.py` and are fully reproducible.)*

**1. Shape and summary statistics.**

The dataset has **2,000 rows × 7 columns** (`budget, revenue, popularity, runtime, vote_average, title, genres`). Summary statistics for the five numeric fields:

| field | mean | std | min | 25% | median | 75% | max |
|---|---|---|---|---|---|---|---|
| budget | 101.9 M | 56.8 M | 1.07 M | 52.7 M | 102.6 M | 150.8 M | 200.0 M |
| revenue | 178.1 M | 129.4 M | 1.14 M | 74.6 M | 148.5 M | 262.4 M | 574.5 M |
| popularity | 50.1 | 28.5 | 1.02 | 25.7 | 50.2 | 74.9 | 99.8 |
| runtime | 129.6 | 28.9 | 80 | 104 | 130 | 155 | 179 |
| vote_average | 6.04 | 1.74 | 3.01 | 4.58 | 6.05 | 7.58 | 9.00 |

Two things stand out. First, **mean revenue (178 M) is well above mean budget (102 M)**, which is consistent with most films being profitable. Second, every numeric field is spread fairly evenly around the centre of its range (popularity ≈ 50 on a 1–100 scale, runtime ≈ 130 mid-way through 80–179, vote ≈ 6 on 3–9). That near-uniform spread is an early hint that this data may be **synthetically generated**, which matters later when we look for predictive signal.

**2. Missing values and zeros in budget & revenue.**

I checked both columns for missing (`NaN`) and non-positive values. Result on the real data: **0 missing and 0 zeros/negatives in either column** — all 2,000 rows are valid, so **none were removed**.

*Why a 0 would be a problem:* a budget or revenue of 0 almost always means the figure was **unreported**, not that the film literally cost or earned nothing. Leaving such rows in would (a) corrupt the label — any film with `revenue = 0` is automatically counted as a failure even though we simply don't know its earnings — and (b) break any ratio or profit analysis (division by zero, meaningless ROI). *How I handle it:* `clean_invalid()` drops any row where `budget` or `revenue` is missing or `<= 0`. The check runs every time, so the pipeline stays correct even if a future version of the data does contain bad values — it just happens to remove nothing here.

*Proof the handling actually works:* because the real file is already clean, I verify the logic on a controlled sample (`test_data_prep.py`) so the behaviour isn't just asserted. Feeding it six rows — two valid plus one zero-budget, one zero-revenue, one missing-budget and one negative-revenue — the cleaner removes **exactly the four bad rows** and keeps the two valid ones:

```
BEFORE: 6 rows            AFTER: 2 rows (good_profit, good_loss)
diagnostics: budget_zero_or_neg=1, revenue_zero_or_neg=2, budget_missing=1, rows_removed=4
[PASS] clean_invalid removes zero / negative / missing budget & revenue rows.
```

So the pipeline provably handles zeros/blanks correctly; this particular dataset simply contains none.

**3. Target and class balance.**

Creating `success = 1 if revenue > budget else 0` gives **1,614 successes and 386 failures — an 80.7% success rate.**

The dataset is therefore **clearly imbalanced (roughly 4:1)**, not balanced. This is important for modelling: a lazy classifier that simply predicts "success" for every film would already score **80.7% accuracy** while being useless at spotting failures. So in Stage 4 I judge the model with precision, recall and a confusion matrix (not accuracy alone) and account for the imbalance.

**4. Processing the multi-genre column.**

The `genres` column is stored as a **string that looks like a Python list of dictionaries**, e.g. `"[{'id': 18, 'name': 'Drama'}]"`. `parse_genres()` evaluates it safely with `ast.literal_eval` (never `eval`) and extracts each `name`, producing three usable fields:

- **`genre_list`** — a real list of genre names, e.g. `["Drama"]` (supports films tagged with several genres);
- **`primary_genre`** — the first listed genre, or `"Unknown"` when none is given;
- **`n_genres`** — how many genres the film carries.

There are **9 distinct genres** (Action, Adventure, Animation, Comedy, Drama, Horror, Romance, Science Fiction, Thriller) and **181 films with no genre listed** (labelled `"Unknown"`). For **filtering** in the dashboard I use `genre_list` membership (so a film shows up under every genre it belongs to); for **modelling** I multi-hot encode via `genre_dummies()` (one 0/1 column per genre, all-zero for the unknown ones).

---

## Stage 2 — Exploratory Data Analysis

*Charts saved in `assets/`. Every figure below is regenerated by `eda.py`.*

**1. Budget vs Revenue** — `assets/budget_vs_revenue.png`

There is a **strong positive relationship: Pearson r = +0.76.** Higher budgets do tend to earn higher revenue. The scatter forms a fan that opens up and to the right — as budget rises, both revenue *and* its spread increase (big films can earn a lot or a moderate amount, but small films rarely earn huge sums). Colouring points by outcome and drawing the break-even line (`revenue = budget`) shows the label cleanly: every green point sits above the line, every red point below — which is exactly what the definition guarantees. Budget is capped at ~$200 M in this data.

A subtle but important point: even though budget strongly drives revenue, **budget does *not* predict success** (Stage 2 Q4 shows r = −0.03 with `success`). That's because success is about a film beating *its own* budget — scaling the budget up scales expected revenue up proportionally, leaving the odds of clearing the bar unchanged.

**2. Genre trends** — `assets/genre_trends.png`

The genres are evenly represented: **Romance is most common (220 films), Action least (192)**, all within a narrow 192–220 band, so no genre dominates the catalogue. Success rate by genre is remarkably flat — every genre sits within a few points of the 80.7% overall line:

| highest | … | lowest |
|---|---|---|
| Drama 82.2% | Horror 81.9%, Animation 81.3%, Comedy 81.2%, Romance/Thriller 80.9%, Adventure 80.2% | Action 78.6%, Science Fiction 78.5% |

The whole spread is only **~3.7 percentage points**, which looks like noise rather than signal. In other words, genre appears to have little bearing on whether a film succeeds — a hypothesis I test formally with a Chi-square test in Stage 3.

**3. Popularity, runtime, vote_average vs success** — `assets/feature_vs_success.png`

All three features look almost identical for successful and unsuccessful films — the boxplots overlap heavily. Measuring the association by point-biserial correlation with `success`:

| feature | corr with success | mean (failure) | mean (success) |
|---|---|---|---|
| popularity | **+0.046** | 47.40 | 50.73 |
| runtime | −0.035 | 131.62 | 129.08 |
| vote_average | −0.023 | 6.12 | 6.02 |

**Popularity is the most associated with success** (successful films are marginally more popular, 50.7 vs 47.4), but even that is a very weak effect. Runtime and vote_average are essentially unrelated. None of the three is a strong predictor on its own.

**4. Correlation heatmap** — `assets/correlation_heatmap.png`

The only **strong** correlation is **budget ↔ revenue (0.76)**. `revenue ↔ success` is moderate (0.37) but that is *definitional* — success is derived from revenue vs budget — which is precisely why revenue must be kept out of the model. Every other pair is ≈ 0.

Implications for modelling:
- **Leakage, not just collinearity:** revenue's link to success is mechanical, so `revenue` is excluded from the features (Stage 4).
- **No multicollinearity among the real predictors:** budget, popularity, runtime and vote_average are mutually uncorrelated (all |r| < 0.06), so they don't step on each other.
- **The real red flag:** *none* of the legitimate predictors correlates with `success` (all |r| ≤ 0.05). This foreshadows that the model will struggle to beat the 80.7% base rate — the honest headline of this project.

---

## Stage 3 — Statistical Testing

*Tests use `scipy.stats` in the submission; the numbers below were reproduced by a from-scratch implementation validated against known reference values (`stats_tests.py._selftest`), so they match SciPy.*

**1. T-test — does a numeric feature differ between successful and unsuccessful films?**

I used **Welch's two-sample t-test** (it doesn't assume the two groups have equal variance, which is safer). Headline feature: **popularity**.

- **H₀ (null):** mean popularity is the same for successful and unsuccessful films (μ_success = μ_failure).
- **H₁ (alternative):** the means differ (two-sided).
- **Result:** t = **+2.06**, df ≈ 582, **p = 0.0397**.

Since p (0.0397) < 0.05, I **reject H₀**: successful films are, on average, slightly more popular (mean 50.7 vs 47.4). **But two caveats matter.** First, the effect is *tiny* — about 3.3 points on a 0–100 scale — so it is statistically detectable yet practically negligible, a classic consequence of a large sample (n = 2,000). Second, I ran the test on four numeric features, and testing many things inflates the false-positive rate; with a Bonferroni correction the threshold becomes 0.05 / 4 = 0.0125, and popularity's p = 0.0397 **no longer clears it**. So I treat popularity's "significance" as weak and unreliable.

For contrast, the other features show **no significant difference**:

| feature | t-stat | p-value | significant at 0.05? |
|---|---|---|---|
| popularity | +2.06 | 0.040 | yes (borderline) |
| budget | −1.39 | 0.164 | no |
| runtime | −1.53 | 0.127 | no |
| vote_average | −1.05 | 0.294 | no |

**2. Chi-square — is genre associated with success?**

- **H₀ (null):** genre and success are **independent** (a film's genre tells you nothing about whether it succeeds).
- **H₁ (alternative):** genre and success are **associated**.
- **Setup:** a contingency table of `primary_genre` (each film has 0 or 1 genre here) × `success`, excluding the 181 films with no genre. All expected cell counts are ≥ 37 (well above the "≥ 5" rule), so the test is valid.
- **Result:** χ² = **1.74**, dof = 8, **p = 0.988**.

Since p (0.988) is far above 0.05, I **fail to reject H₀**: there is **no evidence that genre is associated with success**. Success rates are statistically indistinguishable across genres — exactly what the flat bars in the Stage 2 genre chart suggested.

**3. What a p-value means, and the threshold.**

In plain language, a **p-value is the probability of seeing a result at least as extreme as the one observed *if the null hypothesis were true*** (i.e. if there were really no difference / no association). A small p-value means the data would be surprising in a world with no real effect, so we start to doubt that "no effect" story. Importantly, a p-value is **not** the probability that the null hypothesis is true, and **not** the probability the result happened "by chance."

I used the conventional threshold **α = 0.05**: reject H₀ when p < 0.05. This is the long-standing default in business and social-science analysis and means I accept a 5% risk of a false positive (calling something significant when it isn't). As the popularity example shows, results sitting just under 0.05 should be read cautiously — especially after multiple tests — rather than treated as firm proof.

---

## Stage 4 — Predictive Modelling (Random Forest)

*Model built and evaluated in `model.py`; all numbers reproduced by `run_analysis.py` (Stage 4). The submission uses scikit-learn's `RandomForestClassifier`; the numbers shown here were produced by a from-scratch Random Forest (bagging + Gini trees + random feature subsets) that is validated on a synthetic problem with known signal, so a near-baseline score reflects the data, not a broken model.*

**1. Which features did you use, and why exclude `revenue` and `title`?**

The model uses **13 features**: the four numeric KPIs — `budget`, `popularity`, `runtime`, `vote_average` — plus **9 multi-hot genre columns** (one 0/1 flag per genre). Two columns are deliberately left out:

- **`revenue` — excluded because it is data leakage.** The label is *defined* as `revenue > budget`. If revenue is a feature, the model can simply compare it to budget and "predict" the answer it was already given — learning nothing generalisable. A model that needs revenue to work is useless in practice, because revenue is exactly the thing you don't know before release. Keeping it out is the single most important modelling decision in this project (the Stage 2 heatmap flagged the `revenue↔success` correlation of 0.37 as *definitional*, not predictive).
- **`title` — excluded because it is an identifier.** It is unique per film and carries no generalisable signal; feeding it in would only invite memorisation.

**2. How did you split the data into train and test, and why?**

I split **75% train / 25% test** with a **stratified** split (the train and test sets keep the same 80.7% / 19.3% success/failure ratio as the full data) and a fixed seed (`random_state = 42`) so the result is reproducible. Holding out a test set the model never sees during training is what lets us estimate performance on *new* films rather than measuring how well it memorised the training rows. Stratifying matters here specifically because the classes are imbalanced — a plain random split could hand the small failure class an unrepresentative share and distort the metrics.

**3. How does a Random Forest work (briefly)?**

A Random Forest is an **ensemble of decision trees**. Each tree is trained on a **bootstrap sample** (a random draw of the rows, with replacement), and at each split it may only choose from a **random subset of the features** (here √13 ≈ 3 at a time). Every individual tree is a weak, high-variance learner, but because they are decorrelated — trained on different rows and different feature subsets — **averaging their votes cancels out much of the noise** and yields a stronger, more stable prediction than any single tree. Splits are chosen to reduce **Gini impurity** (how mixed the classes are in a node), and how much each feature reduces impurity across the forest gives us its **feature importance**.

**4. Accuracy, precision, recall, confusion matrix — and where the model makes its mistakes.**

The honest model (revenue excluded) scores as follows on the held-out test set:

| metric | value |
|---|---|
| **Accuracy** | **0.808** |
| Majority-class baseline | 0.808 |
| Success — precision / recall / F1 | 0.808 / 1.000 / 0.894 |
| Failure — precision / recall / F1 | 0.000 / 0.000 / 0.000 |

Confusion matrix (`assets/confusion_matrix.png`):

| | Predicted Failure | Predicted Success |
|---|---|---|
| **Actual Failure** | 0 | 96 |
| **Actual Success** | 0 | 404 |

The result is stark and worth stating plainly: **the model predicts "Success" for every single film.** Its 80.8% accuracy is *identical to the baseline* of always guessing the majority class — so despite looking respectable, the accuracy number reflects the class imbalance, not any learned skill. This is exactly why the brief asks for precision, recall and a confusion matrix rather than accuracy alone.

**Where does it make the most mistakes?** Entirely on the **minority "failure" class**: all 96 errors are false positives — films that flopped but were predicted to succeed (bottom-left quadrant is empty, top-right holds all 96 misses). Recall on failures is **0.0** — it never once correctly flags a money-loser, which for a studio or investor is the most costly kind of mistake. Success recall is a perfect 1.0 only because it says "success" to everything.

This is not a bug. The self-test proves the same forest reaches **91% on synthetic data that contains real signal**, so the engine works. The model lands on the base rate because — as Stages 2 and 3 already showed — **none of the legitimate features actually separates hits from flops in this dataset**. The model is behaving rationally given inputs that carry almost no information about the target.

**5. Feature importance — and does it agree with the EDA and the statistical tests?**

Feature importances (`assets/feature_importance.png`), top of the list:

| feature | importance |
|---|---|
| budget | 0.236 |
| vote_average | 0.227 |
| popularity | 0.225 |
| runtime | 0.195 |
| every genre flag | ≤ 0.016 each |

Two consistent messages emerge. First, **the four numeric features soak up ~99% of the importance and genre flags almost none** — which matches Stage 3's Chi-square result (χ² p = 0.99: genre is *not* associated with success) and the flat genre bars from Stage 2. The forest independently "agrees" that genre doesn't matter. Second, importance is **spread roughly evenly across the four numerics with no standout** — no single feature dominates. That, too, is consistent with the earlier findings: every legitimate predictor had a near-zero correlation with success (|r| ≤ 0.05), so the tree splits on them roughly interchangeably without any of them reliably improving predictions. (Note importance measures *how often a feature is used to split*, not whether those splits generalise — here the splits fit training noise, which is why test performance stays at baseline.)

**6. The leakage contrast — proof that excluding revenue was right.**

To *demonstrate* (not just assert) why revenue is banned, `leakage_ladder()` re-runs the model while letting progressively more of the label leak in:

| scenario | test accuracy |
|---|---|
| revenue **excluded** (honest model) | **0.808** |
| revenue included (default forest) | 0.892 |
| revenue included (deep trees, all features) | 0.978 |
| a single `revenue / budget` ratio feature | **1.000** |

The pattern is unmistakable: the more directly the features encode revenue-versus-budget, the closer accuracy climbs to a **meaningless 100%** — because the model is just re-reading the answer key. The last row is the clincher: `revenue/budget > 1` *is* the definition of success, so one such column scores a perfect 1.000. A model that "achieves" this has learned nothing about films; it has only rediscovered the labelling rule. That is precisely the trap the honest model avoids by leaving revenue out — and why 80.8% honest beats 100% dishonest.

---

## Stage 5 — Interactive Dashboard & Deployment

*Built in `MovieIQ.py`. Run with `streamlit run MovieIQ.py`. The app imports the same `data_prep`, `eda`, `stats_tests` and `model` modules as the offline analysis, so nothing is duplicated and every figure matches this report.*

**1. What the dashboard does.**

The app is organised into five tabs plus a sidebar:

- **Sidebar filters** — a genre multi-select and a minimum-rating slider that drive the *Explore* tab.
- **📊 Explore** — live metrics (film count, success rate vs the overall base rate, median budget/revenue) and a budget-vs-revenue scatter that all recompute as you change the filters, next to a sortable table of the matching films.
- **🔍 EDA** — the four Stage-2 charts with plain-language captions.
- **🧪 Statistical tests** — the Welch's T-test table and the Chi-square result, computed live, with the significance verdict shown as a coloured banner.
- **🎬 Predict** — a form where you enter a hypothetical film's budget, popularity, runtime, rating and genre(s); the Stage-4 Random Forest (revenue excluded) returns a success probability with an honest note that the model leans toward the base rate.
- **ℹ️ About** — the method, the honest headline, and the leakage explanation.

**2. How it is built to deploy cleanly.**

Three deliberate choices make it deployment-safe on Streamlit Community Cloud. First, **the model is trained in-app and cached** with `@st.cache_resource` (and the data with `@st.cache_data`) — there are no pickled model files, so nothing breaks across scikit-learn versions. Second, **all paths are resolved relative to the source file** (`os.path.dirname(__file__)`), so the app finds `data/movies.csv` and `assets/` regardless of the working directory. Third, if the chart PNGs are missing on a fresh clone, the app **regenerates them on first load**. Dependencies are pinned in `requirements.txt`.

**3. Deployment steps (Streamlit Community Cloud, free).**

Push the folder to a GitHub repo (including `data/movies.csv`) → sign in at share.streamlit.io with GitHub → **New app** → select the repo and branch and set the main file to `MovieIQ.py` → **Deploy**. Streamlit installs `requirements.txt` and serves a public `*.streamlit.app` URL. Full instructions are in `README.md`.

---

## Reflection

**How confident am I in the model?** I have **high confidence in the analysis and low confidence in the model as a predictor** — and I think that distinction *is* the result. The pipeline is correct, reproducible and leak-free, and three independent lines of evidence (near-zero correlations in EDA, a non-significant Chi-square and a barely-significant T-test, and a Random Forest that never beats the base rate) all agree that the available features carry almost no information about profitability. So I am confident the model *should not* be trusted to pick winners on this data — and confident that saying so is more valuable than hiding it behind a leaked 100%.

**One limitation of the data / model.** The dataset appears to be **synthetically generated** — every field is spread near-uniformly across its range and the features are mutually uncorrelated — which is almost certainly why no genuine signal exists to learn. A real catalogue would carry the messy correlations (stars, franchises, release timing, marketing spend, seasonality) that actually drive profitability and are entirely absent here.

**One thing I would improve with more time.** I would **bring in richer, leakage-free features** — release month/seasonality, whether a film is part of a franchise, director/cast track record, marketing budget, and competition in the release window — and, given the class imbalance, evaluate with **stratified cross-validation and class-weighting or resampling** while optimising for **recall on the failure class** (catching money-losers), since that is the outcome a studio or investor most needs to predict.

---

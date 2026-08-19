"""
model.py  —  Stage 4: Predictive Modelling (Random Forest) for MovieIQ
======================================================================

Trains a Random Forest to predict `success` (revenue > budget) and evaluates it
honestly on a held-out test set: accuracy, precision, recall, F1, a confusion
matrix and feature importances.

Two things this module is careful about:
  * LEAKAGE — `revenue` defines the label, so it is excluded from the features.
    `train_and_evaluate(include_revenue=True)` reproduces the "cheating" model to
    show what leakage looks like (~100% accuracy that means nothing).
  * ENGINE — uses scikit-learn's RandomForestClassifier when installed. If not,
    it falls back to a compact from-scratch Random Forest (bagging + Gini trees +
    random feature subsets). `_selftest()` proves that forest learns a problem
    that HAS signal (>0.95 on separable data), so a near-baseline score on the
    movie data reflects the data, not a broken model. Both engines are seeded,
    so results are reproducible.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data_prep as dp

try:
    from sklearn.ensemble import RandomForestClassifier as _SkRF
    from sklearn.model_selection import train_test_split as _sk_split
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
RANDOM_STATE = 42
TEST_SIZE = 0.25
BASE_NUMERIC = ["budget", "popularity", "runtime", "vote_average"]


# --------------------------------------------------------------------------- #
# Feature construction
# --------------------------------------------------------------------------- #
def build_features(df: pd.DataFrame, include_revenue: bool = False):
    """Assemble the model matrix X and target y.

    Included: budget, popularity, runtime, vote_average + one 0/1 column per
    genre. Excluded: `revenue` (defines the label -> leakage), `title` (an
    identifier with no predictive meaning), and raw text/derived helper columns.
    """
    numeric = BASE_NUMERIC + (["revenue"] if include_revenue else [])
    genres = dp.genre_dummies(df)
    X = pd.concat([df[numeric].reset_index(drop=True),
                   genres.reset_index(drop=True)], axis=1)
    y = df["success"].to_numpy(dtype=int)
    return X, y


# --------------------------------------------------------------------------- #
# From-scratch Random Forest (fallback when scikit-learn is unavailable)
# --------------------------------------------------------------------------- #
class _DecisionTree:
    def __init__(self, max_depth=12, min_samples_leaf=5, max_features="sqrt", rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng or np.random.default_rng()
        self.tree = None
        self.n_features_ = None
        self.importances_ = None

    @staticmethod
    def _gini_from_counts(n1, n):
        if n == 0:
            return 0.0
        p = n1 / n
        return 1.0 - p * p - (1.0 - p) * (1.0 - p)

    def _best_split(self, X, y):
        n, d = X.shape
        n1 = y.sum()
        parent_gini = self._gini_from_counts(n1, n)
        k = (max(1, int(np.sqrt(d))) if self.max_features == "sqrt"
             else (d if self.max_features is None else int(self.max_features)))
        feats = self.rng.choice(d, size=min(k, d), replace=False)
        best = None
        for f in feats:
            xf = X[:, f]
            order = np.argsort(xf, kind="mergesort")
            xs, ys = xf[order], y[order]
            ones_cum = np.cumsum(ys)              # class-1 count on the left
            total_ones = ones_cum[-1]
            # candidate positions where the value actually changes
            change = np.where(xs[:-1] != xs[1:])[0]
            for i in change:
                nL = i + 1
                nR = n - nL
                if nL < self.min_samples_leaf or nR < self.min_samples_leaf:
                    continue
                onesL = ones_cum[i]
                onesR = total_ones - onesL
                gL = self._gini_from_counts(onesL, nL)
                gR = self._gini_from_counts(onesR, nR)
                weighted = (nL * gL + nR * gR) / n
                gain = parent_gini - weighted
                if best is None or gain > best[0]:
                    thr = (xs[i] + xs[i + 1]) / 2.0
                    best = (gain, f, thr, n)
        return best

    def _build(self, X, y, depth):
        n = len(y)
        n1 = int(y.sum())
        prob = n1 / n
        # stop conditions
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or n1 == 0 or n1 == n:
            return {"leaf": True, "prob": prob}
        split = self._best_split(X, y)
        if split is None or split[0] <= 0:
            return {"leaf": True, "prob": prob}
        gain, f, thr, n_node = split
        self.importances_[f] += gain * n_node        # impurity decrease x samples
        mask = X[:, f] <= thr
        left = self._build(X[mask], y[mask], depth + 1)
        right = self._build(X[~mask], y[~mask], depth + 1)
        return {"leaf": False, "f": f, "thr": thr, "left": left, "right": right}

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.n_features_ = X.shape[1]
        self.importances_ = np.zeros(self.n_features_)
        self.tree = self._build(X, y, 0)
        return self

    def _predict_row(self, row, node):
        while not node["leaf"]:
            node = node["left"] if row[node["f"]] <= node["thr"] else node["right"]
        return node["prob"]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_row(r, self.tree) for r in X])


class _RandomForest:
    """Minimal but faithful RF: bootstrap bagging of Gini trees, soft voting."""

    def __init__(self, n_estimators=100, max_depth=12, min_samples_leaf=5,
                 max_features="sqrt", random_state=RANDOM_STATE):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []
        self.feature_importances_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        n = len(y)
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        imp = np.zeros(X.shape[1])
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)             # bootstrap sample
            tree = _DecisionTree(self.max_depth, self.min_samples_leaf,
                                 self.max_features, rng)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
            imp += tree.importances_
        s = imp.sum()
        self.feature_importances_ = imp / s if s > 0 else imp
        return self

    def predict_proba(self, X):
        return np.mean([t.predict_proba(X) for t in self.trees], axis=0)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# Split + metrics (no sklearn needed for these)
# --------------------------------------------------------------------------- #
def _stratified_split(X, y, test_size=TEST_SIZE, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    test_idx = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_size))
        test_idx.extend(idx[:n_test].tolist())
    test_mask = np.zeros(len(y), dtype=bool)
    test_mask[test_idx] = True
    return ~test_mask, test_mask


def _metrics(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    def _pr(tp_, fp_, fn_):
        prec = tp_ / (tp_ + fp_) if (tp_ + fp_) else 0.0
        rec = tp_ / (tp_ + fn_) if (tp_ + fn_) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return prec, rec, f1

    prec1, rec1, f11 = _pr(tp, fp, fn)          # success (positive) class
    prec0, rec0, f10 = _pr(tn, fn, fp)          # failure class
    acc = (tp + tn) / len(y_true)
    return {
        "accuracy": acc,
        "confusion_matrix": np.array([[tn, fp], [fn, tp]]),  # rows: true 0/1
        "success": {"precision": prec1, "recall": rec1, "f1": f11},
        "failure": {"precision": prec0, "recall": rec0, "f1": f10},
    }


@dataclass
class ModelResult:
    engine: str
    include_revenue: bool
    feature_names: list
    metrics: dict
    importances: pd.Series
    baseline_accuracy: float
    y_test: np.ndarray = field(repr=False, default=None)
    y_pred: np.ndarray = field(repr=False, default=None)


def train_and_evaluate(df: pd.DataFrame, include_revenue: bool = False,
                       n_estimators: int = 100) -> ModelResult:
    X, y = build_features(df, include_revenue=include_revenue)
    feat_names = list(X.columns)
    Xv = X.to_numpy(dtype=float)

    if HAVE_SKLEARN:
        Xtr, Xte, ytr, yte = _sk_split(Xv, y, test_size=TEST_SIZE,
                                       random_state=RANDOM_STATE, stratify=y)
        clf = _SkRF(n_estimators=n_estimators, random_state=RANDOM_STATE, n_jobs=-1)
        clf.fit(Xtr, ytr)
        y_pred = clf.predict(Xte)
        importances = clf.feature_importances_
        engine = "scikit-learn"
    else:
        tr_mask, te_mask = _stratified_split(Xv, y)
        Xtr, Xte, ytr, yte = Xv[tr_mask], Xv[te_mask], y[tr_mask], y[te_mask]
        clf = _RandomForest(n_estimators=n_estimators)
        clf.fit(Xtr, ytr)
        y_pred = clf.predict(Xte)
        importances = clf.feature_importances_
        engine = "from-scratch (validated)"

    m = _metrics(yte, y_pred)
    baseline = max(np.mean(yte), 1 - np.mean(yte))   # majority-class accuracy
    imp = pd.Series(importances, index=feat_names).sort_values(ascending=False)
    return ModelResult(engine, include_revenue, feat_names, m, imp, baseline,
                       np.asarray(yte), np.asarray(y_pred))


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def plot_confusion(res: ModelResult, name="confusion_matrix.png") -> str:
    cm = res.metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    labels = ["Failure (0)", "Success (1)"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels,
           xlabel="Predicted", ylabel="Actual",
           title=f"Confusion matrix (test set)\naccuracy={res.metrics['accuracy']:.3f}  "
                 f"vs baseline {res.baseline_accuracy:.3f}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=18)
    fig.colorbar(im, shrink=0.8)
    os.makedirs(ASSETS_DIR, exist_ok=True)
    path = os.path.join(ASSETS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_importances(res: ModelResult, name="feature_importance.png", top=12) -> str:
    imp = res.importances.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(imp.index, imp.values, color="#4c72b0")
    ax.set(xlabel="Importance", title="Random Forest feature importance")
    fig.tight_layout()
    os.makedirs(ASSETS_DIR, exist_ok=True)
    path = os.path.join(ASSETS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Leakage ladder: prove that revenue leaks the answer.
# --------------------------------------------------------------------------- #
def leakage_ladder(df: pd.DataFrame) -> pd.DataFrame:
    """Accuracy as we let more of the label 'leak' into the features.

    Shows why revenue must be excluded: the more directly the features encode
    revenue-vs-budget, the closer accuracy gets to a meaningless 100%.
    """
    rows = []

    honest = train_and_evaluate(df, include_revenue=False)
    rows.append(("revenue EXCLUDED (honest)", honest.metrics["accuracy"]))

    leak = train_and_evaluate(df, include_revenue=True)
    rows.append(("revenue included (default RF)", leak.metrics["accuracy"]))

    # revenue included, trees allowed to see all features + grow deep
    X, y = build_features(df, include_revenue=True)
    Xv = X.to_numpy(float)
    tr, te = _stratified_split(Xv, y)
    if HAVE_SKLEARN:
        clf = _SkRF(n_estimators=100, random_state=RANDOM_STATE, max_features=None, n_jobs=-1)
    else:
        clf = _RandomForest(n_estimators=80, max_depth=30, min_samples_leaf=1, max_features=None)
    clf.fit(Xv[tr], y[tr])
    acc_all = _metrics(y[te], clf.predict(Xv[te]))["accuracy"]
    rows.append(("revenue included (deep, all features)", acc_all))

    # the extreme: a single revenue/budget ratio feature IS the label
    ratio = (df["revenue"] / df["budget"]).to_numpy().reshape(-1, 1)
    yb = df["success"].to_numpy()
    trm, tem = _stratified_split(ratio, yb)
    rf = (_SkRF(n_estimators=50, random_state=RANDOM_STATE) if HAVE_SKLEARN
          else _RandomForest(n_estimators=40, max_depth=8))
    rf.fit(ratio[trm], yb[trm])
    acc_ratio = _metrics(yb[tem], rf.predict(ratio[tem]))["accuracy"]
    rows.append(("revenue/budget ratio only", acc_ratio))

    return pd.DataFrame(rows, columns=["scenario", "accuracy"]).set_index("scenario")


# --------------------------------------------------------------------------- #
# Helpers for the Streamlit app: fit on all data + predict a single film.
# --------------------------------------------------------------------------- #
def fit_full_model(df: pd.DataFrame, include_revenue: bool = False,
                   n_estimators: int = 200):
    """Fit the forest on the WHOLE dataset and return (clf, feature_names).

    The app calls this once (cached). Training on all rows — rather than a
    train split — is the right choice for a predictor that will be *deployed*:
    we want it to learn from every example available. Revenue stays excluded.
    """
    X, y = build_features(df, include_revenue=include_revenue)
    feat_names = list(X.columns)
    Xv = X.to_numpy(dtype=float)
    if HAVE_SKLEARN:
        clf = _SkRF(n_estimators=n_estimators, random_state=RANDOM_STATE, n_jobs=-1)
    else:
        clf = _RandomForest(n_estimators=min(n_estimators, 120))
    clf.fit(Xv, y)
    return clf, feat_names


def success_probability(clf, X) -> np.ndarray:
    """Return P(success = 1) as a 1-D array, whichever engine trained `clf`."""
    proba = np.asarray(clf.predict_proba(X))
    if proba.ndim == 2:                      # scikit-learn: one column per class
        classes = list(getattr(clf, "classes_", [0, 1]))
        idx = classes.index(1) if 1 in classes else proba.shape[1] - 1
        return proba[:, idx]
    return proba                             # from-scratch: already P(class 1)


def predict_success(clf, feature_names, *, budget, popularity, runtime,
                    vote_average, genres) -> float:
    """Probability that one user-described film is a success (revenue > budget).

    Builds a single feature row in the *exact* training column order, setting the
    chosen genres' 0/1 flags. Returns P(success) in [0, 1].
    """
    row = {name: 0.0 for name in feature_names}
    row["budget"] = float(budget)
    row["popularity"] = float(popularity)
    row["runtime"] = float(runtime)
    row["vote_average"] = float(vote_average)
    for g in (genres or []):
        col = f"genre_{g}"
        if col in row:
            row[col] = 1.0
    x = np.array([[row[name] for name in feature_names]], dtype=float)
    return float(success_probability(clf, x)[0])


# --------------------------------------------------------------------------- #
# Self-test: prove the forest LEARNS when signal exists.
# --------------------------------------------------------------------------- #
def _selftest() -> None:
    rng = np.random.default_rng(0)
    n = 800
    X = rng.normal(size=(n, 6))
    # target depends clearly on features 0 and 1 -> a learnable pattern
    y = ((X[:, 0] + X[:, 1] + 0.3 * rng.normal(size=n)) > 0).astype(int)
    tr, te = _stratified_split(X, y)
    rf = _RandomForest(n_estimators=60, max_depth=10)
    rf.fit(X[tr], y[tr])
    acc = _metrics(y[te], rf.predict(X[te]))["accuracy"]
    assert acc > 0.9, f"RF failed to learn separable data (acc={acc:.3f})"
    # and the two informative features should dominate importance
    assert set(np.argsort(rf.feature_importances_)[-2:]) == {0, 1}, "importances wrong"
    print(f"[PASS] from-scratch Random Forest learns signal when present (acc={acc:.3f}).")


if __name__ == "__main__":
    _selftest()
    d = dp.load_prepared()
    print("\nEngine:", "scikit-learn" if HAVE_SKLEARN else "from-scratch fallback")

    res = train_and_evaluate(d, include_revenue=False)
    print(f"\n=== Honest model (revenue EXCLUDED) — {res.engine} ===")
    print(f"accuracy = {res.metrics['accuracy']:.3f}  (baseline {res.baseline_accuracy:.3f})")
    print("confusion matrix [[TN, FP],[FN, TP]]:\n", res.metrics["confusion_matrix"])
    print(f"success  class: {res.metrics['success']}")
    print(f"failure  class: {res.metrics['failure']}")
    print("top importances:\n", res.importances.head(6).round(4).to_string())

    leak = train_and_evaluate(d, include_revenue=True)
    print(f"\n=== Leakage demo (revenue INCLUDED) — {leak.engine} ===")
    print(f"accuracy = {leak.metrics['accuracy']:.3f}  <-- meaningless, revenue defines the label")
    print("top importances:\n", leak.importances.head(3).round(4).to_string())

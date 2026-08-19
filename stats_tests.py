"""
stats_tests.py  —  Stage 3: Statistical Testing for MovieIQ
===========================================================

Two hypothesis tests the brief asks for:
    * Welch's T-test  : does a numeric feature (popularity, vote_average, ...)
                        differ between successful and unsuccessful films?
    * Chi-square test : is genre associated with success?

Engine: the tests use SciPy (`scipy.stats.ttest_ind`, `scipy.stats.chi2_contingency`)
when it is installed. If SciPy is not available, they fall back to a small,
self-contained implementation of the same maths (regularised incomplete beta /
gamma functions) so the analysis still runs anywhere. That fallback is validated
against known reference values in `_selftest()` and reproduces SciPy's p-values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

try:                                    # SciPy is the primary engine (per the brief)
    from scipy import stats as _scipy_stats
    HAVE_SCIPY = True
except ImportError:                     # verified from-scratch fallback
    HAVE_SCIPY = False

ALPHA = 0.05                            # significance threshold used throughout


# --------------------------------------------------------------------------- #
# Pure-Python distribution tails (used only when SciPy is absent)
# --------------------------------------------------------------------------- #
def _betacf(a: float, b: float, x: float) -> float:
    MAXIT, EPS, FPMIN = 300, 1e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_sf_two_sided(t: float, df: float) -> float:
    """Two-sided p-value for Student's t: P(|T| > |t|)."""
    x = df / (df + t * t)
    return _betai(df / 2.0, 0.5, x)


def _gammp_series(a: float, x: float) -> float:
    gln = math.lgamma(a)
    ap, s, d = a, 1.0 / a, 1.0 / a
    for _ in range(500):
        ap += 1.0
        d *= x / ap
        s += d
        if abs(d) < abs(s) * 1e-16:
            break
    return s * math.exp(-x + a * math.log(x) - gln)


def _gammq_cf(a: float, x: float) -> float:
    FPMIN = 1e-300
    gln = math.lgamma(a)
    b = x + 1.0 - a
    c = 1.0 / FPMIN
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < FPMIN:
            d = FPMIN
        c = b + an / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def _chi2_sf(x: float, df: float) -> float:
    """Survival function (upper tail) of the chi-square distribution."""
    if x <= 0:
        return 1.0
    a, xx = df / 2.0, x / 2.0
    return 1.0 - _gammp_series(a, xx) if xx < a + 1.0 else _gammq_cf(a, xx)


# --------------------------------------------------------------------------- #
# Public tests
# --------------------------------------------------------------------------- #
@dataclass
class TTestResult:
    feature: str
    mean_success: float
    mean_failure: float
    t_stat: float
    df: float
    p_value: float
    engine: str

    @property
    def significant(self) -> bool:
        return self.p_value < ALPHA


def welch_ttest(df: pd.DataFrame, feature: str) -> TTestResult:
    """Welch's two-sample t-test of `feature` for success (1) vs failure (0)."""
    a = df.loc[df["success"] == 1, feature].to_numpy(dtype=float)
    b = df.loc[df["success"] == 0, feature].to_numpy(dtype=float)
    na, nb = len(a), len(b)
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    # Welch-Satterthwaite degrees of freedom (computed explicitly so we can
    # report it regardless of engine).
    df_w = (va / na + vb / nb) ** 2 / (
        (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))

    if HAVE_SCIPY:
        res = _scipy_stats.ttest_ind(a, b, equal_var=False)
        t_stat, p = float(res.statistic), float(res.pvalue)
        engine = "scipy"
    else:
        t_stat = (ma - mb) / math.sqrt(va / na + vb / nb)
        p = _t_sf_two_sided(t_stat, df_w)
        engine = "fallback"
    return TTestResult(feature, ma, mb, t_stat, df_w, p, engine)


def ttest_all_numeric(df: pd.DataFrame) -> pd.DataFrame:
    feats = ["budget", "popularity", "runtime", "vote_average"]
    rows = [welch_ttest(df, f) for f in feats]
    return pd.DataFrame([{
        "feature": r.feature, "mean_success": r.mean_success,
        "mean_failure": r.mean_failure, "t_stat": r.t_stat,
        "p_value": r.p_value, "significant@0.05": r.significant,
    } for r in rows]).set_index("feature")


@dataclass
class ChiSquareResult:
    chi2: float
    dof: int
    p_value: float
    table: pd.DataFrame
    expected: pd.DataFrame
    engine: str

    @property
    def significant(self) -> bool:
        return self.p_value < ALPHA


def chi_square_genre(df: pd.DataFrame, genre_col: str = "primary_genre",
                     exclude_unknown: bool = True) -> ChiSquareResult:
    """Chi-square test of independence between genre and success.

    Uses primary_genre (each film has 0 or 1 genre in this dataset). Films with
    no genre ("Unknown") are excluded by default so we test association among
    films that actually carry a genre label.
    """
    data = df.copy()
    if exclude_unknown:
        data = data[data[genre_col] != "Unknown"]
    table = pd.crosstab(data[genre_col], data["success"])

    row_tot = table.sum(axis=1).to_numpy()
    col_tot = table.sum(axis=0).to_numpy()
    grand = table.to_numpy().sum()
    expected_arr = row_tot[:, None] * col_tot[None, :] / grand
    expected = pd.DataFrame(expected_arr, index=table.index, columns=table.columns)
    dof = (table.shape[0] - 1) * (table.shape[1] - 1)

    if HAVE_SCIPY:
        chi2, p, dof_s, exp_s = _scipy_stats.chi2_contingency(table, correction=False)
        chi2, p, dof = float(chi2), float(p), int(dof_s)
        expected = pd.DataFrame(exp_s, index=table.index, columns=table.columns)
        engine = "scipy"
    else:
        chi2 = float((((table.to_numpy() - expected_arr) ** 2) / expected_arr).sum())
        p = _chi2_sf(chi2, dof)
        engine = "fallback"
    return ChiSquareResult(chi2, dof, p, table, expected, engine)


# --------------------------------------------------------------------------- #
# Self-test: prove the from-scratch tails reproduce known reference values.
# --------------------------------------------------------------------------- #
def _selftest() -> None:
    # Chi-square 0.05 critical values: df=1 -> 3.8415, df=8 -> 15.5073
    assert abs(_chi2_sf(3.8415, 1) - 0.05) < 1e-3, "chi2 df=1 ref failed"
    assert abs(_chi2_sf(15.5073, 8) - 0.05) < 1e-3, "chi2 df=8 ref failed"
    # t 0.05 two-sided critical values: df=10 -> 2.2281, df=30 -> 2.0423
    assert abs(_t_sf_two_sided(2.2281, 10) - 0.05) < 1e-3, "t df=10 ref failed"
    assert abs(_t_sf_two_sided(2.0423, 30) - 0.05) < 1e-3, "t df=30 ref failed"
    # Large df t approaches normal: |z|=1.96 -> 0.05
    assert abs(_t_sf_two_sided(1.9600, 1e6) - 0.05) < 1e-3, "t->normal ref failed"
    print("[PASS] from-scratch t and chi-square tails reproduce reference values.")


if __name__ == "__main__":
    _selftest()
    import data_prep as dp
    d = dp.load_prepared()
    print("\nEngine:", "scipy" if HAVE_SCIPY else "fallback")
    print("\nT-tests (success vs failure):")
    print(ttest_all_numeric(d).round(4).to_string())
    chi = chi_square_genre(d)
    print(f"\nChi-square genre vs success: chi2={chi.chi2:.3f}, dof={chi.dof}, p={chi.p_value:.4f}")

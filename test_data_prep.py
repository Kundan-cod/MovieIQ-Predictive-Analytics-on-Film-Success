"""
test_data_prep.py  —  verification for the Stage 1 cleaning & parsing logic
===========================================================================

The real movies.csv happens to contain no missing values and no zeros in
budget/revenue, so the cleaning step removes nothing on the real data. That
could leave a reader wondering whether the handling logic actually works.

This script proves it does, without touching or altering the real dataset:
it builds a tiny controlled table with deliberately bad rows (budget = 0,
revenue = 0, a missing budget, a negative revenue) and confirms `clean_invalid`
removes exactly those and keeps the valid ones. It also checks the genre parser
on a range of inputs. Run:  python test_data_prep.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import data_prep as dp


def test_clean_invalid_removes_bad_rows() -> None:
    toy = pd.DataFrame({
        "title":   ["good_profit", "good_loss", "zero_budget", "zero_revenue", "missing_budget", "neg_revenue"],
        "budget":  [100.0,          100.0,       0.0,           100.0,          np.nan,           100.0],
        "revenue": [200.0,          50.0,        100.0,          0.0,            100.0,            -5.0],
    })
    print("BEFORE cleaning:")
    print(toy.to_string(index=False))

    clean, diag = dp.clean_invalid(toy)

    print("\nAFTER cleaning:")
    print(clean.to_string(index=False))
    print("\ndiagnostics:", diag)

    # Only the two genuinely valid rows (positive budget AND positive revenue) survive.
    assert list(clean["title"]) == ["good_profit", "good_loss"], "wrong rows kept"
    assert diag["rows_removed"] == 4, "should remove all 4 bad rows"
    assert diag["budget_zero_or_neg"] == 1 and diag["revenue_zero_or_neg"] == 2
    assert diag["budget_missing"] == 1
    print("\n[PASS] clean_invalid removes zero / negative / missing budget & revenue rows.")


def test_parse_genres() -> None:
    cases = {
        "[{'id': 18, 'name': 'Drama'}]": ["Drama"],
        "[{'id': 28, 'name': 'Action'}, {'id': 35, 'name': 'Comedy'}]": ["Action", "Comedy"],
        "[]": [],
        "": [],
        np.nan: [],
        "garbage-not-a-list": [],
    }
    for raw, expected in cases.items():
        got = dp.parse_genres(raw)
        assert got == expected, f"parse_genres({raw!r}) -> {got}, expected {expected}"
    print("[PASS] parse_genres handles single, multiple, empty, missing and malformed cells.")


if __name__ == "__main__":
    print("=" * 70)
    print("VERIFYING STAGE 1 CLEANING & PARSING LOGIC")
    print("=" * 70)
    test_clean_invalid_removes_bad_rows()
    print()
    test_parse_genres()
    print("\nALL CHECKS PASSED ✅")

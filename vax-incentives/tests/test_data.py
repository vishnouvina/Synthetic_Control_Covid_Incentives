"""Tests for the data / predictor construction (uses committed reference CSVs)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vaxinc import data as D


def test_reference_csvs_load():
    cov = D.load_covariates()
    inc = D.load_incentives()
    assert cov.shape[0] >= 50
    assert {"state", "t0", "category", "type"}.issubset(inc.columns)
    assert inc["t0"].notna().all()
    # no missing covariates in the curated set
    assert cov.isna().sum().sum() == 0


def test_predictor_matrix_alignment_and_standardization():
    # tiny synthetic panel
    dates = pd.date_range("2021-03-01", periods=60, freq="D")
    states = ["AA", "BB", "CC", "DD"]
    rng = np.random.default_rng(0)
    outcome = pd.DataFrame(rng.uniform(1, 5, size=(4, 60)), index=states, columns=dates)
    panel = D.Panel(outcome=outcome, population=pd.Series(1_000_000, index=states))
    cov = pd.DataFrame(
        {"population": [1e6] * 4, "median_income": [50000, 60000, 70000, 80000],
         "pct_urban": [0.5, 0.6, 0.7, 0.8]},
        index=states,
    )
    t0 = dates[40]
    X, cols = D.predictor_matrix(panel, cov, t0, dates[0], n_outcome_bins=3,
                                 covariate_cols=["median_income", "pct_urban"])
    assert list(X.index) == states
    assert any(c.startswith("pre_outcome_bin") for c in cols)
    assert "cov_median_income" in cols
    # standardized covariate ~ zero mean across states
    assert abs(X["cov_median_income"].mean()) < 1e-6


def test_predictor_matrix_requires_min_pre_period():
    dates = pd.date_range("2021-03-01", periods=10, freq="D")
    states = ["AA", "BB"]
    outcome = pd.DataFrame(1.0, index=states, columns=dates)
    panel = D.Panel(outcome=outcome, population=pd.Series(1_000_000, index=states))
    cov = pd.DataFrame({"population": [1e6, 1e6], "x": [1.0, 2.0]}, index=states)
    with pytest.raises(ValueError):
        D.predictor_matrix(panel, cov, dates[5], dates[0], n_outcome_bins=2,
                           covariate_cols=["x"])

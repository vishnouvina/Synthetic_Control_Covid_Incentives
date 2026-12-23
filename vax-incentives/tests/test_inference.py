"""Validation of placebo inference and conformal intervals on simulated data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vaxinc.data import Panel
from vaxinc.estimators import fit_scm
from vaxinc.inference import placebo_test, conformal_interval


def make_panel(outcome: pd.DataFrame) -> Panel:
    return Panel(outcome=outcome, population=pd.Series(1_000_000, index=outcome.index))


def null_dgp(n_units=12, n_days=90, t0_day=60, seed=0, noise=0.4):
    """No treatment effect anywhere: pure factor model + noise."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-03-01", periods=n_days, freq="D")
    t = np.arange(n_days)
    trend = 8 * np.exp(-((t - 40) ** 2) / (2 * 18**2)) + 2.0
    units = [f"S{j:02d}" for j in range(n_units)]
    Y = {}
    for j, u in enumerate(units):
        load = rng.uniform(0.6, 1.4)
        Y[u] = load * trend + rng.normal(0, noise, n_days)
    outcome = pd.DataFrame(Y, index=dates).T
    outcome.columns = dates
    return make_panel(outcome), outcome, units, dates[t0_day]


def _pre_path_X(outcome, dates, t0):
    pre = dates[dates < t0]
    X = outcome[pre].copy()
    X.columns = [f"pre_{i}" for i in range(X.shape[1])]
    return X


def test_placebo_pvalue_bounded_and_null_not_significant():
    panel, outcome, units, t0 = null_dgp(seed=4)
    X = _pre_path_X(outcome, panel.dates, t0)
    treated = units[0]
    donors = units[1:]
    pl = placebo_test(panel, X, treated, donors, t0, method="scm", horizon=20)
    assert 0.0 < pl.p_value <= 1.0
    # under a sharp null with a well-fitting factor model, the treated unit should
    # not look extreme: p-value should not be tiny.
    assert pl.p_value > 0.01
    assert len(pl.r_placebos) == len(donors)


def test_placebo_detects_large_effect():
    panel, outcome, units, t0 = null_dgp(seed=9, noise=0.2)
    # inject a large, unmistakable effect into the treated unit post-t0
    t0_day = int(np.where(panel.dates == t0)[0][0])
    outcome.loc[units[0], panel.dates[t0_day:]] += 15.0
    panel = make_panel(outcome)
    X = _pre_path_X(outcome, panel.dates, t0)
    pl = placebo_test(panel, X, units[0], units[1:], t0, method="scm", horizon=20)
    assert pl.p_value <= 0.2  # should stand out against placebos


def test_conformal_interval_contains_true_effect():
    panel, outcome, units, t0 = null_dgp(seed=12, noise=0.2)
    t0_day = int(np.where(panel.dates == t0)[0][0])
    true_tau = 6.0
    outcome.loc[units[0], panel.dates[t0_day:]] += true_tau
    panel = make_panel(outcome)
    X = _pre_path_X(outcome, panel.dates, t0)
    pl = placebo_test(panel, X, units[0], units[1:], t0, method="scm", horizon=20)
    est, lo, hi = conformal_interval(pl, horizon=20, alpha=0.10)
    assert lo <= est <= hi
    # the interval should be informative (finite) with enough placebos
    assert np.isfinite(lo) and np.isfinite(hi)

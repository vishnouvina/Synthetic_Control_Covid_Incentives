"""Validation of the estimators on simulated data with known ground truth."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vaxinc.data import Panel
from vaxinc.estimators import _simplex_qp, fit_scm, fit_ridge_scm, fit_sdid


def make_panel(outcome: pd.DataFrame) -> Panel:
    pop = pd.Series(1_000_000, index=outcome.index)
    return Panel(outcome=outcome, population=pop)


def factor_dgp(n_donors=20, n_days=100, t0_day=60, tau=5.0, seed=0, noise=0.3):
    """Treated counterfactual is an exact convex combination of donors (factor model).

    Returns (panel, X, treated, donors, t0, w_true, tau).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-03-01", periods=n_days, freq="D")
    t0 = dates[t0_day]
    # common trend: rise then fall
    t = np.arange(n_days)
    trend = 10 * np.exp(-((t - 45) ** 2) / (2 * 20**2)) + 2.0
    loadings = rng.uniform(0.5, 1.5, size=n_donors)
    donors = [f"D{j:02d}" for j in range(n_donors)]
    Y = {}
    for j, d in enumerate(donors):
        Y[d] = loadings[j] * trend + rng.normal(0, noise, n_days)
    w_true = rng.dirichlet(np.ones(n_donors))
    counterfactual = sum(w_true[j] * Y[donors[j]] for j in range(n_donors))
    treated_path = counterfactual.copy()
    treated_path[t0_day:] += tau  # known post-treatment effect
    Y = {"T": treated_path, **Y}
    outcome = pd.DataFrame(Y, index=dates).T
    outcome.columns = dates
    panel = make_panel(outcome)
    # predictors = full pre-treatment outcome path (ideal matching)
    pre_dates = dates[:t0_day]
    X = outcome[pre_dates].copy()
    X.columns = [f"pre_{i}" for i in range(X.shape[1])]
    return panel, X, "T", donors, t0, w_true, tau, trend, loadings


def test_simplex_qp_constraints():
    rng = np.random.default_rng(1)
    n = 15
    A = rng.normal(size=(n, n))
    H = A @ A.T
    f = rng.normal(size=n)
    w = _simplex_qp(H, f, n)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= -1e-9).all()
    assert (w <= 1 + 1e-9).all()


def test_scm_deterministic():
    panel, X, treated, donors, t0, *_ = factor_dgp(seed=3)
    a = fit_scm(panel, X, treated, donors, t0)
    b = fit_scm(panel, X, treated, donors, t0)
    pd.testing.assert_series_equal(a.weights, b.weights)
    np.testing.assert_allclose(a.y_synth, b.y_synth)


def test_scm_recovers_known_effect():
    panel, X, treated, donors, t0, w_true, tau, *_ = factor_dgp(tau=5.0, seed=7, noise=0.2)
    fit = fit_scm(panel, X, treated, donors, t0)
    post = fit.dates >= t0
    est = float(np.mean(fit.effect[post]))
    # pre-fit should be near-perfect (counterfactual is in the donor span)
    assert fit.pre_rmspe() < 0.5
    # recovered effect close to the true tau
    assert abs(est - tau) < 1.0


def test_scm_weights_simplex():
    panel, X, treated, donors, t0, *_ = factor_dgp(seed=11)
    fit = fit_scm(panel, X, treated, donors, t0)
    assert fit.weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert (fit.weights >= -1e-9).all()


def test_ridge_scm_runs_and_simplex():
    panel, X, treated, donors, t0, *_ = factor_dgp(seed=5)
    fit = fit_ridge_scm(panel, X, treated, donors, t0, ridge=1.0)
    assert fit.weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert fit.method == "ridge_scm"


def test_sdid_recovers_effect_with_fixed_effects():
    """SDID should difference out unit + time fixed effects and recover tau."""
    rng = np.random.default_rng(2)
    n_donors, n_days, t0_day, tau = 15, 80, 50, 4.0
    dates = pd.date_range("2021-03-01", periods=n_days, freq="D")
    t0 = dates[t0_day]
    alpha = rng.normal(0, 2, n_donors + 1)  # unit FE
    gamma = np.linspace(0, 6, n_days) + rng.normal(0, 0.3, n_days)  # time FE
    donors = [f"D{j:02d}" for j in range(n_donors)]
    Y = {}
    for j, d in enumerate(donors):
        Y[d] = alpha[j + 1] + gamma + rng.normal(0, 0.2, n_days)
    t_path = alpha[0] + gamma + rng.normal(0, 0.2, n_days)
    t_path[t0_day:] += tau
    Y = {"T": t_path, **Y}
    outcome = pd.DataFrame(Y, index=dates).T
    outcome.columns = dates
    panel = make_panel(outcome)
    fit = fit_sdid(panel, "T", donors, t0)
    post = fit.dates >= t0
    est = float(np.mean(fit.effect[post]))
    assert abs(est - tau) < 1.0

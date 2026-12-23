"""Synthetic-control estimators.

All estimators share a deterministic simplex-constrained quadratic-program
solver (SLSQP with analytic gradient, uniform start). Unlike the original
notebooks there is *no* random initialization and *no* nested optimization of
the predictor weights V: V is fixed a priori (inverse-variance across donors,
a standard stable choice), which removes the overfitting and the
non-reproducibility of the original approach.

Estimators
----------
- ``fit_scm``: canonical synthetic control (Abadie & Gardeazabal 2003).
- ``fit_ridge_scm``: SCM + ridge penalty on the unit weights (a lightweight
  ridge-augmented SCM in the spirit of Ben-Michael et al. 2021); improves
  pre-treatment fit stability with many donors.
- ``fit_sdid``: synthetic difference-in-differences (Arkhangelsky et al. 2021,
  AER), which combines unit and time weights and is typically more robust than
  SCM when the pre-period is short.

Each returns a ``FitResult`` with the donor weights, the synthetic outcome path
over the full panel, the post-treatment effect path, and the pre-treatment MSPE.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass
class FitResult:
    treated: str
    donors: list[str]
    weights: pd.Series  # index=donor, values=weight (sums to 1)
    dates: pd.DatetimeIndex
    y_treated: np.ndarray  # outcome path over all dates
    y_synth: np.ndarray  # synthetic outcome path over all dates
    t0: pd.Timestamp
    method: str
    pre_mspe: float = field(init=False)
    effect: np.ndarray = field(init=False)  # y_treated - y_synth over all dates

    def __post_init__(self) -> None:
        self.effect = self.y_treated - self.y_synth
        pre = self.dates < self.t0
        self.pre_mspe = float(np.mean(self.effect[pre] ** 2))

    def post_effect(self, horizon: int | None = None) -> pd.Series:
        post = self.dates >= self.t0
        e = pd.Series(self.effect[post], index=self.dates[post])
        return e.iloc[:horizon] if horizon else e

    def pre_rmspe(self) -> float:
        return float(np.sqrt(self.pre_mspe))

    def post_rmspe(self, horizon: int | None = None) -> float:
        e = self.post_effect(horizon)
        return float(np.sqrt(np.mean(e**2)))


def _simplex_qp(H: np.ndarray, f: np.ndarray, n: int) -> np.ndarray:
    """Minimize 0.5 w'H w + f'w subject to sum(w)=1, 0<=w<=1. Deterministic.

    A tiny relative jitter is added to the diagonal so H is positive definite
    even when predictors are collinear or donors outnumber predictors (the
    canonical-SCM case). This guarantees a unique solution and fast, stable
    convergence without materially changing the optimum.
    """
    H = np.asarray(H, dtype=float)
    f = np.asarray(f, dtype=float)
    # symmetrize for numerical safety
    H = (H + H.T) / 2.0
    scale = float(np.trace(H)) / max(n, 1)
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    H = H + np.eye(n) * (1e-8 * scale + 1e-10)

    def obj(w: np.ndarray) -> float:
        return 0.5 * w @ H @ w + f @ w

    def grad(w: np.ndarray) -> np.ndarray:
        return H @ w + f

    w0 = np.full(n, 1.0 / n)
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)}]
    res = minimize(
        obj,
        w0,
        jac=grad,
        bounds=[(0.0, 1.0)] * n,
        constraints=cons,
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    w = np.clip(res.x, 0.0, 1.0)
    s = w.sum()
    return w / s if s > 0 else w0


def _outcome_matrix(panel, states: list[str]) -> tuple[np.ndarray, pd.DatetimeIndex]:
    sub = panel.outcome.reindex(states)
    return sub.to_numpy(dtype=float), pd.DatetimeIndex(sub.columns)


def fit_scm(
    panel,
    X: pd.DataFrame,
    treated: str,
    donors: list[str],
    t0: pd.Timestamp,
    v: np.ndarray | None = None,
    ridge: float = 0.0,
    method: str = "scm",
) -> FitResult:
    """Canonical (optionally ridge-penalized) synthetic control.

    Parameters
    ----------
    panel : Panel with the outcome matrix (states x dates).
    X : predictor matrix (states x K), rows aligned with panel.outcome.index.
    treated : treated state code.
    donors : list of donor state codes.
    t0 : intervention date.
    v : optional predictor weights (length K). Default = inverse variance of each
        predictor across donors (stable, standard). Must be non-negative.
    ridge : ridge penalty on ||w||^2 (0 = canonical SCM).
    method : label stored on the result.
    """
    states = [treated] + list(donors)
    Y, dates = _outcome_matrix(panel, states)
    Xa = X.reindex(states).to_numpy(dtype=float)
    x1 = Xa[0]
    X0 = Xa[1:]
    n_don = X0.shape[0]

    if v is None:
        var = X0.var(axis=0, ddof=0)
        var[var == 0] = 1.0
        v = 1.0 / var
    v = np.asarray(v, dtype=float)
    v = np.clip(v, 0.0, None)
    if v.sum() == 0:
        v = np.ones_like(v)
    v = v / v.sum()

    # QP: min (x1 - X0'w)' V (x1 - X0'w) + ridge*||w||^2  s.t. simplex
    # expand: w' (X0 V X0') w - 2 x1' V X0' w + const + ridge w'w
    Xv = X0 * v  # scale columns by v
    H = 2.0 * (Xv @ X0.T) + 2.0 * ridge * np.eye(n_don)
    f = -2.0 * (Xv @ x1)
    w = _simplex_qp(H, f, n_don)

    y_treated = Y[0]
    y_synth = w @ Y[1:]
    return FitResult(
        treated=treated,
        donors=list(donors),
        weights=pd.Series(w, index=donors),
        dates=dates,
        y_treated=y_treated,
        y_synth=y_synth,
        t0=pd.Timestamp(t0),
        method=method,
    )


def fit_ridge_scm(panel, X, treated, donors, t0, v=None, ridge: float = 1.0) -> FitResult:
    """SCM with a ridge penalty on the unit weights (ridge-augmented lite)."""
    return fit_scm(panel, X, treated, donors, t0, v=v, ridge=ridge, method="ridge_scm")


def fit_sdid(
    panel,
    treated: str,
    donors: list[str],
    t0: pd.Timestamp,
    unit_ridge: float = 1e-3,
    time_ridge: float = 1e-3,
) -> FitResult:
    """Synthetic difference-in-differences (Arkhangelsky et al. 2021).

    Computes unit weights (match treated pre-outcomes) and time weights (make
    the pre-period resemble the post-period for controls), then a weighted
    difference-in-differences. Returns a FitResult whose ``y_synth`` is the
    SDID-implied counterfactual path for the treated unit:
        y_synth[t] = sum_j w_j Y[j,t] + (pre-gap adjustment)
    so that ``effect = y_treated - y_synth`` equals the SDID estimate post-t0
    and ~0 (by construction of the time weights) pre-t0 on average.
    """
    states = [treated] + list(donors)
    Y, dates = _outcome_matrix(panel, states)
    dates = pd.DatetimeIndex(dates)
    pre = np.where(dates < t0)[0]
    post = np.where(dates >= t0)[0]
    if len(pre) < 4 or len(post) < 1:
        raise ValueError("SDID needs >=4 pre and >=1 post periods")
    n_don = len(donors)
    T_pre = len(pre)

    y1 = Y[0]
    Y0 = Y[1:]  # donors x T

    # --- unit weights: match treated pre-outcome path ---
    # min_w sum_{t in pre} (y1[t] - Y0[:,t]'w)^2 + unit_ridge*||w||^2  s.t. simplex
    Y0pre = Y0[:, pre]  # donors x T_pre
    y1pre = y1[pre]
    H = 2.0 * (Y0pre @ Y0pre.T) + 2.0 * unit_ridge * np.eye(n_don)
    f = -2.0 * (Y0pre @ y1pre)
    w = _simplex_qp(H, f, n_don)

    # --- time weights: make pre look like post for the *weighted control* ---
    # control weighted outcome path:
    cpath = w @ Y0  # length T
    # target: average post value of the weighted control
    post_mean = cpath[post].mean()
    # min_l sum_{t in pre} (cpath[t] - l-weighted...) -> standard SDID time weights:
    # min over lambda (simplex on pre periods) of (sum_t lambda_t cpath[t] - post_mean)^2
    # solved as QP in lambda (T_pre dims)
    cpre = cpath[pre]
    Ht = 2.0 * np.outer(cpre, cpre) + 2.0 * time_ridge * np.eye(T_pre)
    ft = -2.0 * post_mean * cpre
    lam = _simplex_qp(Ht, ft, T_pre)

    # --- SDID counterfactual for the treated unit ---
    # weighted pre-gap (using time weights) and post-gap (using unit weights)
    synth = w @ Y0  # synthetic control path (unit weights only)
    pre_gap = y1[pre] - synth[pre]
    # time-weighted average pre-gap:
    avg_pre_gap = float(lam @ pre_gap)
    # counterfactual = synthetic control path shifted so that the (time-weighted)
    # pre-gap is removed: y_synth[t] = synth[t] + avg_pre_gap
    # Then effect[t] = y1[t] - y_synth[t]; pre-t0 this is pre_gap - avg_pre_gap
    # (mean ~0 by construction), post-t0 it is the SDID estimate.
    y_synth = synth + avg_pre_gap

    return FitResult(
        treated=treated,
        donors=list(donors),
        weights=pd.Series(w, index=donors),
        dates=dates,
        y_treated=y1,
        y_synth=y_synth,
        t0=pd.Timestamp(t0),
        method="sdid",
    )


ESTIMATORS = {
    "scm": fit_scm,
    "ridge_scm": fit_ridge_scm,
    "sdid": fit_sdid,
}


def run_estimator(name: str, panel, X, treated, donors, t0, **kwargs) -> FitResult:
    """Dispatch to an estimator by name."""
    fn = ESTIMATORS[name]
    if name == "sdid":
        return fn(panel, treated, donors, t0, **kwargs)
    return fn(panel, X, treated, donors, t0, **kwargs)

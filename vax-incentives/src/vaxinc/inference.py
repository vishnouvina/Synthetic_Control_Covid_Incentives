"""Inference for synthetic-control estimates.

Two complementary tools, both done *correctly* (unlike the original report):

1. **Placebo / permutation p-values** (Abadie et al. 2010). For a treated unit
   with intervention date ``t0``, every donor is re-run through the *entire*
   estimator as a pseudo-treated unit at the *same* ``t0``. The post/pre RMSPE
   ratio ``r = RMSPE_post / RMSPE_pre`` is computed for the treated unit and for
   each placebo; the p-value is the share of placebos whose ratio is at least as
   large as the treated unit's. The original report instead reused the treated
   states' predictions and applied a single foreign t0 (Illinois) to all
   placebos, which is not a valid permutation distribution.

2. **Conformal intervals** (Chernozhukov, Wüthrich & Zhu 2021). The distribution
   of placebo post-treatment gaps approximates the sampling uncertainty of the
   treated unit's gap under the null of no effect; inverting it yields an
   approximate (1-alpha) interval for the effect.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .estimators import FitResult, run_estimator


@dataclass
class PlaceboResult:
    treated: str
    t0: pd.Timestamp
    method: str
    r_treated: float
    r_placebos: pd.Series  # index=donor, values=post/pre RMSPE ratio
    p_value: float
    treated_fit: FitResult
    placebo_fits: dict[str, FitResult]


def _rmspe_ratio(fit: FitResult, horizon: int | None = None) -> float:
    pre = fit.pre_rmspe()
    post = fit.post_rmspe(horizon)
    return post / pre if pre > 0 else np.inf


def placebo_test(
    panel,
    X,
    treated: str,
    donors: list[str],
    t0: pd.Timestamp,
    method: str = "scm",
    horizon: int | None = None,
    max_placebos: int | None = None,
    **kwargs,
) -> PlaceboResult:
    """Run a correct placebo/permutation test for one treated unit.

    Each donor is re-estimated as a pseudo-treated unit at the same ``t0``.
    """
    treated_fit = run_estimator(method, panel, X, treated, donors, t0, **kwargs)
    r_treated = _rmspe_ratio(treated_fit, horizon)

    use_donors = list(donors)
    if max_placebos is not None:
        use_donors = use_donors[:max_placebos]

    r_placebos: dict[str, float] = {}
    placebo_fits: dict[str, FitResult] = {}
    for d in use_donors:
        # pseudo-treated = d; its donors = treated + all other donors (exclude d)
        pseudo_donors = [treated] + [x for x in donors if x != d]
        try:
            fit_d = run_estimator(method, panel, X, d, pseudo_donors, t0, **kwargs)
        except Exception:
            continue
        placebo_fits[d] = fit_d
        r_placebos[d] = _rmspe_ratio(fit_d, horizon)

    r_ps = pd.Series(r_placebos)
    # p = (1 + #{placebo r >= treated r}) / (1 + #placebos)
    n_ge = int((r_ps >= r_treated).sum())
    p_value = (1.0 + n_ge) / (1.0 + len(r_ps))
    return PlaceboResult(
        treated=treated,
        t0=pd.Timestamp(t0),
        method=method,
        r_treated=r_treated,
        r_placebos=r_ps,
        p_value=p_value,
        treated_fit=treated_fit,
        placebo_fits=placebo_fits,
    )


def conformal_interval(
    placebo: PlaceboResult,
    horizon: int | None = None,
    alpha: float = 0.10,
) -> tuple[float, float, float]:
    """Approximate (1-alpha) conformal interval for the average post effect.

    Returns (point_estimate, lower, upper) for the treated unit's mean
    post-treatment gap over ``horizon`` days, using the distribution of placebo
    mean post gaps. Under exchangeability the treated gap is a draw from the
    same distribution as the placebo gaps under the null, so the interval is
    point +/- the (1-alpha) quantile of |placebo gaps - their center|.
    """
    est = float(placebo.treated_fit.post_effect(horizon).mean())
    gaps = []
    for fit in placebo.placebo_fits.values():
        gaps.append(float(fit.post_effect(horizon).mean()))
    gaps = np.asarray(gaps, dtype=float)
    if len(gaps) < 5:
        return est, np.nan, np.nan
    center = np.median(gaps)
    dev = np.abs(gaps - center)
    q = np.quantile(dev, 1.0 - alpha)
    return est, est - q, est + q


def bh_qvalues(pvals: pd.Series) -> pd.Series:
    """Benjamini-Hochberg FDR q-values for a set of p-values.

    With many treated units (and several estimators) some small p-values arise
    by chance; q-values control the false-discovery rate across the family.
    """
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    # enforce monotonicity from the top down
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n)
    out[order] = q
    return pd.Series(out, index=pvals.index)


def summarize_placebos(results: list[PlaceboResult]) -> pd.DataFrame:
    """Tidy summary table across treated units."""
    rows = []
    for r in results:
        rows.append(
            {
                "state": r.treated,
                "t0": r.t0.date().isoformat(),
                "method": r.method,
                "pre_rmspe": r.treated_fit.pre_rmspe(),
                "post_rmspe": r.treated_fit.post_rmspe(),
                "r_ratio": r.r_treated,
                "p_value": r.p_value,
                "n_placebos": len(r.r_placebos),
            }
        )
    return pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)

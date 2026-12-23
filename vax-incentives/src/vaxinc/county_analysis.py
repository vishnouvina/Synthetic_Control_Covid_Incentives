"""County-level analysis: per-county synthetic control with matched donor pools.

Design choices (documented, replacing the original's ad-hoc approach):
- **Treated counties** are counties whose state adopted an incentive; each inherits
  its state's ``t0``. **Donors** are counties in never-treated states.
- **Donor pool** per treated county = K nearest never-treated counties by
  standardized covariate distance (log population, 2020 GOP share, CCVI) — a
  principled match on confounders that keeps the QP small and fast.
- **Point estimates** (SCM + SDID) are computed for *all* treated counties.
- **Placebo inference** (permutation p-value + conformal interval) is run on a
  stratified subsample of treated counties (full placebo for ~1,000 counties x
  K donors is compute-prohibitive — the exact wall the original hit).
- **Heterogeneity** of point estimates is summarized by state, population tertile,
  CCVI tertile and GOP-share tertile.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import county as C
from . import data as D
from . import inference as INF
from .estimators import run_estimator

COUNTY_COV_COLS = ["log_population", "gop_share_2020", "ccvi_comp"]


def _subsample_by_population(fips_list, cov, n):
    """Pick up to n counties spread across the population distribution."""
    if len(fips_list) <= n:
        return list(fips_list)
    pop = cov["population"].reindex(fips_list).to_numpy(dtype=float)
    order = np.argsort(pop)
    idx = np.linspace(0, len(order) - 1, n).round().astype(int)
    return [fips_list[i] for i in order[idx]]


def run_county(cfg: dict, out_dir: Path, force_fetch: bool = False) -> None:
    out_dir = Path(out_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    p = cfg["panel"]
    a = cfg["analysis"]
    ccfg = cfg.get("county", {})

    print("[county] building panel + covariates ...")
    panel, county_state = C.build_county_panel(
        start=p["start"], end=p["end"], freq=p.get("freq", "W"), force=force_fetch)
    cov = C.build_county_covariates(panel, force=force_fetch)
    print(f"        {panel.outcome.shape[0]} counties x {panel.outcome.shape[1]} periods")

    inc = D.load_incentives()
    state_t0 = inc.set_index("state")["t0"]
    treated_states = set(inc["state"])
    all_fips = list(panel.outcome.index)
    treated_fips = [f for f in all_fips if county_state.get(f) in treated_states]
    control_fips = [f for f in all_fips if county_state.get(f) not in treated_states]
    print(f"        treated counties={len(treated_fips)}  control counties={len(control_fips)}")

    horizon = a["post_horizon_periods"]
    pre_start = pd.Timestamp(p["start"])
    n_bins = a["n_outcome_bins"]
    k = ccfg.get("donor_pool_size", 25)
    methods = ccfg.get("estimators", ["scm", "sdid"])
    placebo_per_state = ccfg.get("placebo_per_state", 6)
    max_placebos = ccfg.get("max_placebos", 15)
    alpha = a["alpha"]

    # group treated counties by state (shared t0 -> shared predictor matrix)
    by_state: dict[str, list[str]] = {}
    for f in treated_fips:
        by_state.setdefault(county_state[f], []).append(f)

    point_rows = []
    inf_rows = []
    X_cache: dict[str, pd.DataFrame] = {}
    fit_cache: dict[tuple[str, str], object] = {}

    print("[county] fitting point estimates (all treated counties) ...")
    for st, fips_list in sorted(by_state.items()):
        t0 = pd.Timestamp(state_t0[st])
        try:
            X, _ = D.predictor_matrix(panel, cov, t0, pre_start,
                                      n_outcome_bins=n_bins, covariate_cols=COUNTY_COV_COLS)
        except ValueError as e:
            print(f"        skip {st}: {e}")
            continue
        X_cache[st] = X
        # donor pools (matched) per county
        pools = {f: C.matched_donor_pool(f, control_fips, cov, k=k) for f in fips_list}
        for f in fips_list:
            donors = pools[f]
            if len(donors) < 5:
                continue
            for m in methods:
                try:
                    fit = run_estimator(m, panel, X, f, donors, t0)
                except Exception:
                    continue
                eff = fit.post_effect(horizon)
                point_rows.append({
                    "fips": f, "state": st, "method": m, "t0": t0.date().isoformat(),
                    "avg_post_effect": float(eff.mean()),
                    "pre_rmspe": fit.pre_rmspe(),
                    "n_donors": len(donors),
                })
                fit_cache[(m, f)] = fit
        print(f"        {st}: {len(fips_list)} counties done")

    points = pd.DataFrame(point_rows)
    points.to_csv(out_dir / "county_effects.csv", index=False)
    print(f"        wrote county_effects.csv ({len(points)} rows)")

    # ---- placebo inference on a stratified subsample ----
    print("[county] placebo inference on subsample ...")
    for st, fips_list in sorted(by_state.items()):
        if st not in X_cache:
            continue
        t0 = pd.Timestamp(state_t0[st])
        X = X_cache[st]
        sub = _subsample_by_population(fips_list, cov, placebo_per_state)
        for f in sub:
            donors = C.matched_donor_pool(f, control_fips, cov, k=k)
            if len(donors) < 5:
                continue
            for m in methods:
                try:
                    pl = INF.placebo_test(panel, X, f, donors, t0, method=m,
                                          horizon=horizon, max_placebos=max_placebos)
                    est, lo, hi = INF.conformal_interval(pl, horizon=horizon, alpha=alpha)
                except Exception as e:
                    print(f"        placebo fail {f} {m}: {e}")
                    continue
                inf_rows.append({
                    "fips": f, "state": st, "method": m, "t0": t0.date().isoformat(),
                    "avg_post_effect": est, "ci_lower": lo, "ci_upper": hi,
                    "p_value": pl.p_value, "pre_rmspe": pl.treated_fit.pre_rmspe(),
                    "n_placebos": len(pl.r_placebos),
                })
    infer = pd.DataFrame(inf_rows)
    if len(infer):
        infer["q_value"] = np.nan
        for m, idx in infer.groupby("method").groups.items():
            infer.loc[idx, "q_value"] = INF.bh_qvalues(infer.loc[idx, "p_value"])
    infer.to_csv(out_dir / "county_inference.csv", index=False)
    print(f"        wrote county_inference.csv ({len(infer)} rows)")

    # ---- heterogeneity of point estimates ----
    print("[county] heterogeneity summary ...")
    het = _heterogeneity(points, cov, county_state)
    het.to_csv(out_dir / "county_heterogeneity.csv", index=False)
    print(het.round(3).to_string(index=False))

    # ---- figures ----
    _county_figures(points, infer, cov, out_dir)


def _norm_fips_col(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fips"] = (df["fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5))
    return df


def _with_cov(points: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """Join point estimates to county covariates on normalized FIPS (dtype-safe)."""
    df = _norm_fips_col(points)
    c = cov.copy()
    c.index = c.index.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    keep = [c_ for c_ in ["population", "log_population", "ccvi_comp", "gop_share_2020"] if c_ in c.columns]
    return df.merge(c[keep], left_on="fips", right_index=True, how="left")


def _tertile(s) -> pd.Series:
    s = pd.Series(s)
    try:
        return pd.qcut(s, 3, labels=["low", "mid", "high"], duplicates="drop")
    except Exception:
        return pd.Series("all", index=s.index)


def _heterogeneity(points: pd.DataFrame, cov: pd.DataFrame, county_state: pd.Series) -> pd.DataFrame:
    if points.empty:
        return pd.DataFrame()
    df = _with_cov(points, cov)
    df["pop_tertile"] = _tertile(df["population"]).to_numpy()
    df["ccvi_tertile"] = _tertile(df["ccvi_comp"]).to_numpy()
    df["gop_tertile"] = _tertile(df["gop_share_2020"]).to_numpy()

    rows = []

    def add(group_col):
        g = df.groupby(["method", group_col], observed=True)["avg_post_effect"]
        for (m, lvl), s in g:
            rows.append({"method": m, "group": group_col, "level": str(lvl),
                         "n_counties": len(s), "mean_effect": s.mean(),
                         "median_effect": s.median(), "share_positive": (s > 0).mean()})

    for col in ["state", "pop_tertile", "ccvi_tertile", "gop_tertile"]:
        add(col)
    for m, s in df.groupby("method")["avg_post_effect"]:
        rows.append({"method": m, "group": "overall", "level": "all",
                     "n_counties": len(s), "mean_effect": s.mean(),
                     "median_effect": s.median(), "share_positive": (s > 0).mean()})
    return pd.DataFrame(rows)


def _county_figures(points, infer, cov, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if points.empty:
        return
    df = _with_cov(points, cov)
    df["pop_tertile"] = _tertile(df["population"]).to_numpy()
    df["ccvi_tertile"] = _tertile(df["ccvi_comp"]).to_numpy()

    methods = sorted(df["method"].unique())
    levels = ["low", "mid", "high"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title in [(axes[0], "pop_tertile", "by population tertile"),
                           (axes[1], "ccvi_tertile", "by CCVI vulnerability tertile")]:
        data, labels = [], []
        for m in methods:
            for lvl in levels:
                d = df[(df["method"] == m) & (df[col] == lvl)]["avg_post_effect"].dropna()
                if len(d):
                    data.append(d.to_numpy())
                    labels.append(f"{m}\n{lvl}")
        if data:
            ax.boxplot(data, showfliers=False)
            ax.set_xticks(range(1, len(labels) + 1))
            ax.set_xticklabels(labels, fontsize=7)
        ax.axhline(0, color="k", ls="--", lw=0.8)
        ax.set_title(f"county effect (pp) {title}")
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "county_heterogeneity.png", dpi=130)
    plt.close(fig)

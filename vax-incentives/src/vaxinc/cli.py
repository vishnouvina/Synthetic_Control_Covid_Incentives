"""End-to-end state-level analysis CLI.

Usage:
    python -m vaxinc.cli --config configs/default.yaml

Runs every treated state through the chosen estimators, computes correct
placebo p-values and conformal intervals, and writes result tables + figures
under ``report/``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import data as D
from . import inference as INF
from .estimators import run_estimator
from . import plotting

PACKAGE_DIR = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PACKAGE_DIR / "configs" / "default.yaml"))
    ap.add_argument("--level", choices=["state", "county"], default="state")
    ap.add_argument("--force-fetch", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)

    out_dir = PACKAGE_DIR / cfg.get("out_dir", "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)

    if args.level == "county":
        from .county_analysis import run_county
        run_county(cfg, out_dir, force_fetch=args.force_fetch)
        return

    print("[1/5] building outcome panel from CDC ...")
    panel = D.build_state_panel(
        start=cfg["panel"]["start"],
        end=cfg["panel"]["end"],
        smooth_days=cfg["panel"].get("smooth_days", 7),
        outcome=cfg["panel"].get("outcome", "cumulative"),
        freq=cfg["panel"].get("freq", "W"),
        force=args.force_fetch,
    )
    print(f"      panel: {panel.outcome.shape[0]} states x {panel.outcome.shape[1]} days "
          f"({panel.dates[0].date()} -> {panel.dates[-1].date()})")

    cov = D.load_covariates()
    inc = D.load_incentives()
    treated_states = [s for s in inc["state"] if s in panel.outcome.index]
    all_states = list(panel.outcome.index)
    # clean control group: states that never adopted an incentive in the window
    never_treated = [s for s in all_states if s not in set(inc["state"])]
    print(f"      treated={len(treated_states)}  never-treated donors={len(never_treated)}")

    outcome_kind = cfg["panel"].get("outcome", "cumulative")
    unit = "pp" if outcome_kind == "cumulative" else "per100k/day"
    methods = cfg["estimators"]
    horizon = cfg["analysis"]["post_horizon_periods"]
    pre_start = pd.Timestamp(cfg["panel"]["start"])
    alpha = cfg["analysis"]["alpha"]
    max_placebos = cfg["analysis"].get("max_placebos")

    print("[2/5] fitting estimators + placebo tests ...")
    all_summary = []
    fits_store: dict[tuple[str, str], object] = {}
    placebo_store: dict[tuple[str, str], object] = {}
    conf_rows = []

    for method in methods:
        for _, row in inc.iterrows():
            s = row["state"]
            if s not in panel.outcome.index:
                continue
            t0 = pd.Timestamp(row["t0"])
            donors = [d for d in never_treated if d != s]
            try:
                X, _ = D.predictor_matrix(
                    panel, cov, t0, pre_start,
                    n_outcome_bins=cfg["analysis"]["n_outcome_bins"],
                )
            except ValueError as e:
                print(f"      skip {s} ({method}): {e}")
                continue
            try:
                pl = INF.placebo_test(
                    panel, X, s, donors, t0, method=method,
                    horizon=horizon, max_placebos=max_placebos,
                )
            except Exception as e:
                print(f"      fail {s} ({method}): {e}")
                continue
            fits_store[(method, s)] = pl.treated_fit
            placebo_store[(method, s)] = pl
            est, lo, hi = INF.conformal_interval(pl, horizon=horizon, alpha=alpha)
            conf_rows.append({
                "state": s, "method": method, "t0": t0.date().isoformat(),
                "type": row["type"], "unit": unit,
                "avg_post_effect": est,
                "ci_lower": lo, "ci_upper": hi,
                "p_value": pl.p_value,
                "pre_rmspe": pl.treated_fit.pre_rmspe(),
            })
            print(f"      {method:10s} {s}  p={pl.p_value:.3f}  "
                  f"effect={est:+.2f} [{lo:+.2f},{hi:+.2f}] {unit}")

    print("[3/5] writing tables ...")
    conf = pd.DataFrame(conf_rows)
    # FDR q-values within each estimator family (multiple-comparison control)
    conf["q_value"] = np.nan
    for method, idx in conf.groupby("method").groups.items():
        conf.loc[idx, "q_value"] = INF.bh_qvalues(conf.loc[idx, "p_value"])
    conf.to_csv(out_dir / "effects_summary.csv", index=False)

    # placebo ratio summary per method
    sum_rows = []
    for (method, s), pl in placebo_store.items():
        sum_rows.append({
            "state": s, "method": method, "t0": pl.t0.date().isoformat(),
            "pre_rmspe": pl.treated_fit.pre_rmspe(),
            "post_rmspe": pl.treated_fit.post_rmspe(horizon),
            "r_ratio": pl.r_treated, "p_value": pl.p_value,
            "n_placebos": len(pl.r_placebos),
        })
    pd.DataFrame(sum_rows).to_csv(out_dir / "placebo_summary.csv", index=False)

    print("[4/5] writing figures ...")
    fit_ylabel = ("cumulative first-dose coverage (%)" if outcome_kind == "cumulative"
                  else "daily first doses per 100k (7d avg)")
    gap_ylabel = "gap (actual - synthetic), pp" if outcome_kind == "cumulative" else "gap (actual - synthetic), per 100k/day"
    for (method, s), fit in fits_store.items():
        pl = placebo_store[(method, s)]
        plotting.plot_fit(fit, horizon, out_dir / "figures" / f"fit_{method}_{s}.png", ylabel=fit_ylabel)
        plotting.plot_placebo_gaps(pl, horizon, out_dir / "figures" / f"placebo_{method}_{s}.png", ylabel=gap_ylabel)
    if len(conf):
        plotting.plot_effect_forest(conf, out_dir / "figures" / "effects_forest.png", unit=unit)

    print("[5/5] done. results in", out_dir)
    # concise stdout summary
    if len(conf):
        cols = ["state", "method", "avg_post_effect", "ci_lower", "ci_upper", "p_value", "q_value"]
        print(conf[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

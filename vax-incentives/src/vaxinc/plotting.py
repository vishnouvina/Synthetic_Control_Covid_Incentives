"""Figures for the state-level analysis."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_fit(fit, horizon: int | None, path: Path, ylabel: str = "outcome") -> None:
    dates = fit.dates
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(dates, fit.y_treated, label=f"{fit.treated} (actual)", lw=2)
    ax.plot(dates, fit.y_synth, label="synthetic", lw=2, ls="--")
    ax.axvline(fit.t0, color="k", ls=":", label=f"t0={fit.t0.date()}")
    top = fit.weights.sort_values(ascending=False).head(5)
    wtxt = ", ".join(f"{k}:{v:.2f}" for k, v in top.items())
    ax.set_title(f"{fit.treated} — {fit.method}  (pre-RMSPE={fit.pre_rmspe():.2f})\ntop donors: {wtxt}")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_placebo_gaps(plac, horizon: int | None, path: Path, ylabel: str = "gap") -> None:
    fit = plac.treated_fit
    post = fit.dates >= fit.t0
    dates = fit.dates[post]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for d, f in plac.placebo_fits.items():
        e = f.effect[post]
        ax.plot(dates, e, color="0.7", lw=0.7, alpha=0.6)
    ax.plot(dates, fit.effect[post], color="crimson", lw=2.2, label=f"{plac.treated} gap")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"{plac.treated} — {plac.method} placebo gaps  (p={plac.p_value:.3f})")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_effect_forest(conf: pd.DataFrame, path: Path, unit: str = "pp") -> None:
    d = conf.dropna(subset=["ci_lower", "ci_upper"]).copy()
    if d.empty:
        return
    d = d.sort_values("avg_post_effect")
    labels = d["state"] + " (" + d["method"] + ")"
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(d))))
    ax.errorbar(
        d["avg_post_effect"], y,
        xerr=[d["avg_post_effect"] - d["ci_lower"], d["ci_upper"] - d["avg_post_effect"]],
        fmt="o", color="navy", ecolor="0.6", capsize=3,
    )
    ax.axvline(0, color="k", ls="--", lw=0.8)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlabel(f"avg post-t0 effect ({unit}, 90% conformal CI)")
    ax.set_title("Estimated incentive effects by state")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

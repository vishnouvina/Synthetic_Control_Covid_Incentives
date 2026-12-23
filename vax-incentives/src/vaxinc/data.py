"""Data loading and panel construction.

Outcome panel is fetched fresh from the CDC Socrata API (dataset
``rh2h-3yt2``, "COVID-19 Vaccination Trends in the United States, National and
Jurisdiction") and cached under ``data/raw/`` (gitignored). The default outcome
is *cumulative first-dose coverage (%)* — smooth and monotonic, so synthetic
control fits it well and effects read directly in percentage points. A noisier
*daily first doses per 100k* flow is available as a robustness option.

Reference tables (covariates, incentive timing) are small curated CSVs built by
``scripts/build_reference_data.py`` and committed under ``data/reference/``.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CDC_TRENDS_ID = "rh2h-3yt2"  # daily vaccination trends, national + jurisdiction
PACKAGE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PACKAGE_DIR / "data" / "raw"
DEFAULT_REF_DIR = PACKAGE_DIR / "data" / "reference"

# CDC "Location" codes that are not US states / DC.
NON_STATES = {
    "US", "AS", "GU", "MP", "PR", "VI", "PW", "FM", "MH", "BP2", "DD2", "IH2",
    "LTC", "RP", "VA2", "Sheet1",
}


@dataclass
class Panel:
    """A units x dates outcome matrix plus metadata."""

    outcome: pd.DataFrame  # index=state, columns=Date (pd.Timestamp), values=dose1 per 100k
    population: pd.Series  # index=state

    @property
    def states(self) -> list[str]:
        return list(self.outcome.index)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.outcome.columns)


def fetch_cdc_trends(raw_dir: Path = DEFAULT_RAW_DIR, force: bool = False) -> pd.DataFrame:
    """Download the CDC daily vaccination-trends dataset (all jurisdictions)."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache = raw_dir / f"cdc_{CDC_TRENDS_ID}.csv"
    if cache.exists() and not force:
        return pd.read_csv(cache, parse_dates=["date"])
    url = f"https://data.cdc.gov/resource/{CDC_TRENDS_ID}.csv"
    params = {
        "$select": "date,location,admin_dose_1_daily,admin_dose_1_cumulative,administered_dose1_pop_pct,date_type",
        "$limit": 5_000_000,
    }
    # `date_type`='Admin' rows are by administration date (what we want);
    # 'Report' rows are by report date. Keep both, filter later.
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), parse_dates=["date"])
    df.to_csv(cache, index=False)
    return df


def _filtered_raw(raw_dir: Path, force: bool) -> tuple[pd.DataFrame, pd.Series]:
    """Return (admin-date rows for US states+DC, population Series indexed by state)."""
    df = fetch_cdc_trends(raw_dir=raw_dir, force=force)
    if "date_type" in df:
        df = df[df["date_type"].eq("Admin")]
    df = df[~df["location"].isin(NON_STATES)]
    df = df[df["location"].str.len() == 2]  # states + DC only
    pop = load_covariates()["population"]
    df = df[df["location"].isin(pop.index)]
    return df, pop


def build_state_panel(
    raw_dir: Path = DEFAULT_RAW_DIR,
    start: str = "2021-02-15",
    end: str = "2021-09-15",
    smooth_days: int = 7,
    outcome: str = "cumulative",
    freq: str = "W",
    force: bool = False,
) -> Panel:
    """Build a states x dates outcome panel.

    outcome='cumulative' (default): cumulative first-dose coverage in percent
        (admin_dose_1_cumulative / population * 100). Smooth and monotonic, so
        synthetic control fits it well; the treatment effect is then expressed
        in percentage points of coverage. This is the outcome used in the
        original report, which makes results directly comparable.
    outcome='daily_flow': first doses per 100k population (a flow). Much noisier
        (reporting dumps), so pre-treatment fit is far worse; kept as a
        robustness option.

    freq='W' (default) aggregates to a weekly panel (week-ending dates), which
    is standard for synthetic control, reduces reporting noise, and keeps the
    quadratic programs small and well-conditioned. freq='D' keeps daily data.
    """
    df, pop = _filtered_raw(raw_dir, force)

    if outcome == "cumulative":
        mat = df.pivot_table(index="date", columns="location",
                             values="admin_dose_1_cumulative", aggfunc="sum").sort_index()
        mat = mat.reindex(pd.date_range(mat.index.min(), mat.index.max(), freq="D")).ffill()
        mat = mat.divide(pop.reindex(mat.columns), axis=1) * 100.0
    elif outcome == "daily_flow":
        mat = df.pivot_table(index="date", columns="location",
                             values="admin_dose_1_daily", aggfunc="sum").sort_index()
        mat = mat.reindex(pd.date_range(mat.index.min(), mat.index.max(), freq="D"))
        mat = mat.divide(pop.reindex(mat.columns), axis=1) * 1e5
        mat = mat.rolling(smooth_days, min_periods=1).mean()
    else:
        raise ValueError(f"unknown outcome {outcome!r}")

    mat = mat.loc[start:end]
    if freq.upper().startswith("W"):
        # weekly: last observation for cumulative (end-of-week coverage),
        # mean for flow (average daily rate that week)
        how = "last" if outcome == "cumulative" else "mean"
        mat = getattr(mat.resample("W"), how)()
    out = mat.T
    out.columns = pd.to_datetime(out.columns)
    out = out.dropna(axis=0, thresh=int(0.8 * out.shape[1]))
    out = out.ffill(axis=1).fillna(0.0)
    return Panel(outcome=out, population=pop.reindex(out.index))


def load_covariates(ref_dir: Path = DEFAULT_REF_DIR) -> pd.DataFrame:
    """Load the curated state covariate table (index=state)."""
    return pd.read_csv(Path(ref_dir) / "covariates_states.csv", index_col=0)


def load_incentives(ref_dir: Path = DEFAULT_REF_DIR) -> pd.DataFrame:
    """Load the treatment panel: state, t0, category, type."""
    df = pd.read_csv(Path(ref_dir) / "incentives_states.csv", parse_dates=["t0"])
    return df


def predictor_matrix(
    panel: Panel,
    covariates: pd.DataFrame,
    t0: pd.Timestamp,
    pre_start: pd.Timestamp,
    n_outcome_bins: int = 4,
    covariate_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build the SCM predictor matrix X (states x K) for a given intervention date.

    Predictors = pre-treatment outcome summaries (mean daily dose1/100k over
    ``n_outcome_bins`` equal sub-windows of the pre-period) + standardized
    time-invariant covariates. Matching on the pre-treatment outcome path is the
    core of SCM; covariates only capture broad confounding differences.
    """
    dates = panel.dates
    pre_mask = (dates >= pre_start) & (dates < t0)
    pre_dates = dates[pre_mask]
    if len(pre_dates) < 6:
        raise ValueError(f"pre-period too short ({len(pre_dates)} periods) for t0={t0.date()}")
    n_outcome_bins = max(1, min(n_outcome_bins, len(pre_dates) // 2))

    Y = panel.outcome
    # outcome summaries over equal bins of the pre-period
    bins = np.array_split(np.arange(len(pre_dates)), n_outcome_bins)
    feats: dict[str, pd.Series] = {}
    for b_i, idx in enumerate(bins):
        cols = pre_dates[idx]
        feats[f"pre_outcome_bin{b_i}"] = Y[cols].mean(axis=1)

    X = pd.DataFrame(feats)
    # covariates (standardized across states)
    cols = covariate_cols or [c for c in covariates.columns if c != "population"]
    cov = covariates.reindex(Y.index)[cols]
    cov = (cov - cov.mean()) / cov.std(ddof=0).replace(0, 1)
    for c in cols:
        X[f"cov_{c}"] = cov[c]
    return X, list(X.columns)

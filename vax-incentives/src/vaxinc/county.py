"""County-level data: CDC outcome panel + mined covariates + donor matching.

Data sources (all key-free):
- **Outcome & population** — CDC "COVID-19 Vaccinations in the United States,
  County" (``8xkx-amqh``, Socrata), fetched fresh and cached in ``data/raw/``.
  Provides per-county cumulative first-dose coverage (``administered_dose1_pop_pct``),
  county population (``census2019``) and state (``recip_state``).
- **Politics** — 2020 county presidential results (MIT Election Lab–compiled,
  via the ``tonmcg/US_County_Level_Election_Results_08-24`` mirror), fetched fresh.
- **Vulnerability** — CDC/ATSDR COVID-19 Community Vulnerability Index (CCVI),
  committed as a small reference CSV (``data/reference/county_ccvi.csv``). The
  general CDC/ATSDR SVI could not be fetched key-free (Socrata dataset requires
  login; direct CSVs 404), so CCVI is used and documented.

All FIPS codes are normalized to 5-digit zero-padded strings for reliable joins.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .data import Panel, DEFAULT_RAW_DIR, DEFAULT_REF_DIR

CDC_COUNTY_ID = "8xkx-amqh"
ELECTION_2020_URL = (
    "https://raw.githubusercontent.com/tonmcg/US_County_Level_Election_Results_08-24/"
    "master/2020_US_County_Level_Presidential_Results.csv"
)

# 50 states + DC (territories and non-state codes are excluded).
US_STATES_DC = set(
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO "
    "MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()
)


def _norm_fips(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(5)


def fetch_county_raw(
    raw_dir: Path = DEFAULT_RAW_DIR,
    start: str = "2021-02-15",
    end: str = "2021-09-15",
    force: bool = False,
) -> pd.DataFrame:
    """Download the filtered CDC county vaccination CSV (cached)."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache = raw_dir / f"cdc_county_{CDC_COUNTY_ID}_{start}_{end}.csv"
    if cache.exists() and not force:
        return pd.read_csv(cache, dtype={"fips": str})
    params = {
        "$select": "date,fips,recip_state,administered_dose1_pop_pct,census2019",
        "$where": f"date between '{start}T00:00:00' and '{end}T00:00:00'",
        "$limit": 5_000_000,
    }
    r = requests.get(f"https://data.cdc.gov/resource/{CDC_COUNTY_ID}.csv",
                     params=params, timeout=300)
    r.raise_for_status()
    cache.write_bytes(r.content)
    return pd.read_csv(io.StringIO(r.text), dtype={"fips": str})


def build_county_panel(
    raw_dir: Path = DEFAULT_RAW_DIR,
    start: str = "2021-02-15",
    end: str = "2021-09-15",
    freq: str = "W",
    min_coverage: float = 0.8,
    force: bool = False,
) -> tuple[Panel, pd.Series]:
    """Build a county x date cumulative-coverage panel.

    Returns (Panel indexed by FIPS, county->state Series). Outcome is the CDC
    cumulative first-dose coverage (%), resampled to ``freq`` (weekly last value).
    Counties with too little non-null data or in non-state regions are dropped.
    """
    df = fetch_county_raw(raw_dir, start, end, force)
    df["fips"] = _norm_fips(df["fips"])
    df = df[df["recip_state"].isin(US_STATES_DC)]
    df["date"] = pd.to_datetime(df["date"])
    df["cov"] = pd.to_numeric(df["administered_dose1_pop_pct"], errors="coerce")
    df["pop"] = pd.to_numeric(df["census2019"], errors="coerce")

    mat = df.pivot_table(index="date", columns="fips", values="cov", aggfunc="last").sort_index()
    mat = mat.reindex(pd.date_range(mat.index.min(), mat.index.max(), freq="D")).ffill()
    if freq.upper().startswith("W"):
        mat = mat.resample("W").last()
    mat = mat.loc[start:end]

    # population + state per county (first available)
    pop = df.groupby("fips")["pop"].first()
    state = df.groupby("fips")["recip_state"].first()

    out = mat.T
    out.columns = pd.to_datetime(out.columns)
    # keep counties with enough non-null coverage and a known population
    keep = out.notna().mean(axis=1) >= min_coverage
    out = out.loc[keep]
    out = out.ffill(axis=1).fillna(0.0)
    pop = pop.reindex(out.index)
    state = state.reindex(out.index)
    return Panel(outcome=out, population=pop), state


def fetch_election_county(raw_dir: Path = DEFAULT_RAW_DIR, force: bool = False) -> pd.Series:
    """2020 county GOP presidential vote share (per_gop), indexed by FIPS."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache = raw_dir / "county_election_2020.csv"
    if not cache.exists() or force:
        r = requests.get(ELECTION_2020_URL, timeout=120)
        r.raise_for_status()
        cache.write_bytes(r.content)
    df = pd.read_csv(cache, dtype={"county_fips": str})
    fips = _norm_fips(df["county_fips"])
    s = pd.to_numeric(df["per_gop"], errors="coerce")
    s.index = fips
    return s.groupby(level=0).first().rename("gop_share_2020")


def load_county_ccvi(ref_dir: Path = DEFAULT_REF_DIR) -> pd.DataFrame:
    """CCVI county vulnerability themes + composite, indexed by FIPS."""
    df = pd.read_csv(Path(ref_dir) / "county_ccvi.csv", dtype={"fips": str})
    df["fips"] = _norm_fips(df["fips"])
    return df.set_index("fips")


def build_county_covariates(
    panel: Panel,
    raw_dir: Path = DEFAULT_RAW_DIR,
    ref_dir: Path = DEFAULT_REF_DIR,
    force: bool = False,
) -> pd.DataFrame:
    """Merge county covariates on FIPS: population, GOP share, CCVI themes."""
    idx = panel.outcome.index
    cov = pd.DataFrame(index=idx)
    cov["population"] = panel.population.reindex(idx)
    cov["log_population"] = np.log10(cov["population"].clip(lower=1))
    elect = fetch_election_county(raw_dir, force)
    cov["gop_share_2020"] = elect.reindex(idx)
    ccvi = load_county_ccvi(ref_dir)
    for c in ["ccvi_comp", "ccvi_theme1", "ccvi_theme2", "ccvi_theme3",
              "ccvi_theme4", "ccvi_theme5", "ccvi_theme6"]:
        cov[c] = ccvi[c].reindex(idx)
    # median-impute the small number of missing covariate values (~1%) so the
    # quadratic programs never see NaN; documented as a minor approximation.
    cov = cov.fillna(cov.median(numeric_only=True))
    return cov


def matched_donor_pool(
    treated: str,
    donors: list[str],
    covariates: pd.DataFrame,
    k: int = 25,
    match_cols: tuple[str, ...] = ("log_population", "gop_share_2020", "ccvi_comp"),
) -> list[str]:
    """Select the K nearest donor counties by standardized covariate distance.

    A principled donor-pool restriction: match on the confounders that drive both
    vaccination trajectories and incentive adoption (size, politics, vulnerability)
    instead of the original's ad-hoc clustering. Distances are computed on
    z-scored covariates over the full county set.
    """
    cols = [c for c in match_cols if c in covariates.columns]
    X = covariates[cols].copy()
    # z-score using all counties (treated + donors) for a common scale
    mu = X.mean()
    sd = X.std(ddof=0).replace(0, 1)
    Z = (X - mu) / sd
    if treated not in Z.index:
        return list(donors)[:k]
    t = Z.loc[treated].to_numpy(dtype=float)
    D = Z.reindex(donors).to_numpy(dtype=float)
    # handle rows with NaN (missing covariate) by ignoring those donors
    valid = ~np.isnan(D).any(axis=1) & ~np.isnan(t).any()
    d = np.full(len(donors), np.inf)
    if valid.any():
        d[valid] = np.sqrt(((D[valid] - t) ** 2).sum(axis=1))
    order = np.argsort(d)
    chosen = [donors[i] for i in order if np.isfinite(d[i])][:k]
    return chosen if chosen else list(donors)[:k]

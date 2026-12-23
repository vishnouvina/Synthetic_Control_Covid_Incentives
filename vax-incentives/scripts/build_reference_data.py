"""Build clean, documented reference CSVs from the original project's workbooks.

Reads (relative to the repository root):
  data/parameters.xlsx      -> state covariates (sheet "By state code")
  data/incentive_list.xlsx  -> treatment panel (sheet "Category and t0")

Writes (into vax-incentives/data/reference/):
  covariates_states.csv     one row per state, curated covariates + provenance
  incentives_states.csv     one row per treated state: t0, category, type

These are small, stable reference tables. The high-frequency outcome panel is
fetched fresh from CDC by vaxinc.data and is NOT committed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "reference"

# Curated covariate subset -> (source column in parameters.xlsx, provenance note).
# Kept deliberately small: SCM matches mainly on the pre-treatment outcome path,
# covariates only need to capture broad, plausibly confounding differences.
COVARIATES = {
    "population": ("Population", "parameters.xlsx (US Census)"),
    "pct_under18": ("Under 18 years old", "parameters.xlsx (US Census)"),
    "pct_over65": ("Over 65 years old", "parameters.xlsx (US Census)"),
    "pct_white": ("White", "parameters.xlsx (US Census)"),
    "pct_black": ("Black", "parameters.xlsx (US Census)"),
    "pct_higher_ed": ("Higher education achievement", "parameters.xlsx (US Census)"),
    "pct_urban": ("Urban population\xa0", "parameters.xlsx (US Census)"),
    "poverty_rate": ("Poverty rate", "parameters.xlsx (US Census)"),
    "median_income": ("Median income (in USD)", "parameters.xlsx (US Census)"),
    "unemployment": ("Unemployement", "parameters.xlsx (BLS)"),
    "trump_2020": ("2020 Trump vote share", "parameters.xlsx (MIT Election Lab)"),
    "adult_obesity": ("Adult obesity rate", "parameters.xlsx (CDC BRFSS)"),
    "uninsured": ("People without healthcare", "parameters.xlsx (US Census)"),
}

# Incentive category -> short type label (from the original report's typology).
CATEGORY_TYPE = {
    0: "other/targeted",
    1: "small_sure",
    2: "medium_sure",
    3: "lottery_large",
}


def build_covariates() -> pd.DataFrame:
    df = pd.read_excel(REPO_ROOT / "data" / "parameters.xlsx", "By state code", index_col=0)
    df.index = df.index.astype(str).str.strip()
    out = pd.DataFrame(index=df.index)
    for name, (col, _src) in COVARIATES.items():
        out[name] = pd.to_numeric(df[col], errors="coerce")
    out.index.name = "state"
    return out


def build_incentives() -> pd.DataFrame:
    df = pd.read_excel(REPO_ROOT / "data" / "incentive_list.xlsx", "Category and t0")
    df = df.rename(columns={"State Code": "state", "Incentive t0": "t0", "Category": "category"})
    df["state"] = df["state"].astype(str).str.strip()
    df["t0"] = pd.to_datetime(df["t0"])
    df["category"] = pd.to_numeric(df["category"], errors="coerce").astype("Int64")
    df["type"] = df["category"].map(CATEGORY_TYPE)
    return df[["state", "t0", "category", "type"]].sort_values("t0").reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cov = build_covariates()
    inc = build_incentives()
    cov.to_csv(OUT_DIR / "covariates_states.csv")
    inc.to_csv(OUT_DIR / "incentives_states.csv", index=False)
    print(f"wrote {OUT_DIR/'covariates_states.csv'} {cov.shape}")
    print(f"wrote {OUT_DIR/'incentives_states.csv'} {inc.shape}")
    print(inc.to_string(index=False))
    print("\ncovariate missing values per column:")
    print(cov.isna().sum().to_string())


if __name__ == "__main__":
    sys.exit(main())

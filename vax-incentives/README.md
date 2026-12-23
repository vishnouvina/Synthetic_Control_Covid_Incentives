# vax-incentives

A reproducible rebuild of the "COVID-19 vaccination incentives in the US" synthetic-control
project (originally `code/*.ipynb` + `IncentiveMeasures_Paper.pdf`, also [arXiv:2311.10035](https://arxiv.org/abs/2311.10035)).

**Scope: state + county level.** A small, tested Python package that re-estimates the effect of
state vaccine incentives (lotteries, gift cards, …) on first-dose coverage with modern
estimators and *correct* inference — at both the state level and the ~3,000-county level
(the original's unfinished county arm).

The original notebooks are left untouched; this is a self-contained subproject in `vax-incentives/`.

## Quickstart

```bash
cd vax-incentives
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                 # 17 tests: estimators validated on simulated ground truth + county module
python -m vaxinc.cli --config configs/default.yaml                 # state-level analysis (~30 s)
python -m vaxinc.cli --level county --config configs/default.yaml  # county-level analysis (~75 s)
```

Results are written to `report/` (`effects_summary.csv`, `placebo_summary.csv`, `figures/`).
The outcome panel is fetched fresh from the CDC and cached in `data/raw/` (gitignored).

## Layout

```
configs/default.yaml          all analysis choices (window, outcome, freq, estimators, …)
src/vaxinc/
  data.py                     state CDC fetch + panel construction + predictor matrix
  county.py                   county CDC panel + mined covariates + matched donor pools
  county_analysis.py          county-level orchestration + heterogeneity
  estimators.py               SCM, ridge-SCM, SDID (shared deterministic simplex-QP solver)
  inference.py                placebo/permutation p-values, conformal intervals, FDR q-values
  cli.py                      end-to-end run (--level state|county)
  plotting.py                 figures
scripts/build_reference_data.py   rebuilds the small reference CSVs from the original workbooks
tests/                        simulated-DGP validation + data/county tests
data/reference/               committed curated reference tables (state covariates, incentives, county CCVI)
report/                       generated results (CSVs committed, figures gitignored)
```

## Data

- **Outcome** — CDC "COVID-19 Vaccination Trends … Jurisdiction" (`rh2h-3yt2`, Socrata),
  fetched fresh. Default outcome is **cumulative first-dose coverage (%)**; a noisier
  **daily first doses per 100k** flow is available (`panel.outcome: daily_flow`).
  Default frequency is **weekly** (`panel.freq: W`); daily is available.
- **Covariates** — curated state table built from the original `data/parameters.xlsx`
  (Census/BLS/CDC/MIT sources; see `scripts/build_reference_data.py`). Kept small on
  purpose: SCM matches mainly on the pre-treatment outcome path.
- **Treatment** — `data/reference/incentives_states.csv`: 17 treated states with
  intervention date `t0`, category and type, from the original `data/incentive_list.xlsx`.

### County level (v2)

- **Outcome & population** — CDC "COVID-19 Vaccinations in the United States, County"
  (`8xkx-amqh`), fetched fresh: per-county cumulative first-dose coverage, population
  (`census2019`) and state (`recip_state`). ~3,135 counties x 30 weeks.
- **Politics** — 2020 county presidential GOP vote share (MIT Election Lab–compiled, via
  the `tonmcg/US_County_Level_Election_Results_08-24` mirror), fetched fresh.
- **Vulnerability** — CDC/ATSDR COVID-19 Community Vulnerability Index (CCVI), committed as
  `data/reference/county_ccvi.csv`. The general CDC/ATSDR SVI could not be fetched key-free
  (its Socrata dataset requires login; direct CSVs 404), so CCVI is used and documented.
- **Design** — treated counties inherit their state's `t0`; donors are never-treated counties;
  each treated county is matched to its K nearest donors on covariates (log population, GOP
  share, CCVI). Point estimates for all treated counties; placebo inference on a stratified
  subsample (full placebo for ~1,000 counties x K donors is compute-prohibitive).

All FIPS codes are normalized to 5-digit zero-padded strings for reliable joins.

## Methods

- **Estimators** (`estimators.py`), all sharing a deterministic simplex-constrained QP
  solver (SLSQP, analytic gradient, uniform start, numerical jitter):
  - `scm` — canonical synthetic control (Abadie & Gardeazabal 2003).
  - `ridge_scm` — SCM + ridge penalty on the unit weights (lightweight ridge-augmented
    SCM, in the spirit of Ben-Michael et al. 2021).
  - `sdid` — synthetic difference-in-differences (Arkhangelsky et al. 2021, *AER*), usually
    the most robust when the pre-period is short.
- **Inference** (`inference.py`):
  - **Placebo/permutation p-values** — every donor is re-run through the *entire* estimator
    as a pseudo-treated unit at the same `t0`; p = share of placebos with a post/pre RMSPE
    ratio at least as large as the treated unit's.
  - **Conformal intervals** (Chernozhukov et al. 2021) — approximate 90% intervals from the
    placebo gap distribution.
  - **Benjamini–Hochberg q-values** — FDR control across the 17 states per estimator.

## What changed vs. the original

| Issue in the original | Fix here |
|---|---|
| Unseeded `random.sample` weight init → non-reproducible results | Deterministic QP, uniform start; identical output every run (tested) |
| Nested SLSQP optimization of *both* V and W → overfitting | V fixed a priori (inverse-variance); only W is solved |
| Placebo p-values reused treated-state predictions + one foreign `t0` (Illinois) for all placebos | Each donor re-estimated as pseudo-treated at the treated unit's own `t0` |
| ~70-day pre-period with 10–40 day fits, 35 predictors | Longer pre-period (from 2021-02-15), weekly panel, few outcome-bin predictors + curated covariates |
| Confused elastic-net on `w` (labels swapped; penalty written on `X` in the paper) | Explicit ridge penalty on `w`; SDID as a principled alternative |
| No uncertainty on effect sizes; conclusions eyeballed | Conformal intervals + permutation p-values + FDR q-values |
| 6 copy-paste notebooks, no tests, no deps, raw data committed | One package, `pyproject.toml`, 12 tests, raw data gitignored + fetched |

## Headline results

**State level (17 states × 3 estimators):** no state shows a robust effect — point estimates
small (mostly within ±2 pp), 90% conformal intervals almost all cross zero, and **no state
survives FDR correction** (min q ≈ 0.25). The few nominal p < 0.05 (MN, MI) are negative false
positives expected across ~51 tests.

**County level (969 treated counties):** point estimates are **centered near zero** (median
+0.16 to +0.72 pp) but **very widely dispersed** (std ≈ 6 pp, outliers to ±50 pp) — county
vaccination trajectories are noisy and driven by county-specific shocks. Critically, **no
county in the inference subsample reaches p < 0.05** (min FDR q ≈ 0.56), so nothing is
statistically robust. The slight positive mean is driven by outliers. Both levels agree: no
robust evidence of incentive effects. See `report/report.md`.

## Limitations / next steps

- **Treatment measurement** (still open): replace the hand-built incentive list with a
  documented panel (announcement vs. start dates, per-capita prize value, incentive type) and
  model dose/type rather than a single binary. No reliable key-free source was found in this
  session, so the original list is reused.
- **State covariates** still derive from the original workbook; mine fresher ACS/SVI data
  (needs a Census API key) when available.
- **County inference** is run on a subsample (compute); extend to all treated counties with a
  faster solver or more compute. County estimates are noisy — interpret subgroup averages, not
  individual counties, and consider a minimum-population filter as a robustness check.
- **Donor pool**: exclude not-yet-treated / later-treated states more carefully (staggered
  adoption), and add an event-study / Callaway–Sant'Anna DiD as a complementary design.
- **Outcome**: robustness to the daily-flow outcome and to the pre-period start date.

## References

- Abadie, Diamond & Hainmueller (2010). Synthetic control methods for comparative case studies. *JASA*.
- Arkhangelsky et al. (2021). Synthetic difference-in-differences. *American Economic Review*.
- Ben-Michael, Feller & Rothstein (2021). The augmented synthetic control method. *JASA*.
- Chernozhukov, Wüthrich & Zhu (2021). An exact and robust conformal inference method for
  counterfactual and synthetic controls. *Journal of Econometrics*.
- Abadie (2021). Using synthetic controls: feasibility, data requirements, methodological aspects. *J. Economic Literature*.

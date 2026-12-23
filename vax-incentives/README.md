# vax-incentives

A reproducible rebuild of the "COVID-19 vaccination incentives in the US" synthetic-control
project (originally `code/*.ipynb` + `IncentiveMeasures_Paper.pdf`, also [arXiv:2311.10035](https://arxiv.org/abs/2311.10035)).

**v1 scope: state level.** A small, tested Python package that re-estimates the effect of
state vaccine incentives (lotteries, gift cards, …) on first-dose coverage with modern
estimators and *correct* inference. County level is the planned v2.

The original notebooks are left untouched; this is a self-contained subproject in `vax-incentives/`.

## Quickstart

```bash
cd vax-incentives
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                 # 12 tests: estimators validated on simulated ground truth
python -m vaxinc.cli --config configs/default.yaml   # full state-level analysis (~30 s)
```

Results are written to `report/` (`effects_summary.csv`, `placebo_summary.csv`, `figures/`).
The outcome panel is fetched fresh from the CDC and cached in `data/raw/` (gitignored).

## Layout

```
configs/default.yaml          all analysis choices (window, outcome, freq, estimators, …)
src/vaxinc/
  data.py                     CDC fetch + panel construction + predictor matrix
  estimators.py               SCM, ridge-SCM, SDID (shared deterministic simplex-QP solver)
  inference.py                placebo/permutation p-values, conformal intervals, FDR q-values
  cli.py                      end-to-end run
  plotting.py                 figures
scripts/build_reference_data.py   rebuilds the small reference CSVs from the original workbooks
tests/                        simulated-DGP validation + data tests
data/reference/               committed curated covariate + incentive tables (small)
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

## Headline result (v1, state level)

Across 17 treated states × 3 estimators, **no state shows a robust effect** of incentives on
first-dose coverage: point estimates are small (mostly within ±2 pp), 90% conformal intervals
almost all cross zero, and **no state survives FDR correction** (min q ≈ 0.25). The few
nominal p < 0.05 (MN, MI) are negative and are the false positives expected across ~51 tests.
This is consistent with the null side of the mixed published literature. See `report/report.md`.

## Limitations / next steps (v2)

- **County level**: extend to the ~3,000-county CDC panel with the same estimators; the QP
  solver is fast enough that full placebo tests become feasible (the original abandoned them
  for compute reasons).
- **Treatment measurement**: replace the hand-built incentive list with a documented panel
  (announcement vs. start dates, per-capita prize value, incentive type) and model dose/type
  rather than a single binary.
- **Donor pool**: exclude not-yet-treated / later-treated states more carefully (staggered
  adoption), and add an event-study / Callaway–Sant'Anna DiD as a complementary design.
- **Covariates**: mine fresher county/state covariates (ACS, SVI/CCVI, election data) instead
  of reusing the original workbook.
- **Outcome**: robustness to the daily-flow outcome and to the pre-period start date.

## References

- Abadie, Diamond & Hainmueller (2010). Synthetic control methods for comparative case studies. *JASA*.
- Arkhangelsky et al. (2021). Synthetic difference-in-differences. *American Economic Review*.
- Ben-Michael, Feller & Rothstein (2021). The augmented synthetic control method. *JASA*.
- Chernozhukov, Wüthrich & Zhu (2021). An exact and robust conformal inference method for
  counterfactual and synthetic controls. *Journal of Econometrics*.
- Abadie (2021). Using synthetic controls: feasibility, data requirements, methodological aspects. *J. Economic Literature*.

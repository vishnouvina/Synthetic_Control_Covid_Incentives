"""Tests for the county module (pure functions + committed reference data; no network)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vaxinc import county as C
from vaxinc.county_analysis import _subsample_by_population, _tertile


def test_norm_fips_zero_padding():
    s = pd.Series(["1001", "01001", "8061.0", 48047])
    out = C._norm_fips(s)
    assert list(out) == ["01001", "01001", "08061", "48047"]
    assert all(len(x) == 5 for x in out)


def test_county_ccvi_reference_loads():
    df = C.load_county_ccvi()
    assert len(df) > 3000
    assert {"ccvi_comp", "ccvi_theme1", "county_state"}.issubset(df.columns)
    assert all(len(f) == 5 for f in df.index[:50])


def _fake_cov():
    # treated 'A' closest to 'B', then 'C', then 'D', then 'E'
    idx = ["A", "B", "C", "D", "E"]
    return pd.DataFrame(
        {
            "log_population": [4.0, 4.1, 4.5, 5.0, 3.0],
            "gop_share_2020": [0.5, 0.52, 0.6, 0.9, 0.1],
            "ccvi_comp": [0.5, 0.51, 0.7, 0.2, 0.9],
            "population": [10_000, 12_000, 30_000, 100_000, 1_000],
        },
        index=idx,
    )


def test_matched_donor_pool_returns_k_nearest_from_donors():
    cov = _fake_cov()
    donors = ["B", "C", "D", "E"]
    pool = C.matched_donor_pool("A", donors, cov, k=2)
    assert len(pool) == 2
    assert set(pool).issubset(set(donors))
    assert "A" not in pool
    assert pool[0] == "B"  # nearest by covariate distance


def test_matched_donor_pool_k_exceeds_donors():
    cov = _fake_cov()
    pool = C.matched_donor_pool("A", ["B", "C"], cov, k=10)
    assert len(pool) <= 2


def test_tertile_and_subsample():
    s = pd.Series(np.arange(100, dtype=float))
    t = _tertile(s)
    assert set(t.unique()) == {"low", "mid", "high"}
    cov = pd.DataFrame({"population": np.arange(100, dtype=float) + 1},
                       index=[f"f{i}" for i in range(100)])
    sub = _subsample_by_population(list(cov.index), cov, 5)
    assert len(sub) == 5
    # subsample spans the population range (first ~smallest, last ~largest)
    pops = cov["population"].reindex(sub).to_numpy()
    assert pops.min() < 20 and pops.max() > 80

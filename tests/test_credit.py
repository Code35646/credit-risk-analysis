"""Sanity checks. Run with:  python -m pytest"""

import numpy as np
import pandas as pd

from src.capital import annualise_pd, irb_other_retail, lgd_from_collateral
from src.data import load
from src.metrics import gini, ks, psi
from src.woe import bin_categorical, bin_numeric


def test_data_loads_and_decodes():
    df = load()
    assert len(df) == 4454
    assert set(df["default"].unique()) == {0, 1}
    assert df["Income"].max() < 99999999          # missing code removed
    assert set(df["Records"].unique()) == {"no", "yes"}


def test_woe_signs_and_iv():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.uniform(0, 1, 5000))
    y = pd.Series((rng.uniform(0, 1, 5000) < 0.1 + 0.4 * x).astype(int))   # risk rises with x
    b = bin_numeric("x", x, y)
    woe = b.table.drop(index="Missing", errors="ignore")["woe"].values
    assert np.all(np.diff(woe) <= 1e-9)            # monotonic: WoE falls as risk rises
    assert b.iv > 0.1


def test_categorical_binning_groups_small_levels():
    x = pd.Series(["a"] * 600 + ["b"] * 380 + ["c"] * 20)
    y = pd.Series([0, 1] * 500)
    b = bin_categorical("cat", x, y)
    assert "Other" in b.table.index and "c" not in b.table.index


def test_metrics():
    y = np.array([0, 0, 1, 1])
    assert gini(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert ks(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    s = np.random.default_rng(1).normal(size=2000)
    assert psi(s, s) < 1e-6


def test_annualised_pd():
    assert abs(annualise_pd(0.2, 12) - 0.2) < 1e-12
    assert annualise_pd(0.2, 48) < 0.2


def test_lgd_floor_and_cap():
    lgd = lgd_from_collateral(np.array([100, 100]), np.array([1000, 0]))
    assert lgd[0] == 0.10 and lgd[1] == 1.0


def test_irb_matches_basel_example():
    # Other retail, PD 1%, LGD 45%: risk weight about 45-46% in the Basel tables
    rw = 12.5 * irb_other_retail(0.01, 0.45)
    assert 0.44 < rw < 0.47

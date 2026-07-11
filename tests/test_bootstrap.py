from __future__ import annotations

import numpy as np

import bootbogs as bg

def test_iid_oob_fraction():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 3))
    y = rng.integers(0, 2, size=1000)
    gen = bg.IIDBootstrap(seed=7)(( X, y))
    (X_in, _), (X_oob, _) = next(gen)
    gen.close()
    X_in, X_oob = np.asarray(X_in), np.asarray(X_oob)
    oob_frac = len(X_oob) / len(X)
    assert 0.30 < oob_frac < 0.43
    assert len(X_in) == len(X)

def test_iid_deterministic():
    X = np.arange(100).reshape(-1, 1)
    y = np.arange(100)
    a = next(bg.IIDBootstrap(seed=42)((X, y)))
    b = next(bg.IIDBootstrap(seed=42)((X, y)))
    assert np.array_equal(a[0][0], b[0][0])

def test_unit_bootstrap_oob_disjoint(ts_frame):
    gen = bg.UnitBootstrap(unit_col="Unit", seed=3)(ts_frame)
    in_bag, oob = next(gen)
    gen.close()
    oob_units = set(np.unique(oob["Unit"]))
    orig_units = set(np.unique(ts_frame["Unit"]))
    assert oob_units.issubset(orig_units)
    assert len(oob_units) > 0
    assert in_bag["Unit"].nunique() == len(orig_units)

def test_nbb_block_resample(ts_frame):
    gen = bg.NBBBootstrap(block_len=10, unit_col="Unit", time_col="Cycle", seed=5)(ts_frame)
    in_bag, oob = next(gen)
    gen.close()
    assert in_bag["Cycle"].min() == 1
    assert set(np.unique(oob["Unit"])).issubset(set(np.unique(ts_frame["Unit"])))
    assert len(in_bag) > 0

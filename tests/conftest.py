from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import bootbogs as bg

@pytest.fixture
def ts_frame():
    rng = np.random.default_rng(0)
    rows = []
    for unit in range(1, 13):
        length = int(rng.integers(45, 60))
        for cycle in range(1, length + 1):
            rows.append({
                "Unit": unit,
                "Cycle": cycle,
                "s1": float(rng.normal()),
                "s2": float(rng.normal()),
                "RUL": float(length - cycle),
            })
    return pd.DataFrame(rows)

@pytest.fixture
def xy_classif():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] + 0.3 * rng.normal(size=200) > 0).astype(int)
    return X, y

@pytest.fixture
def bootstrap_results():
    scores = [10.0, 11.0, 12.0, 13.0, 100.0]
    return [
        bg.BootstrapResults(i, s, {"scale": 0.5 + 0.1 * i, "k": (i % 3) + 1})
        for i, s in enumerate(scores)
    ]

class DummyModel:
    def build(self, params):
        self.scale = params["scale"]
        return self

    def fit(self, X, y):
        self.mean = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full((len(X), 1), self.mean * self.scale)

@pytest.fixture
def dummy_model():
    return DummyModel()

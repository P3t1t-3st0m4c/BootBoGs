from __future__ import annotations

import numpy as np
from optuna.study import StudyDirection

import bootbogs as bg

def test_sscore_zero_on_perfect():
    y = np.array([10.0, 20.0, 30.0])
    assert bg.S_Score().score(y, y) == 0.0

def test_sscore_late_penalized_more_than_early():
    y_true = np.array([50.0])
    early = bg.S_Score().score(y_true, np.array([40.0]))
    late = bg.S_Score().score(y_true, np.array([60.0]))
    assert late > early
    assert bg.S_Score().direction == StudyDirection.MINIMIZE

def test_rmse():
    y_true = np.array([0.0, 0.0, 0.0])
    y_pred = np.array([3.0, 4.0, 0.0])
    assert bg.RMSE().score(y_true, y_pred) == np.sqrt(25.0 / 3.0)
    assert bg.RMSE().direction == StudyDirection.MINIMIZE

def test_auc_perfect_separation():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0.1, 0.2, 0.8, 0.9])
    assert bg.AUC().score(y_true, y_pred) == 1.0
    assert bg.AUC().direction == StudyDirection.MAXIMIZE

def test_f2_score():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0.1, 0.9, 0.9, 0.1])
    assert bg.F2_Score(threshold=0.5).score(y_true, y_pred) == 1.0
    assert bg.F2_Score().direction == StudyDirection.MAXIMIZE

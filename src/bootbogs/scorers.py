from __future__ import annotations

from typing import Protocol

import numpy
from numpy.typing import ArrayLike
from optuna.study import StudyDirection

class Scorer(Protocol):
    """
    A protocol for scoring predictions against true values.

    Implementations of this protocol should provide a `score` method that takes true values and predicted values, and returns a float score.
    The `direction` attribute indicates whether the score should be minimized or maximized.
    """
    direction: StudyDirection

    def score(self, y_true: ArrayLike, y_pred: ArrayLike) -> float:
        """
        Compute a score given true values and predicted values.
        
        Args:
            y_true: The true values.
            y_pred: The predicted values.
        
        Returns:
            A float score indicating the quality of the predictions.
        """
        ...

class S_Score(Scorer):
    """
    NASA asymmetric scoring function for Remaining Useful Life (RUL) prediction.

    For each error `d_i = y_pred_i - y_true_i`, the penalty is `exp(-d_i/13) - 1`
    when `d_i < 0` (early prediction) and `exp(d_i/10) - 1` when `d_i >= 0` (late
    prediction); the score is their sum. Late predictions are penalised more
    heavily than early ones.
    
    Attributes:
        direction: StudyDirection.MINIMIZE
    """

    direction = StudyDirection.MINIMIZE

    def score(self, y_true: ArrayLike, y_pred: ArrayLike) -> float:
        """
        Compute the NASA asymmetric score for a set of RUL predictions.

        Args:
            y_true: True remaining useful life values.
            y_pred: Predicted remaining useful life values.

        Returns:
            The summed asymmetric penalty; lower is better.
        """

        y_true = numpy.asarray(y_true).reshape(-1)
        y_pred = numpy.asarray(y_pred).reshape(-1)
        diff = y_pred - y_true
        return float(numpy.sum(numpy.where(
            diff < 0,
            numpy.exp(-diff / 13) - 1,
            numpy.exp(diff / 10) - 1,
        )))

class RMSE(Scorer):
    """
    Root mean squared error, `sqrt(mean((y_pred - y_true)^2))`.  
    
    Attributes:
        direction: StudyDirection.MINIMIZE
    """

    direction = StudyDirection.MINIMIZE

    def score(self, y_true: ArrayLike, y_pred: ArrayLike) -> float:
        """
        Compute the root mean squared error.

        Args:
            y_true: True values.
            y_pred: Predicted values.

        Returns:
            The RMSE; lower is better.
        """

        y_true = numpy.asarray(y_true).reshape(-1)
        y_pred = numpy.asarray(y_pred).reshape(-1)
        return float(numpy.sqrt(numpy.mean((y_pred - y_true) ** 2)))

def _avg_ranks(x: numpy.ndarray) -> numpy.ndarray:
    """
    Compute average ranks for the elements of x, handling ties by assigning the average rank to tied values.

    Args:
        x: A 1D numpy array of values to rank.
    Returns:
        A numpy array of the same shape as x containing the average ranks.
    """

    order = numpy.argsort(x, kind="mergesort")
    ranks = numpy.empty(len(x), dtype=float)
    ranks[order] = numpy.arange(1, len(x) + 1)
    xs = x[order]
    i, n = 0, len(x)
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return ranks

class AUC(Scorer):
    """
    Area under the ROC curve, computed from the rank statistic (Mann-Whitney U).

    With `n_pos` positive and `n_neg` negative labels and `R+` the sum of the
    tie-averaged ranks of the positive scores,
    `AUC = (R+ - n_pos*(n_pos + 1)/2) / (n_pos * n_neg)`.
    
    Attributes:
        direction: StudyDirection.MAXIMIZE
    """

    direction = StudyDirection.MAXIMIZE

    def score(self, y_true: ArrayLike, y_pred: ArrayLike) -> float:
        """
        Compute the area under the ROC curve from the rank statistic.

        Args:
            y_true: True binary labels (positive where `> 0`).
            y_pred: Predicted scores.

        Returns:
            The AUC in [0, 1]; higher is better. Returns 0.5 when either class is absent.
        """

        y_true = numpy.asarray(y_true).reshape(-1)
        y_pred = numpy.asarray(y_pred, dtype=float).reshape(-1)
        pos = y_true > 0
        n_pos = int(pos.sum())
        n_neg = len(y_true) - n_pos
        if n_pos == 0 or n_neg == 0:
            return 0.5
        ranks = _avg_ranks(y_pred)
        return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

class F2_Score(Scorer):
    """
    F-beta score with `beta = 2`, which weights recall more than precision.

    Predictions are thresholded at `threshold`, then `F2 = 5*TP / (5*TP + 4*FN + FP)`.

    Attributes:
        threshold: 
            Decision threshold applied to predicted scores before computing the confusion matrix.  
            Default is 0.5.
        direction: StudyDirection.MAXIMIZE
    """

    direction = StudyDirection.MAXIMIZE

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    def score(self, y_true: ArrayLike, y_pred: ArrayLike) -> float:
        """
        Compute the F2 score by thresholding the predicted scores at `threshold`.

        Args:
            y_true: True binary labels (positive where `> 0`).
            y_pred: Predicted scores.

        Returns:
            The F2 score in [0, 1]; higher is better. Returns 0.0 when the denominator is zero.
        """

        y_true = numpy.asarray(y_true).reshape(-1) > 0
        y_hat = numpy.asarray(y_pred).reshape(-1) >= self.threshold
        tp = int((y_hat & y_true).sum())
        fp = int((y_hat & ~y_true).sum())
        fn = int((~y_hat & y_true).sum())
        denom = 5 * tp + 4 * fn + fp
        return float(5 * tp / denom) if denom else 0.0

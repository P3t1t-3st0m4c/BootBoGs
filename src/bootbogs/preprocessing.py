from __future__ import annotations

from typing import Callable, Protocol, TYPE_CHECKING

import numpy

from .base import D_contra, objectiveInput

if TYPE_CHECKING:
    import pandas as pd

class Preprocessing(Protocol[D_contra]):
    """
    A protocol for preprocessing data before feeding it into a model.
    
    Implementations of this protocol should provide a `__call__` method that takes in-bag and out-of-bag data and returns preprocessed data suitable for model training and evaluation.
    """
    
    def __call__(self, in_bag: D_contra, oob: D_contra) -> objectiveInput:
        """
        Turn in-bag and out-of-bag data into the `((X_train, y_train), (X_val, y_val))` structure consumed by the orchestrator.

        Args:
            in_bag: The in-bag sample produced by the bootstrap.
            oob: The out-of-bag sample produced by the bootstrap.

        Returns:
            A pair `((X_train, y_train), (X_val, y_val))` ready for model fitting and scoring.
        """
        
        ...

class TSPreprocessing:
    """
    Sliding-window preprocessing for time-series (trajectory) data.

    Each unit's rows are sorted by time and cut into fixed-length windows of `seq_len` consecutive feature vectors; the label of a window is the target value at its last step. The in-bag sample becomes the training set and the out-of-bag sample the validation set. An optional `transform` (e.g. scaling fitted on the training split) is applied before windowing.

    Args:
        feature_cols: Feature column names stacked into each window.
        y_col: Name of the target column.
        unit_col: Column identifying each trajectory/unit. Default is "unit".
        time_col: Column giving the time/cycle order within a unit. Default is "time".
        seq_len: Length of each sliding window. Default is 35.
        transform: Optional callable `(df, [in_bag, oob]) -> [df, ...]` applied before windowing, e.g. to fit scaling on the training split. Default is None.
    """
    
    def __init__(self, feature_cols, y_col: str, *,
                 unit_col: str = "unit", time_col: str = "time", seq_len: int = 35,
                 transform: Callable[[pd.DataFrame, list], list] | None = None) -> None:
        self.feature_cols = list(feature_cols)
        self.y_col = y_col
        self.unit_col = unit_col
        self.time_col = time_col
        self.seq_len = seq_len
        self.transform = transform

    @staticmethod
    def _make_windows(df, seq_len, feature_cols, unit_col, time_col):
        """
        Build the array of sliding windows from a dataframe.

        Rows are sorted by unit and time; within each unit, every contiguous block of `seq_len` feature rows becomes one window. Units shorter than `seq_len` are skipped.

        Args:
            df: The source dataframe.
            seq_len: Window length.
            feature_cols: Feature column names.
            unit_col: Column identifying each unit.
            time_col: Column giving the time order within a unit.

        Returns:
            A float32 array of shape `(n_windows, seq_len, n_features)` (empty if no unit is long enough).
        """
        
        df = df.sort_values([unit_col, time_col])
        X = []
        for _, g in df.groupby(unit_col):
            data = g[feature_cols].to_numpy(dtype=numpy.float32)
            n = len(data)
            if n < seq_len:
                continue
            for i in range(n - seq_len + 1):
                X.append(data[i:i + seq_len])
        return (numpy.stack(X) if X
                else numpy.empty((0, seq_len, len(feature_cols)), dtype=numpy.float32))

    @staticmethod
    def _make_labels(df, seq_len, y_col, unit_col, time_col):
        """
        Build the label vector aligned with the sliding windows.

        Rows are sorted by unit and time; the label of each window is the target value at its last step, so units shorter than `seq_len` are skipped.

        Args:
            df: The source dataframe.
            seq_len: Window length.
            y_col: Name of the target column.
            unit_col: Column identifying each unit.
            time_col: Column giving the time order within a unit.

        Returns:
            A float32 array of shape `(n_windows, 1)`.
        """
        
        df = df.sort_values([unit_col, time_col])
        y = []
        for _, g in df.groupby(unit_col):
            labels = g[y_col].to_numpy(dtype=numpy.float32)
            n = len(labels)
            if n < seq_len:
                continue
            y.extend(labels[seq_len - 1:])
        return numpy.array(y, dtype=numpy.float32).reshape(-1, 1)

    def __call__(self, in_bag: pd.DataFrame, oob: pd.DataFrame) -> objectiveInput:
        """
        Window the in-bag and out-of-bag frames into training and validation tensors.

        Args:
            in_bag: In-bag dataframe (becomes the training set).
            oob: Out-of-bag dataframe (becomes the validation set).

        Returns:
            `((X_train, y_train), (X_val, y_val))` with X of shape `(n, seq_len, n_features)` and y of shape `(n, 1)`.
        """
        
        if self.transform is not None:
            in_bag, oob = self.transform(in_bag, [in_bag, oob])
        X_tr = self._make_windows(in_bag, self.seq_len, self.feature_cols, self.unit_col, self.time_col)
        y_tr = self._make_labels(in_bag, self.seq_len, self.y_col, self.unit_col, self.time_col)
        X_val = self._make_windows(oob, self.seq_len, self.feature_cols, self.unit_col, self.time_col)
        y_val = self._make_labels(oob, self.seq_len, self.y_col, self.unit_col, self.time_col)
        return (X_tr, y_tr), (X_val, y_val)

class BasePreprocessing:
    def __call__(self, in_bag, oob) -> objectiveInput:
        """
        Pass the in-bag and out-of-bag samples through unchanged.

        Used when the bootstrap already yields `(X, y)` arrays (e.g. tabular classification), so no windowing is needed.

        Args:
            in_bag: The in-bag `(X, y)` sample.
            oob: The out-of-bag `(X, y)` sample.

        Returns:
            The pair `(in_bag, oob)` unchanged.
        """
        
        return in_bag, oob

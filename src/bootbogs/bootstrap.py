from __future__ import annotations

from typing import Generator, Protocol, TYPE_CHECKING, Tuple, cast

import numpy
from numpy.typing import ArrayLike

from .base import D

if TYPE_CHECKING:
    import pandas as pd

class Bootstrap(Protocol[D]):
    """
    A protocol for bootstrap resamplers.

    Implementations are callables that, given a dataset, return a generator yielding `(in_bag, out_of_bag)` pairs, one per bootstrap replicate. The in-bag sample is drawn with replacement; the out-of-bag sample holds the units/rows that were not drawn and is used for scoring.
    """

    def __call__(self, data: D) -> Generator[Tuple[D, D], None, None]:
        """
        Yield an unbounded stream of `(in_bag, out_of_bag)` resamples of the data.

        Args:
            data: The dataset to resample.

        Yields:
            Pairs `(in_bag, out_of_bag)`, one per bootstrap replicate.
        """
        ...

class UnitBootstrap:
    """
    Unit-level bootstrap: resamples whole trajectories (units) with replacement.

    Entire units (e.g. engines, machines) identified by `unit_col` are drawn with replacement; drawn units are relabelled with fresh ids so duplicates stay distinct, and units never drawn form the out-of-bag sample. Resampling whole units rather than rows keeps each trajectory intact and prevents leakage between in-bag and out-of-bag.

    Args:
        unit_col: 
            Column identifying each unit.  
            Default is "Unit".
        seed: 
            Seed for the random generator.  
            Default is 42.
    """

    def __init__(self, unit_col: str = "Unit", seed: int = 42) -> None:
        self.unit_col = unit_col
        self.seed = seed

    def __call__(self, data: pd.DataFrame) -> Generator[Tuple[pd.DataFrame, pd.DataFrame], None, None]:
        """
        Yield `(in_bag, out_of_bag)` frames by resampling whole units with replacement.

        Args:
            data: A dataframe containing a `unit_col` column.

        Yields:
            Pairs `(in_bag, oob)` where in-bag units are relabelled with fresh ids and oob holds the units not drawn.
        """

        import pandas as pd

        rng = numpy.random.default_rng(self.seed)
        units = numpy.array(sorted(data[self.unit_col].unique()))
        groups = {u: g for u, g in data.groupby(self.unit_col, sort=False)}

        while True:
            sampled = rng.choice(units, size=len(units), replace=True)
            sampled_set = set(sampled.tolist())
            oob_units = [u for u in units if u not in sampled_set]
            frames = []
            for new_id, unit in enumerate(sampled, start=1):
                g = groups[unit].copy()
                g[self.unit_col] = new_id
                frames.append(g)
            in_bag = pd.concat(frames, ignore_index=True)
            oob = cast("pd.DataFrame", data[data[self.unit_col].isin(oob_units)].copy())
            yield in_bag, oob

class IIDBootstrap:
    """
    Independent, row-level bootstrap for tabular `(X, y)` data.

    Rows are drawn with replacement; rows never drawn form the out-of-bag sample. This is the classic case bootstrap for i.i.d. observations (e.g. tabular classification).

    Args:
        size: 
            Number of rows to draw per replicate.  
            Default (None) draws `len(X)` rows.
        seed: 
            Seed for the random generator.  
            Default is 42.
    """
    def __init__(self, size: int | None = None, seed: int = 42) -> None:
        self.size = size
        self.seed = seed

    def __call__(self, data: Tuple[ArrayLike, ArrayLike]
                 ) -> Generator[Tuple[Tuple[ArrayLike, ArrayLike], Tuple[ArrayLike, ArrayLike]], None, None]:
        """
        Yield `((X_in, y_in), (X_oob, y_oob))` by resampling rows with replacement.

        Args:
            data: A pair `(X, y)` of array-likes.

        Yields:
            Pairs `((X_in, y_in), (X_oob, y_oob))` where the out-of-bag arrays hold the rows that were not drawn.
        """

        X, y = numpy.asarray(data[0]), numpy.asarray(data[1])
        n = len(X)
        size = self.size or n
        rng = numpy.random.default_rng(self.seed)

        while True:
            idx = rng.integers(0, n, size=size)
            mask = numpy.ones(n, dtype=bool)
            mask[numpy.unique(idx)] = False
            yield (X[idx], y[idx]), (X[mask], y[mask])

class NBBBootstrap:
    """
    Non-overlapping block bootstrap (NBB) for temporally correlated trajectories.

    Units are first resampled with replacement (as in the unit-level bootstrap); within each drawn unit, the sequence is cut into non-overlapping blocks of `block_len` consecutive steps and those blocks are resampled with replacement. Blocking preserves the short-range temporal correlation a plain i.i.d. resample would destroy. Units never drawn form the out-of-bag sample.

    Args:
        block_len: 
            Length of the non-overlapping blocks; units shorter than a block are copied as-is.  
            Default is 40.
        unit_col: 
            Column identifying each unit.  
            Default is "Unit".
        time_col: 
            Column giving the time order within a unit.  
            Default is "Cycle".
        seed: 
            Base seed for the random generator (offset per replicate).  
            Default is 42.
        keep_remainder: 
            If True, append the trailing rows that do not fill a full block.  
            Default is True.
        reset_cycle: 
            If True, renumber `time_col` as `1..n` in each resampled unit.  
            Default is True.
    """

    def __init__(self, block_len: int = 40, unit_col: str = "Unit", time_col: str = "Cycle",
                 seed: int = 42, keep_remainder: bool = True, reset_cycle: bool = True) -> None:
        self.block_len = block_len
        self.unit_col = unit_col
        self.time_col = time_col
        self.seed = seed
        self.keep_remainder = keep_remainder
        self.reset_cycle = reset_cycle

    def __call__(self, data: pd.DataFrame) -> Generator[Tuple[pd.DataFrame, pd.DataFrame], None, None]:
        """
        Yield `(in_bag, out_of_bag)` frames by resampling non-overlapping blocks within each drawn unit.

        Args:
            data: A dataframe containing `unit_col` and `time_col` columns.

        Yields:
            Pairs `(in_bag, oob)` where in-bag units are rebuilt from resampled blocks and oob holds the units not drawn.
        """

        import pandas as pd

        df = data.sort_values([self.unit_col, self.time_col]).reset_index(drop=True)
        units = numpy.array(sorted(df[self.unit_col].unique()))
        groups = {u: g.reset_index(drop=True) for u, g in df.groupby(self.unit_col, sort=False)}

        b = 0
        while True:
            rng = numpy.random.default_rng(self.seed + b)
            b += 1

            sampled_units = rng.choice(units, size=len(units), replace=True)
            sampled_set = set(sampled_units.tolist())
            oob_units = [u for u in units if u not in sampled_set]
            oob = cast("pd.DataFrame", df[df[self.unit_col].isin(oob_units)].copy())

            frames = []
            for u in sampled_units:
                g = groups[u]
                n = len(g)
                if n < self.block_len or self.block_len <= 0:
                    g_boot = g.copy()
                    if self.reset_cycle:
                        g_boot[self.time_col] = numpy.arange(1, len(g_boot) + 1)
                    frames.append(g_boot)
                    continue

                n_blocks = n // self.block_len
                usable = n_blocks * self.block_len
                g_use = g.iloc[:usable]
                blocks = [g_use.iloc[i * self.block_len:(i + 1) * self.block_len]
                          for i in range(n_blocks)]
                sampled_idx = rng.integers(0, n_blocks, size=n_blocks)
                g_boot = pd.concat([blocks[i] for i in sampled_idx], axis=0).reset_index(drop=True)

                if self.keep_remainder and usable < n:
                    remainder = g.iloc[usable:].reset_index(drop=True)
                    g_boot = pd.concat([g_boot, remainder], axis=0).reset_index(drop=True)

                g_boot[self.unit_col] = u
                if self.reset_cycle:
                    g_boot[self.time_col] = numpy.arange(1, len(g_boot) + 1)
                frames.append(g_boot)

            in_bag = pd.concat(frames, axis=0).reset_index(drop=True)
            yield in_bag, oob

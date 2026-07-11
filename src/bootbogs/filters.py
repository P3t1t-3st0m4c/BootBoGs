from __future__ import annotations

from typing import List, Protocol

import numpy

from .base import BootstrapResults

class Filter(Protocol):
    """
    A protocol for filtering bootstrap results based on their best scores.
    
    Implementations of this protocol should provide an `apply` method that takes a list of `BootstrapResults` and returns a filtered list based on specific criteria.
    """
    
    def apply(self, data: List[BootstrapResults]) -> List[BootstrapResults]:
        """
        Apply the filter to a list of bootstrap results.
        
        Args:
            data: A list of `BootstrapResults` to be filtered.
        
        Returns:
            A filtered list of `BootstrapResults` that meet the criteria defined by the filter implementation.
        """
        ...

class MADFilter(Filter):
    """
    A filter that removes bootstrap results whose best scores are outside a specified range based on the median and median absolute deviation (MAD).
    
    The median absolute deviation is `MAD = median(|s_i - median(s)|)`, computed over the best scores `s_i`. A result is kept when its best score lies in `[median - k*MAD, median + k*MAD]`; using the median and MAD makes the cut-off robust to outlying scores.
    
    Attributes:
        k: A float that determines the threshold for filtering. Results with best scores outside the range [median - k * MAD, median + k * MAD] will be filtered out.
    """
    
    def __init__(self, k: float = 0.5) -> None:
        self.k = k

    def apply(self, data: List[BootstrapResults]) -> List[BootstrapResults]:
        """
        Apply the MAD filter to a list of bootstrap results.
        
        Args:
            data: A list of `BootstrapResults` to be filtered.
            
        Returns:
            A filtered list of `BootstrapResults` where the best scores are within k times the MAD from the median.
        """
        
        scores = numpy.asarray([d.best_score for d in data], dtype=float)
        median = numpy.median(scores)
        mad = numpy.median(numpy.abs(scores - median))
        low, high = median - self.k * mad, median + self.k * mad
        return [d for d in data if low <= d.best_score <= high]

class ICFilter(Filter):
    """
    A filter that removes bootstrap results whose best scores are outside a specified confidence interval.
    
    Assuming the best scores are approximately normal, the interval is `[mean - z*std, mean + z*std]`, where `mean` and `std` are taken over the best scores and `z = Phi^{-1}(0.5 + confidence/2)` is the standard-normal quantile for the target confidence. A result is kept when its best score lies inside this interval.
    
    Attributes:
        confidence: A float representing the confidence level for the interval. Results with best scores outside this interval will be filtered out.
    """
    
    def __init__(self, confidence: float = 0.68) -> None:
        self.confidence = confidence

    def apply(self, data: List[BootstrapResults]) -> List[BootstrapResults]:
        """
        Apply the confidence interval filter to a list of bootstrap results.
        
        Args:
            data: A list of `BootstrapResults` to be filtered.
        
        Returns:
            A filtered list of `BootstrapResults` where the best scores are within the specified confidence interval
        """
        
        from statistics import NormalDist
        scores = numpy.asarray([d.best_score for d in data], dtype=float)
        z = NormalDist().inv_cdf(0.5 + self.confidence / 2)
        mean, std = scores.mean(), scores.std()
        low, high = mean - z * std, mean + z * std
        return [d for d in data if low <= d.best_score <= high]

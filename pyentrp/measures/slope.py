"""Slope entropy, from the patterns of small and large differences."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import SupportsFloat, SupportsIndex

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import as_float_without_integer_offset
from pyentrp._common.validation import (
    FloatArray,
    IntArray,
    Series,
    check_integer,
    settle,
)
from pyentrp.distributions.distribution import Distribution  # noqa: TC001 - runtime annotation
from pyentrp.distributions.estimators import observations
from pyentrp.distributions.information import shannon
from pyentrp.distributions.patterns import pattern_distribution, window_codes
from pyentrp.distributions.pooling import mean_distribution
from pyentrp.measure import DerivedSeries, FittedStatistic, compute_statistic


class SlopeFrequency(StrEnum):
    """What slope entropy divides each pattern count by.

    - WINDOWS: the number of windows, which gives probabilities.
    - PATTERNS: the number of distinct patterns, as in the original algorithm.
    """

    WINDOWS = "windows"
    PATTERNS = "patterns"

    __repr__ = Enum.__str__


def slope_symbols(x: FloatArray, gamma: float, delta: float) -> IntArray:
    """Map each difference of consecutive samples to one of -2, -1, 0, 1, 2 (stored as 0 .. 4)."""
    with np.errstate(over="ignore"):  # a difference that overflows to inf is rightly beyond both thresholds
        d = np.diff(x)
    # thresholds as in the paper: 0 for |d| <= delta, +-1 up to gamma inclusive, +-2 beyond
    symbols = np.full(len(d), 2, dtype=np.int64)
    symbols[d > delta] = 3
    symbols[d > gamma] = 4
    symbols[d < -delta] = 1
    symbols[d < -gamma] = 0
    return symbols


@dataclass(frozen=True, slots=True, init=False)
class SlopePatterns:
    """Count the patterns of small and large differences in windows of a series, see `slope_entropy`.

    Attributes
    ----------
    m : int, default=3
        Window length (m >= 2): a pattern holds m - 1 differences.
    gamma : float, default=1.0
        Threshold between small and large slopes (gamma > delta).
    delta : float, default=1e-3
        Threshold for a flat step (delta >= 0).

    """

    m: int
    gamma: float
    delta: float

    def __init__(self, *, m: SupportsIndex = 3, gamma: SupportsFloat = 1.0, delta: SupportsFloat = 1e-3) -> None:
        m = check_integer("m", m, 2)
        gamma, delta = float(gamma), float(delta)
        if not delta >= 0:
            raise ValueError("delta must be >= 0.")
        if not gamma > delta:
            raise ValueError("gamma must be greater than delta.")
        settle(self, m=m, gamma=gamma, delta=delta)

    def fit(self, original: Series) -> FittedStatistic[Distribution]:
        """Return the fitted statistic of slope pattern distributions. There is nothing to calibrate."""
        return FittedStatistic(self._compute, min_length=self.m, pool=mean_distribution, location_invariant=True)

    def _compute(self, derived: DerivedSeries) -> Distribution:
        # in bytes: a pattern space too large for integer IDs has one row per pattern
        x = as_float_without_integer_offset(derived.series)
        symbols = slope_symbols(x, self.gamma, self.delta).astype(np.int8)
        codes = window_codes(symbols, 5, self.m - 1, delay=1)
        return pattern_distribution(codes, None, 5 ** (self.m - 1), ("slope", self.m, self.gamma, self.delta))


def slope_pattern_entropy(patterns: Distribution, *, frequency: SlopeFrequency = SlopeFrequency.WINDOWS) -> float:
    """Return the functional of slope entropy in bits, -sum p log2 p over the pattern frequencies p.

    WINDOWS divides each pattern count by the number of windows, which is the Shannon entropy. PATTERNS divides by
    the number of distinct patterns, as in the original algorithm, see `slope_entropy`.

    """
    match SlopeFrequency(frequency):
        case SlopeFrequency.WINDOWS:
            return shannon(patterns)
        case SlopeFrequency.PATTERNS:
            # The counts divided by the number of distinct patterns do not sum to 1: no entropy of a distribution.
            counts, _ = observations(patterns)
            counts = counts[counts > 0]
            p = counts / len(counts)
            # subtracting from 0 gives +0.0 where a negation gives -0.0
            return float(0.0 - np.dot(p, np.log2(p)))


def slope_entropy(
    time_series: ArrayLike,
    *,
    m: SupportsIndex = 3,
    gamma: SupportsFloat = 1.0,
    delta: SupportsFloat = 1e-3,
    frequency: SlopeFrequency = SlopeFrequency.WINDOWS,
) -> float:
    """Calculate slope entropy (SlopEn): the entropy of the patterns of small and large differences.

    Each difference d of consecutive samples becomes one of five symbols. The symbol is 0 if ``|d| <= delta``. It is
    +1 or -1 if ``delta < |d| <= gamma``, and +2 or -2 beyond gamma, with the sign of d. A window of m samples gives a
    pattern of m - 1 symbols, and slope entropy is -sum p log2 p over the pattern frequencies p (see `frequency`).
    Unlike permutation entropy, it keeps some amplitude information.

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of finite values.
    m : int, default=3
        Window length (m >= 2).
    gamma : float, default=1.0
        Threshold between small and large slopes (gamma > delta). A gamma of 1 is a 45 degree slope.
    delta : float, default=1e-3
        Threshold for a flat step (delta >= 0).
    frequency : SlopeFrequency, default=SlopeFrequency.WINDOWS
        What each pattern count is divided by. WINDOWS is the number of windows, which gives probabilities.
        PATTERNS is the number of distinct patterns, as in the original algorithm. Its results may be negative and
        depend on the length of the series, so use it only to compare with values from the literature.

    Returns
    -------
    slopen : float
        Slope entropy in bits.

    Raises
    ------
    TypeError
        If m is not an integer.
    ValueError
        If m < 2, delta < 0, gamma <= delta, frequency is unknown, or time_series is not 1D, contains
        non-finite values or has fewer than m samples.

    References
    ----------
    .. [1] Cuesta-Frau, D. (2019). Slope entropy: A new time series complexity estimator based on both
           symbolic patterns and amplitude information. Entropy, 21(12), 1167.

    Examples
    --------
    The series is the worked example in Appendix A of Cuesta-Frau (2019), which reports 5.29 (truncated).
    Only ``frequency=SlopeFrequency.PATTERNS`` reproduces that value:

    >>> x = [8.2, 8.1, 4.4, 3.6, 5.3, 5.4, 8.3, 1.9, 3.7, 8.6, 9.6, 9, 6, 8.7, 6.7, 3.3, 2,
    ...      2.5, 2.7, 4.6, 9.1, 1, 3.1, 1.7, 4.1, 3.8, 6.4, 1.3, 5.7, 3.4, 2.4, 2.1, 4.2]
    >>> round(slope_entropy(x, m=3), 4)
    3.5389
    >>> round(slope_entropy(x, m=3, frequency=SlopeFrequency.PATTERNS), 4)
    5.2967

    """
    statistic = SlopePatterns(m=m, gamma=gamma, delta=delta)
    frequency = SlopeFrequency(frequency)
    return slope_pattern_entropy(compute_statistic(time_series, statistic), frequency=frequency)

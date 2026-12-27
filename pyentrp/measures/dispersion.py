"""Dispersion entropy and reverse dispersion entropy, from the patterns of amplitude classes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, StrEnum
from functools import partial
from statistics import NormalDist
from typing import SupportsIndex

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import integer_offset, mean_and_std, window_length
from pyentrp._common.validation import (
    FloatArray,
    IntArray,
    Series,
    check_boolean,
    check_integer,
    check_length,
    settle,
    validate_series,
)
from pyentrp.distributions.distribution import Distribution  # noqa: TC001 - runtime annotation
from pyentrp.distributions.information import disequilibrium, shannon
from pyentrp.distributions.patterns import PatternSequence, pattern_distribution, window_codes
from pyentrp.distributions.pooling import mean_distribution
from pyentrp.measure import DerivedSeries, FittedStatistic, SeriesKind, compute_statistic


class DispersionMapping(StrEnum):
    """How dispersion entropy scales samples to [0, 1] before it cuts them into classes.

    - NCDF: the normal cumulative distribution function with the mean and standard deviation of the series.
    - LINEAR: from the smallest to the largest sample.
    """

    NCDF = "ncdf"
    LINEAR = "linear"

    __repr__ = Enum.__str__


def mapping_reference(time_series: Series, mapping: DispersionMapping) -> tuple[float, float]:
    """Return the two numbers used to scale values: mean and std for NCDF, minimum and maximum for LINEAR.

    Both are 0.0 for a constant or empty series. A constant series is detected from its minimum and maximum, because
    the std of a constant float series may be a tiny nonzero number.

    """
    if time_series.size == 0:
        return 0.0, 0.0
    low, high = float(np.min(time_series)), float(np.max(time_series))
    if low == high:
        return 0.0, 0.0
    match mapping:
        case DispersionMapping.NCDF:
            return mean_and_std(time_series)
        case DispersionMapping.LINEAR:
            return low, high


def map_to_classes(
    time_series: Series, classes: int, mapping: DispersionMapping, reference: tuple[float, float] | None = None
) -> IntArray:
    """Map every sample to a class from 1 to `classes`.

    The sample is scaled to y in [0, 1], with the normal CDF for NCDF or min-max scaling for LINEAR. It then
    gets the class floor(classes * y) + 1, clamped to [1, classes]. A value on a class boundary belongs to the
    higher class. If the reference has no spread, every sample gets the middle class, classes // 2 + 1.

    `reference` holds the two numbers that `mapping_reference` returns. By default they come from the series itself. The
    multiscale procedures pass those of the original series (see `DispersionPatterns`), as Azami et al. do for NCDF.

    """
    first, second = mapping_reference(time_series, mapping) if reference is None else reference
    if (second == 0) if mapping == DispersionMapping.NCDF else (first == second):
        return np.full(len(time_series), classes // 2 + 1, dtype=np.int64)

    # Differences of values near the largest float overflow. Halving all of them leaves the quotients as they are.
    peak = max(float(np.max(np.abs(time_series), initial=0.0)), abs(first), abs(second))
    if peak > np.finfo(float).max / 2:
        time_series, first, second = time_series / 2, first / 2, second / 2

    match mapping:
        case DispersionMapping.NCDF:
            zscores = (time_series - first) / second
            normal = NormalDist()
            boundaries = [normal.inv_cdf(k / classes) for k in range(1, classes)]
            if classes > 16:
                return np.searchsorted(boundaries, zscores, side="right").astype(np.int64) + 1
            # a few vectorized comparisons are faster than a binary search per value
            labels = np.ones(len(zscores), dtype=np.int64)
            for b in boundaries:
                labels += zscores >= b
            return labels
        case DispersionMapping.LINEAR:
            # Block variances can lie far outside the original range. Bound the values
            # before the integer conversion so large positive values enter the top class.
            y = np.clip((time_series - first) / (second - first), 0.0, 1.0)
            return np.minimum(np.floor(classes * y).astype(np.int64) + 1, classes)


@dataclass(frozen=True, slots=True, init=False)
class DispersionPatterns:
    """Count the patterns of the amplitude classes, or of the class changes, in windows of a series.

    The mapping to classes is calibrated on the original series. Means keep it, as in Azami et al. Half differences
    keep its spread and are centered on 0. Variances have another unit, so each series of variances is mapped with
    its own statistics.

    Attributes
    ----------
    classes : int, default=3
        Number of classes (>= 2).
    m : int, default=3
        Embedding dimension: the number of samples in a window (>= 1, and >= 2 with `fluctuation`).
    delay : int, default=1
        Time delay between the samples of a window (>= 1).
    mapping : DispersionMapping, default=DispersionMapping.NCDF
        How samples are scaled to [0, 1] before they are cut into classes: NCDF or LINEAR, see `dispersion_entropy`.
    fluctuation : bool, default=False
        If True, a pattern is the m - 1 class changes inside a window.

    """

    classes: int
    m: int
    delay: int
    mapping: DispersionMapping
    fluctuation: bool

    def __init__(
        self,
        *,
        classes: SupportsIndex = 3,
        m: SupportsIndex = 3,
        delay: SupportsIndex = 1,
        mapping: DispersionMapping = DispersionMapping.NCDF,
        fluctuation: bool = False,
    ) -> None:
        classes = check_integer("classes", classes, 2)
        m = check_integer("m", m, 1)
        delay = check_integer("delay", delay, 1)
        mapping = DispersionMapping(mapping)
        fluctuation = check_boolean("fluctuation", fluctuation)
        if fluctuation and m < 2:
            raise ValueError("m must be >= 2 with fluctuation=True (patterns are the m - 1 class changes).")
        settle(self, classes=classes, m=m, delay=delay, mapping=mapping, fluctuation=fluctuation)

    def fit(self, original: Series) -> FittedStatistic[Distribution]:
        """Calibrate the mapping to classes on the original series."""
        offset = integer_offset(original)
        reference = mapping_reference(_without_offset(original, offset), self.mapping)
        return FittedStatistic(
            partial(self._compute, reference, offset),
            window_length(self.m, self.delay),
            mean_distribution,
            location_invariant=True,
        )

    def encode(self, time_series: ArrayLike) -> PatternSequence:
        """Return the pattern of every window, in time order."""
        series = validate_series(time_series, keep_integer=True)
        check_length(series, window_length(self.m, self.delay))
        offset = integer_offset(series)
        x = _without_offset(series, offset)
        reference = mapping_reference(x, self.mapping)
        return PatternSequence._from_encoded(
            self._codes(x, reference),
            None,
            m=self.m,
            delay=self.delay,
            total_outcomes=self._total_outcomes(),
            outcome_space=self._calibrated_space(reference, offset),
        )

    def _compute(self, reference: tuple[float, float], offset: int, derived: DerivedSeries) -> Distribution:
        match derived.kind:
            case SeriesKind.MEAN:
                # only means keep the level of the series
                series = _without_offset(derived.series, offset)
                outcome_space = self._calibrated_space(reference, offset)
            case SeriesKind.VARIANCE:
                series = _without_offset(derived.series, 0)
                reference = mapping_reference(series, self.mapping)
                outcome_space = self._outcome_space("per series")
            case SeriesKind.DIFFERENCE:
                series = _without_offset(derived.series, 0)
                match self.mapping:
                    case DispersionMapping.NCDF:
                        reference = (0.0, reference[1])
                    case DispersionMapping.LINEAR:
                        # Half differences of a series within a range lie in [-range / 2, range / 2].
                        half = reference[1] / 2 - reference[0] / 2
                        reference = (-half, half)
                outcome_space = self._calibrated_space(reference, 0)
        return pattern_distribution(self._codes(series, reference), None, self._total_outcomes(), outcome_space)

    def _pattern_space(self) -> tuple[int, int]:
        """Return the number of symbols and the length of a pattern: classes, or the changes between them."""
        return (2 * self.classes - 1, self.m - 1) if self.fluctuation else (self.classes, self.m)

    def _total_outcomes(self) -> int:
        n_symbols, length = self._pattern_space()
        return n_symbols**length

    def _calibrated_space(self, reference: tuple[float, float], offset: int) -> tuple[object, ...]:
        """Define the outcomes of a mapping whose reference is relative to `offset`."""
        return self._outcome_space("fixed", *reference, *((offset,) if offset else ()))

    def _outcome_space(self, *calibration: object) -> tuple[object, ...]:
        return ("dispersion", self.classes, self.m, self.delay, self.mapping, self.fluctuation, *calibration)

    def _codes(self, x: Series, reference: tuple[float, float]) -> IntArray:
        """Return the pattern of every window: an integer ID, or a row of symbols if IDs would overflow."""
        classes, delay = self.classes, self.delay
        n_symbols, length = self._pattern_space()
        symbols = map_to_classes(x, classes, self.mapping, reference) - 1
        if self.fluctuation:
            # Changes shifted to 0 .. 2 * classes - 2.
            symbols = symbols[delay:] - symbols[:-delay] + (classes - 1)
        return window_codes(symbols, n_symbols, length, delay)


def _without_offset(x: Series, offset: int) -> FloatArray:
    """Return the series in float64, subtracting an `integer_offset` before anything is rounded."""
    return (x - offset if offset else x).astype(float, copy=False)


def dispersion_entropy(
    time_series: ArrayLike,
    *,
    classes: SupportsIndex = 3,
    m: SupportsIndex = 3,
    delay: SupportsIndex = 1,
    mapping: DispersionMapping = DispersionMapping.NCDF,
    normalize: bool = False,
    fluctuation: bool = False,
) -> float:
    """Calculate dispersion entropy (DispEn): the entropy of the patterns of amplitude classes.

    Each sample is mapped to one of a few classes by its amplitude. An embedding vector (window) of `m` samples gives a
    pattern of classes, and dispersion entropy is the entropy of the distribution of these patterns.

    Parameters
    ----------
    time_series : list | np.ndarray
        1D series of finite values, with at least (m - 1) * delay + 1 samples.
    classes : int, default=3
        Number of classes c used to discretize the time series (c >= 2).
    m : int, default=3
        Embedding dimension, the pattern length (m >= 1).
    delay : int, default=1
        Time delay between the samples of a window (>= 1).
    mapping : DispersionMapping, default=DispersionMapping.NCDF
        How samples are scaled to [0, 1] before they are cut into classes. NCDF applies the normal cumulative
        distribution function with the mean and standard deviation of the series. LINEAR scales from the
        smallest to the largest sample. Values exactly on a class boundary go to the higher class.
    normalize : bool, default=False
        Divide by log2(K), the largest entropy for K possible patterns, so the result is between 0 and 1. K is
        classes ** m, or (2 * classes - 1) ** (m - 1) with `fluctuation`.
    fluctuation : bool, default=False
        Calculate fluctuation-based dispersion entropy [2]. A pattern is then the sequence of the m - 1 class changes
        inside the window, which ignores the absolute level. It needs m >= 2.

    Returns
    -------
    de : float
        Dispersion entropy in bits, or between 0 and 1 if normalized.
        Returns 0.0 for a constant signal or a single observed pattern.

    Raises
    ------
    TypeError
        If classes, m or delay is not an integer, or normalize or fluctuation is not a boolean.
    ValueError
        If time_series is not 1D, contains non-finite values or is too short.
        If classes is below 2, or m or delay is below 1.
        If mapping is unknown, or m < 2 with fluctuation=True.

    References
    ----------
    .. [1] Rostaghi, M., & Azami, H. (2016). Dispersion entropy: A new efficient
           approach to measure the complexity of time series. IEEE Signal
           Processing Letters, 23(5), 610-614.
    .. [2] Azami, H., & Escudero, J. (2018). Amplitude- and fluctuation-based dispersion
           entropy. Entropy, 20(3), 210.

    Examples
    --------
    >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    >>> round(dispersion_entropy(x, classes=3, m=2, delay=1, normalize=True), 3)
    0.667

    """
    patterns = DispersionPatterns(classes=classes, m=m, delay=delay, mapping=mapping, fluctuation=fluctuation)
    return shannon(compute_statistic(time_series, patterns), normalize=normalize)


def reverse_dispersion_entropy(
    time_series: ArrayLike,
    *,
    classes: SupportsIndex = 3,
    m: SupportsIndex = 3,
    delay: SupportsIndex = 1,
    mapping: DispersionMapping = DispersionMapping.NCDF,
    normalize: bool = False,
    fluctuation: bool = False,
) -> float:
    """Calculate reverse dispersion entropy (RDE): the squared distance of the pattern distribution from uniform.

    RDE is the sum of ``(p - 1 / K) ** 2`` over all K possible patterns, including unobserved ones.
    It equals ``sum p ** 2 - 1 / K``, the disequilibrium of the distribution (`disequilibrium`). It is 0 for a uniform
    pattern distribution (white noise) and grows with regularity, the reverse of dispersion entropy.

    Parameters
    ----------
    time_series : list | np.ndarray
        1D series of finite values, with at least (m - 1) * delay + 1 samples.
    classes, m, delay, mapping
        As in `dispersion_entropy`.
    normalize : bool, default=False
        Divide by 1 - 1 / K, the value for a single pattern, so the result is between 0 and 1.
    fluctuation : bool, default=False
        Use the fluctuation-based patterns of `dispersion_entropy`. K is then (2 * classes - 1) ** (m - 1).

    Returns
    -------
    rde : float
        Reverse dispersion entropy (no unit), at least 0.

    Raises
    ------
    TypeError, ValueError
        As in `dispersion_entropy`.

    References
    ----------
    .. [1] Li, Y., Gao, X., & Wang, L. (2019). Reverse dispersion entropy: A new complexity measure
           for sensor signal. Sensors, 19(23), 5203.

    Examples
    --------
    >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    >>> round(reverse_dispersion_entropy(x, classes=3, m=2, normalize=True), 3)
    0.167

    """
    patterns = DispersionPatterns(classes=classes, m=m, delay=delay, mapping=mapping, fluctuation=fluctuation)
    return disequilibrium(compute_statistic(time_series, patterns), normalize=normalize)

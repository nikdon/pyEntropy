"""Compositions of the measures of symbol patterns: windows of amplitude classes, or of small and large differences."""

from __future__ import annotations

from functools import partial
from typing import SupportsFloat, SupportsIndex

from pyentrp._common.validation import check_boolean
from pyentrp.distributions import Distribution, disequilibrium, shannon
from pyentrp.measure import Measure
from pyentrp.measures import DispersionPatterns, SlopePatterns
from pyentrp.measures.dispersion import DispersionMapping
from pyentrp.measures.slope import SlopeFrequency, slope_pattern_entropy


def dispersion_entropy(
    *,
    classes: SupportsIndex = 3,
    m: SupportsIndex = 3,
    delay: SupportsIndex = 1,
    mapping: DispersionMapping = DispersionMapping.NCDF,
    normalize: bool = False,
    fluctuation: bool = False,
) -> Measure[Distribution, float]:
    """Compose dispersion entropy: the entropy of the patterns of amplitude classes.

    Parameters
    ----------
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
    Measure
        A measure whose result is in bits, or between 0 and 1 if normalized.

    References
    ----------
    .. [1] Rostaghi, M., & Azami, H. (2016). Dispersion entropy: A new efficient
           approach to measure the complexity of time series. IEEE Signal
           Processing Letters, 23(5), 610-614.
    .. [2] Azami, H., & Escudero, J. (2018). Amplitude- and fluctuation-based dispersion
           entropy. Entropy, 20(3), 210.

    """
    patterns = DispersionPatterns(classes=classes, m=m, delay=delay, mapping=mapping, fluctuation=fluctuation)
    normalize = check_boolean("normalize", normalize)
    return Measure(patterns, partial(shannon, normalize=normalize))


def reverse_dispersion_entropy(
    *,
    classes: SupportsIndex = 3,
    m: SupportsIndex = 3,
    delay: SupportsIndex = 1,
    mapping: DispersionMapping = DispersionMapping.NCDF,
    normalize: bool = False,
    fluctuation: bool = False,
) -> Measure[Distribution, float]:
    """Compose reverse dispersion entropy: the squared distance of the dispersion pattern distribution from uniform.

    Parameters
    ----------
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
        Divide by 1 - 1 / K, the value for a single pattern, so the result is between 0 and 1.
    fluctuation : bool, default=False
        Use fluctuation-based patterns: the m - 1 class changes inside the window, which ignore the absolute level. It
        needs m >= 2. K is then (2 * classes - 1) ** (m - 1).

    Returns
    -------
    Measure
        A measure whose result has no unit and is at least 0, or between 0 and 1 if normalized.

    References
    ----------
    .. [1] Li, Y., Gao, X., & Wang, L. (2019). Reverse dispersion entropy: A new complexity measure
           for sensor signal. Sensors, 19(23), 5203.

    """
    patterns = DispersionPatterns(classes=classes, m=m, delay=delay, mapping=mapping, fluctuation=fluctuation)
    normalize = check_boolean("normalize", normalize)
    return Measure(patterns, partial(disequilibrium, normalize=normalize))


def slope_entropy(
    *,
    m: SupportsIndex = 3,
    gamma: SupportsFloat = 1.0,
    delta: SupportsFloat = 1e-3,
    frequency: SlopeFrequency = SlopeFrequency.WINDOWS,
) -> Measure[Distribution, float]:
    """Compose slope entropy: the entropy of the patterns of small and large differences.

    Do not use ``frequency=SlopeFrequency.PATTERNS`` with `pyentrp.refined_composite_multiscale`. It raises ValueError,
    because that frequency needs counts. With ``pool=pyentrp.pooled_counts``, the result depends on the number of
    coarse-grained series.

    Parameters
    ----------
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
    Measure
        A measure whose result is in bits.

    References
    ----------
    .. [1] Cuesta-Frau, D. (2019). Slope entropy: A new time series complexity estimator based on both
           symbolic patterns and amplitude information. Entropy, 21(12), 1167.

    """
    frequency = SlopeFrequency(frequency)
    patterns = SlopePatterns(m=m, gamma=gamma, delta=delta)
    return Measure(patterns, partial(slope_pattern_entropy, frequency=frequency))

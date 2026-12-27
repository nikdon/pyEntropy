"""Compositions of the measures of ordinal patterns: the rank order of the samples in a short window."""

from __future__ import annotations

from functools import partial
from typing import SupportsFloat, SupportsIndex

from pyentrp._common.validation import check_boolean, check_order
from pyentrp.distributions import Distribution, jensen_shannon_complexity, renyi, shannon, tsallis
from pyentrp.measure import Measure
from pyentrp.measures import AmplitudeWeights, OrdinalPatterns, VarianceWeights


def permutation_entropy(
    *, order: SupportsIndex = 3, delay: SupportsIndex = 1, normalize: bool = False
) -> Measure[Distribution, float]:
    """Compose permutation entropy: the entropy of the ordinal patterns of short windows.

    Parameters
    ----------
    order : int, default=3
        Pattern length (1 <= order <= 20). The series should be much longer than factorial(order), the number
        of possible patterns.
    delay : int, default=1
        Time delay between the samples of a pattern.
    normalize : bool, default=False
        Divide by log2(factorial(order)), the largest entropy for that many patterns, so the result is between 0 and 1.

    Returns
    -------
    Measure
        A measure whose result is in bits, or between 0 and 1 if normalized.

    References
    ----------
    .. [1] Massimiliano Zanin et al. Permutation Entropy and Its Main
        Biomedical and Econophysics Applications: A Review.
        http://www.mdpi.com/1099-4300/14/8/1553/pdf

    .. [2] Bandt, C., & Pompe, B. (2002). Permutation entropy: a natural complexity
        measure for time series. Physical Review Letters, 88(17), 174102.

    """
    normalize = check_boolean("normalize", normalize)
    return Measure(OrdinalPatterns(order=order, delay=delay), partial(shannon, normalize=normalize))


def weighted_permutation_entropy(
    *, order: SupportsIndex = 2, delay: SupportsIndex = 1, normalize: bool = False
) -> Measure[Distribution, float]:
    """Compose weighted permutation entropy, in which each window adds its variance to the count of its ordinal pattern.

    Parameters
    ----------
    order : int, default=2
        Pattern length (1 <= order <= 20).
    delay : int, default=1
        Time delay between the samples of a pattern.
    normalize : bool, default=False
        Divide by log2(factorial(order)), the largest entropy for that many patterns, so the result is between 0 and 1.

    Returns
    -------
    Measure
        A measure whose result is in bits, or between 0 and 1 if normalized.

    References
    ----------
    .. [1] Fadlallah, B., Chen, B., Keil, A., & Príncipe, J. (2013). Weighted-permutation
           entropy: A complexity measure for time series incorporating amplitude information.
           Physical Review E, 87(2), 022911.

    """
    patterns = OrdinalPatterns(order=order, delay=delay, weights=VarianceWeights())
    normalize = check_boolean("normalize", normalize)
    return Measure(patterns, partial(shannon, normalize=normalize))


def amplitude_aware_permutation_entropy(
    *, order: SupportsIndex = 3, delay: SupportsIndex = 1, amplitude: SupportsFloat = 0.5, normalize: bool = False
) -> Measure[Distribution, float]:
    """Compose amplitude-aware permutation entropy, which weights each window by its values and steps.

    Parameters
    ----------
    order : int, default=3
        Pattern length (1 <= order <= 20).
    delay : int, default=1
        Time delay between the samples of a pattern.
    amplitude : float, default=0.5
        A in [0, 1], the share of the mean absolute value in the weight. The rest goes to the mean absolute step.
    normalize : bool, default=False
        Divide by log2(factorial(order)), the largest entropy for that many patterns, so the result is between 0 and 1.

    Returns
    -------
    Measure
        A measure whose result is in bits, or between 0 and 1 if normalized.

    References
    ----------
    .. [1] Azami, H., & Escudero, J. (2016). Amplitude-aware permutation entropy: Illustration in spike
           detection and signal segmentation. Computer Methods and Programs in Biomedicine, 128, 40-51.

    """
    patterns = OrdinalPatterns(order=order, delay=delay, weights=AmplitudeWeights(amplitude=amplitude))
    normalize = check_boolean("normalize", normalize)
    return Measure(patterns, partial(shannon, normalize=normalize))


def renyi_permutation_entropy(
    *, order: SupportsIndex = 3, delay: SupportsIndex = 1, q: SupportsFloat = 2.0, normalize: bool = False
) -> Measure[Distribution, float]:
    """Compose Rényi permutation entropy: the Rényi entropy of the ordinal patterns.

    Parameters
    ----------
    order : int, default=3
        Pattern length (1 <= order <= 20).
    delay : int, default=1
        Time delay between the samples of a pattern.
    q : float, default=2
        Order of the Rényi entropy: a finite number > 0 other than 1.
    normalize : bool, default=False
        Divide by log2(factorial(order)), so the result is between 0 and 1.

    Returns
    -------
    Measure
        A measure whose result is in bits, or between 0 and 1 if normalized.

    Raises
    ------
    TypeError
        If order or delay is not an integer, or normalize is not a boolean.
    ValueError
        If order, delay or q is out of range.

    References
    ----------
    .. [1] Liang, Z., et al. (2015). EEG entropy measures in anesthesia. Frontiers in Computational Neuroscience,
           9, 16. https://doi.org/10.3389/fncom.2015.00016

    Examples
    --------
    >>> round(renyi_permutation_entropy(order=2)([4, 7, 9, 10, 6, 11, 3]), 3)
    0.848

    """
    normalize = check_boolean("normalize", normalize)
    return Measure(
        OrdinalPatterns(order=order, delay=delay),
        partial(renyi, q=check_order(q), normalize=normalize),
    )


def tsallis_permutation_entropy(
    *, order: SupportsIndex = 3, delay: SupportsIndex = 1, q: SupportsFloat = 2.0, normalize: bool = False
) -> Measure[Distribution, float]:
    """Compose Tsallis permutation entropy: the Tsallis entropy of the ordinal patterns.

    Parameters
    ----------
    order : int, default=3
        Pattern length (1 <= order <= 20).
    delay : int, default=1
        Time delay between the samples of a pattern.
    q : float, default=2
        Entropic index of the Tsallis entropy: a finite number > 0 other than 1.
    normalize : bool, default=False
        Divide by the entropy of factorial(order) equally frequent patterns, so the result is between 0 and 1.

    Returns
    -------
    Measure
        A measure whose result has no unit.

    Raises
    ------
    TypeError
        If order or delay is not an integer, or normalize is not a boolean.
    ValueError
        If order, delay or q is out of range.

    References
    ----------
    .. [1] Zunino, L., Pérez, D., Kowalski, A., et al. (2008). Fractional Brownian motion, fractional Gaussian noise,
           and Tsallis permutation entropy. Physica A, 387, 6057-6068. https://doi.org/10.1016/j.physa.2008.07.004

    Examples
    --------
    >>> round(tsallis_permutation_entropy(order=2)([4, 7, 9, 10, 6, 11, 3]), 3)
    0.444

    """
    normalize = check_boolean("normalize", normalize)
    return Measure(
        OrdinalPatterns(order=order, delay=delay),
        partial(tsallis, q=check_order(q), normalize=normalize),
    )


def statistical_complexity(*, order: SupportsIndex = 3, delay: SupportsIndex = 1) -> Measure[Distribution, float]:
    """Compose statistical complexity, which is low for ordered and for random series and higher in between.

    Parameters
    ----------
    order : int, default=3
        Pattern length (1 <= order <= 20).
    delay : int, default=1
        Time delay between the samples of a pattern.

    Returns
    -------
    Measure
        A measure whose result is between 0 and 1.

    References
    ----------
    .. [1] Rosso, O. A., Larrondo, H. A., Martin, M. T., Plastino, A., & Fuentes, M. A. (2007).
           Distinguishing noise from chaos. Physical Review Letters, 99(15), 154102.
    .. [2] Lamberti, P. W., Martin, M. T., Plastino, A., & Rosso, O. A. (2004). Intensive entropic
           non-triviality measure. Physica A, 334(1-2), 119-131.

    """
    return Measure(OrdinalPatterns(order=order, delay=delay), jensen_shannon_complexity)


def complexity_entropy_causality_plane(
    *, order: SupportsIndex = 3, delay: SupportsIndex = 1
) -> Measure[Distribution, dict[str, float]]:
    """Compose the complexity-entropy causality plane: two coordinates that tell noise from chaos.

    Parameters
    ----------
    order : int, default=3
        Pattern length (1 <= order <= 20).
    delay : int, default=1
        Time delay between the samples of a pattern.

    Returns
    -------
    Measure
        A measure with two results. "H" is the normalized permutation entropy and "C" the statistical complexity.

    Raises
    ------
    TypeError
        If order or delay is not an integer.
    ValueError
        If order or delay is out of range.

    References
    ----------
    .. [1] Rosso, O. A., Larrondo, H. A., Martin, M. T., Plastino, A., & Fuentes, M. A. (2007). Distinguishing noise
           from chaos. Physical Review Letters, 99(15), 154102.

    Examples
    --------
    >>> point = complexity_entropy_causality_plane(order=3)([4, 7, 9, 10, 6, 11, 3])
    >>> {name: round(value, 3) for name, value in point.items()}
    {'H': 0.589, 'C': 0.29}

    """
    return Measure(
        OrdinalPatterns(order=order, delay=delay),
        {"H": partial(shannon, normalize=True), "C": jensen_shannon_complexity},
    )

"""Ordinal patterns: permutation entropy, its weighted variants and statistical complexity."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import SupportsFloat, SupportsIndex, cast

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.batch import read_only_view
from pyentrp._common.signal import as_float_without_integer_offset, rescale_signal, window_length
from pyentrp._common.validation import (
    FloatArray,
    IntArray,
    Series,
    check_fraction,
    check_integer,
    check_length,
    settle,
    validate_series,
)
from pyentrp.distributions.distribution import Distribution  # noqa: TC001 - runtime annotation
from pyentrp.distributions.information import jensen_shannon_complexity, shannon
from pyentrp.distributions.patterns import PatternSequence, pattern_distribution
from pyentrp.distributions.pooling import mean_distribution
from pyentrp.measure import DerivedSeries, FittedStatistic, compute_statistic

# largest permutation order: pattern ids go up to order! - 1, and 20! - 1 is the last that fits in int64.
MAX_PERMUTATION_ORDER = 20


def lehmer_codes(x: Series, order: int, delay: int) -> IntArray:
    """Encode the ordinal pattern of every window (embedding vector) as an integer in [0, order! - 1].

    The pattern is encoded as a Lehmer code (inversion table) in the factorial number
    system. It is built from vectorized pairwise comparisons, so no per-window sorting
    is needed. Ties are ranked by position (the earlier sample comes first), which
    matches a stable argsort. The ids have the smallest unsigned dtype that holds
    order! - 1, or int64 for order >= 13.

    """
    n = len(x)
    n_win = n - (order - 1) * delay
    if order == 1:
        return np.zeros(n_win, dtype=np.uint8)

    # comps[k - 1][i] == 1 when x[i + k * delay] < x[i]
    comps = [(x[k * delay :] < x[: n - k * delay]).view(np.uint8) for k in range(1, order)]
    if order == 2:
        return comps[0]
    if order == 3:
        # The two Lehmer digits have weights 2 and 1, and all six codes fit in uint8.
        codes = comps[0][:n_win] + comps[1]
        codes *= 2
        codes += comps[0][delay:]
        return codes

    max_id = math.factorial(order)
    # not uint64, which np.bincount of NumPy 1.26 does not accept
    dtype = np.min_scalar_type(max_id - 1) if max_id <= 2**32 else np.int64

    # digit 0: number of later samples that are smaller than the first sample of the window
    l_buf = comps[0][:n_win].copy()
    for k in range(2, order):
        l_buf += comps[k - 1][:n_win]

    # digit i (radix order - i): the same count for the i-th sample, Horner-style
    lehmer = l_buf.astype(dtype)
    for i in range(1, order - 1):
        s = i * delay
        n_terms = order - 1 - i
        lehmer *= order - i
        if n_terms == 1:
            lehmer += comps[0][s : s + n_win]
        else:
            np.copyto(l_buf, comps[0][s : s + n_win])
            for k in range(2, n_terms + 1):
                l_buf += comps[k - 1][s : s + n_win]
            lehmer += l_buf
    return lehmer


def variance_weights(x: FloatArray, order: int, delay: int) -> FloatArray:
    """Return weights proportional to the variance of every window (embedding vector).

    They are computed from the differences to the first sample, so a constant offset does not change them.
    All windows share a binary scale, so that squaring the largest differences does not overflow, even if larger
    signal values appear in other windows.

    """
    n_win = len(x) - (order - 1) * delay
    if order == 1:
        return np.zeros(n_win)

    x = rescale_signal(x, headroom=1)
    x0 = x[:n_win]
    d: FloatArray = x[delay : delay + n_win] - x0
    if order == 2:
        return rescale_signal(d) ** 2

    # Find one scale for all differences before squaring. Reuse a single
    # temporary column instead of materializing the entire embedding.
    peak = np.max(np.abs(d))
    diff = np.empty_like(d)
    for k in range(2, order):
        np.subtract(x[k * delay : k * delay + n_win], x0, out=diff)
        peak = max(peak, np.max(np.abs(diff)))
    scale = math.ldexp(0.5, math.frexp(peak)[1])
    np.divide(d, scale, out=d)
    sum_d: FloatArray = d.copy()
    sum_d2 = np.square(d)
    for k in range(2, order):
        np.subtract(x[k * delay : k * delay + n_win], x0, out=d)
        np.divide(d, scale, out=d)
        sum_d += d
        np.square(d, out=d)
        sum_d2 += d

    # order * sum(d**2) - sum(d)**2 == order**2 * var(window)
    sum_d2 *= order
    np.square(sum_d, out=d)
    sum_d2 -= d
    np.maximum(sum_d2, 0.0, out=sum_d2)
    return sum_d2


def amplitude_weights(x: Series, order: int, delay: int, amplitude: float) -> FloatArray:
    """Return weights that mix the mean absolute value and the mean absolute step of every window."""
    # At most order absolute values or order - 1 differences are added.
    xf = rescale_signal(x.astype(np.float64, copy=False), headroom=(2 * order).bit_length())
    # The level needs the offset of large integers, and their steps are lost with it. Integers are never rescaled.
    xs = as_float_without_integer_offset(x) if x.dtype.kind in "iu" else xf
    n_win = len(xf) - (order - 1) * delay
    level = np.abs(xf[:n_win])
    step = np.zeros(n_win)
    for k in range(1, order):
        level += np.abs(xf[k * delay : k * delay + n_win])
        step += np.abs(xs[k * delay : k * delay + n_win] - xs[(k - 1) * delay : (k - 1) * delay + n_win])
    if amplitude == 0.0:
        weights = step
    else:
        weights = (amplitude / order) * level
        if order > 1:
            weights += ((1.0 - amplitude) / (order - 1)) * step
    return rescale_signal(weights)


# Returns one nonnegative weight for each window of a series, given the order and the delay of the windows
WindowWeights = Callable[[Series, int, int], FloatArray]


@dataclass(frozen=True, slots=True)
class VarianceWeights:
    """Weight each window by its variance, as in weighted permutation entropy.

    The returned weights are proportional to the variances of the windows, but they are not the variances. A common
    factor, which depends on the series, the order and the delay, keeps large values from overflowing. Compare only
    weights from the same series and settings. The entropy does not depend on the factor.

    """

    def __call__(self, x: Series, order: int, delay: int) -> FloatArray:
        """Return the weight of each window of `order` samples taken `delay` apart."""
        return variance_weights(as_float_without_integer_offset(x), order, delay)


@dataclass(frozen=True, slots=True, init=False)
class AmplitudeWeights:
    """Weight each window by its level and step sizes, as in amplitude-aware permutation entropy.

    The returned weights are scaled by a common factor, which depends on the series, the order, the delay and
    `amplitude`. Compare only weights from the same series and settings. The entropy does not depend on the factor.

    Attributes
    ----------
    amplitude : float
        Share of the mean absolute value in the weight, in [0, 1]. The rest goes to the mean absolute step.

    """

    amplitude: float

    def __init__(self, *, amplitude: SupportsFloat = 0.5) -> None:
        settle(self, amplitude=check_fraction("amplitude", amplitude, closed=True))

    def __call__(self, x: Series, order: int, delay: int) -> FloatArray:
        """Return the weight of each window of `order` samples taken `delay` apart."""
        return amplitude_weights(x, order, delay, self.amplitude)


@dataclass(frozen=True, slots=True, init=False)
class OrdinalPatterns:
    """The distribution of the ordinal patterns of `order` samples taken `delay` apart.

    Patterns are identified by Lehmer IDs, and earlier samples rank first when values tie. Use `encode` to keep the
    patterns in time order.

    Attributes
    ----------
    order : int
        Number of samples in a pattern (1 <= order <= 20).
    delay : int
        Time delay between the samples of a pattern (>= 1).
    weights : callable or None
        Gives the weight of each window: `VarianceWeights`, `AmplitudeWeights`, or a function of the series, order and
        delay. With None, each window counts once.

    """

    order: int
    delay: int
    weights: WindowWeights | None

    def __init__(
        self, *, order: SupportsIndex = 3, delay: SupportsIndex = 1, weights: WindowWeights | None = None
    ) -> None:
        if weights is not None and (isinstance(weights, type) or not callable(weights)):
            raise TypeError("weights must be a function of the series, order and delay, such as VarianceWeights().")
        settle(
            self,
            order=check_integer("order", order, 1, MAX_PERMUTATION_ORDER),
            delay=check_integer("delay", delay, 1),
            weights=weights,
        )

    def fit(self, original: Series) -> FittedStatistic[Distribution]:
        """Return the fitted statistic of ordinal pattern distributions. There is nothing to calibrate."""
        # the level matters to amplitude weights, and may matter to the weights of the caller
        # as object: a type checker takes these cases for unreachable, because WindowWeights is an alias of Callable
        match cast("object", self.weights):
            case None | VarianceWeights() | AmplitudeWeights(amplitude=0.0):
                invariant = True
            case _:
                invariant = False
        return FittedStatistic(
            self._compute, window_length(self.order, self.delay), mean_distribution, location_invariant=invariant
        )

    def encode(self, time_series: ArrayLike) -> PatternSequence:
        """Return the pattern of every window, in time order."""
        x = validate_series(time_series, keep_integer=True)
        check_length(x, window_length(self.order, self.delay))
        return PatternSequence._from_encoded(
            lehmer_codes(x, self.order, self.delay),
            self._weights(x),
            m=self.order,
            delay=self.delay,
            total_outcomes=math.factorial(self.order),
            outcome_space=self._outcome_space(),
        )

    def _compute(self, derived: DerivedSeries) -> Distribution:
        x = derived.series
        return pattern_distribution(
            lehmer_codes(x, self.order, self.delay),
            self._weights(x),
            math.factorial(self.order),
            self._outcome_space(),
        )

    def _weights(self, x: Series) -> FloatArray | None:
        if self.weights is None:
            return None
        # an own copy: the result may be a view of the series, which a PatternSequence would make read-only
        weights = np.array(self.weights(read_only_view(x), self.order, self.delay), dtype=float)
        n_windows = len(x) - window_length(self.order, self.delay) + 1
        if weights.shape != (n_windows,) or not (weights.min() >= 0 and weights.max() < math.inf):
            raise ValueError("weights must return one finite nonnegative number for each window.")
        return weights

    def _outcome_space(self) -> tuple[object, ...]:
        """Define the outcomes. Pooling distributions with different outcome spaces raises ValueError."""
        return ("ordinal", self.order, self.delay, "stable", self.weights)


def permutation_entropy(
    time_series: ArrayLike,
    *,
    order: SupportsIndex = 3,
    delay: SupportsIndex = 1,
    normalize: bool = False,
) -> float:
    """Calculate permutation entropy (PE): the entropy of the ordinal patterns of short windows.

    Each window of `order` samples gives an ordinal pattern: the ranking of its values, whatever their size. Equal
    values are ranked by position. Permutation entropy is the entropy of the distribution of these patterns.

    Parameters
    ----------
    time_series : list | np.ndarray
        1D series of finite values.
    order : int, default=3
        Pattern length (1 <= order <= 20). The series should be much longer than factorial(order), the number
        of possible patterns.
    delay : int, default=1
        Time delay between the samples of a pattern.
    normalize : bool, default=False
        Divide by log2(factorial(order)), the largest entropy for that many patterns, so the result is between 0 and 1.

    Returns
    -------
    pe : float
        Permutation entropy in bits, or between 0 and 1 if normalized. 0.0 when only one
        pattern occurs, as in a constant or a rising series.

    Raises
    ------
    TypeError
        If order or delay is not an integer, or normalize is not a boolean.
    ValueError
        If order or delay is below 1, or order is above 20.
        If time_series is not 1D, contains non-finite values or has fewer than (order - 1) * delay + 1
        samples.

    References
    ----------
    .. [1] Massimiliano Zanin et al. Permutation Entropy and Its Main
        Biomedical and Econophysics Applications: A Review.
        http://www.mdpi.com/1099-4300/14/8/1553/pdf

    .. [2] Bandt, C., & Pompe, B. (2002). Permutation entropy: a natural complexity
        measure for time series. Physical Review Letters, 88(17), 174102.

    Examples
    --------
    1. Permutation entropy with order 2

        >>> x = [4, 7, 9, 10, 6, 11, 3]
        >>> round(permutation_entropy(x, order=2), 3)
        0.918

    2. Normalized permutation entropy with order 3

        >>> x = [4, 7, 9, 10, 6, 11, 3]
        >>> round(permutation_entropy(x, order=3, normalize=True), 3)
        0.589

    """
    return shannon(compute_statistic(time_series, OrdinalPatterns(order=order, delay=delay)), normalize=normalize)


def weighted_permutation_entropy(
    time_series: ArrayLike,
    *,
    order: SupportsIndex = 2,
    delay: SupportsIndex = 1,
    normalize: bool = False,
) -> float:
    """Calculate weighted permutation entropy (WPE), which weights each window by its variance.

    It is permutation entropy in which each window adds its variance, not 1, to the count of its ordinal pattern.
    Windows with large changes then count more than small fluctuations, such as noise around a flat signal.

    Parameters
    ----------
    time_series : list | np.ndarray
        1D series of finite values.
    order : int, default=2
        Pattern length (1 <= order <= 20). The default of `permutation_entropy` is 3.
    delay : int, default=1
        Time delay between the samples of a pattern.
    normalize : bool, default=False
        Divide by log2(factorial(order)), the largest entropy for that many patterns, so the result is between 0 and 1.

    Returns
    -------
    wpe : float
        Weighted permutation entropy in bits, or between 0 and 1 if normalized. 0.0 when
        only one pattern has weight, or none, as in a constant series.

    Raises
    ------
    TypeError
        If order or delay is not an integer, or normalize is not a boolean.
    ValueError
        If order or delay is below 1, or order is above 20.
        If time_series is not 1D, contains non-finite values or has fewer than (order - 1) * delay + 1
        samples.

    References
    ----------
    .. [1] Fadlallah, B., Chen, B., Keil, A., & Príncipe, J. (2013). Weighted-permutation
           entropy: A complexity measure for time series incorporating amplitude information.
           Physical Review E, 87(2), 022911.

    Examples
    --------
    1. Weighted permutation entropy with order 2

        >>> x = [4, 7, 9, 10, 6, 11, 3]
        >>> round(weighted_permutation_entropy(x, order=2), 3)
        0.913

    2. Normalized weighted permutation entropy with order 3

        >>> x = [4, 7, 9, 10, 6, 11, 3]
        >>> round(weighted_permutation_entropy(x, order=3, normalize=True), 3)
        0.547

    """
    patterns = OrdinalPatterns(order=order, delay=delay, weights=VarianceWeights())
    return shannon(compute_statistic(time_series, patterns), normalize=normalize)


def amplitude_aware_permutation_entropy(
    time_series: ArrayLike,
    *,
    order: SupportsIndex = 3,
    delay: SupportsIndex = 1,
    amplitude: SupportsFloat = 0.5,
    normalize: bool = False,
) -> float:
    """Calculate amplitude-aware permutation entropy (AAPE), which weights each window by its values and steps.

    As in weighted permutation entropy, each window adds a weight, not 1, to the count of its ordinal pattern.
    The weight of a window x_0 .. x_(order-1) mixes its mean absolute value and its mean absolute step:
    ``A / order * sum |x_k| + (1 - A) / (order - 1) * sum |x_k - x_(k-1)|``. The weight makes the measure
    sensitive to the amplitude and to spikes, which plain permutation entropy ignores.

    Parameters
    ----------
    time_series : list | np.ndarray
        1D series of finite values.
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
    aape : float
        Amplitude-aware permutation entropy in bits, or between 0 and 1 if
        normalized. 0.0 when no window has weight, as in a series of zeros.

    Raises
    ------
    TypeError
        If order or delay is not an integer, or normalize is not a boolean.
    ValueError
        If order or delay is below 1, order is above 20, or amplitude is outside [0, 1].
        If time_series is not 1D, contains non-finite values or is too short.

    References
    ----------
    .. [1] Azami, H., & Escudero, J. (2016). Amplitude-aware permutation entropy: Illustration in spike
           detection and signal segmentation. Computer Methods and Programs in Biomedicine, 128, 40-51.

    Examples
    --------
    >>> round(amplitude_aware_permutation_entropy([4, 7, 9, 10, 6, 11, 3], order=3), 3)
    1.547

    """
    patterns = OrdinalPatterns(order=order, delay=delay, weights=AmplitudeWeights(amplitude=amplitude))
    return shannon(compute_statistic(time_series, patterns), normalize=normalize)


def statistical_complexity(time_series: ArrayLike, *, order: SupportsIndex = 3, delay: SupportsIndex = 1) -> float:
    """Calculate statistical complexity, which is low for ordered and for random series and higher in between.

    The Jensen-Shannon complexity of the ordinal patterns is C = Q_J[P, P_e] * H[P]. Here H is the normalized
    permutation entropy of the pattern distribution P, and Q_J is the normalized Jensen-Shannon divergence of P
    from the uniform distribution P_e over all factorial(order) patterns. C is 0 for a series with a single
    pattern and tends to 0 for a random series. It is largest for structured, deterministic dynamics.
    Together with ``permutation_entropy(..., normalize=True)`` it places a series in the complexity-entropy
    causality plane, which separates chaos from noise.

    This function takes a series. `jensen_shannon_complexity` takes a `Distribution`.

    Parameters
    ----------
    time_series : list | np.ndarray
        1D series of finite values.
    order : int, default=3
        Pattern length (1 <= order <= 20).
    delay : int, default=1
        Time delay between the samples of a pattern.

    Returns
    -------
    complexity : float
        Statistical complexity in [0, 1].

    Raises
    ------
    TypeError
        If order or delay is not an integer.
    ValueError
        If order or delay is below 1, order is above 20, or time_series is not 1D, contains non-finite
        values or is too short.

    References
    ----------
    .. [1] Rosso, O. A., Larrondo, H. A., Martin, M. T., Plastino, A., & Fuentes, M. A. (2007).
           Distinguishing noise from chaos. Physical Review Letters, 99(15), 154102.
    .. [2] Lamberti, P. W., Martin, M. T., Plastino, A., & Rosso, O. A. (2004). Intensive entropic
           non-triviality measure. Physica A, 334(1-2), 119-131.

    Examples
    --------
    >>> round(statistical_complexity([4, 7, 9, 10, 6, 11, 3], order=3), 3)
    0.29

    """
    return jensen_shannon_complexity(compute_statistic(time_series, OrdinalPatterns(order=order, delay=delay)))

"""Information measures: functions of a distribution that return a number.

`shannon`, `renyi` and `tsallis` are entropies. `jensen_shannon_complexity` and `disequilibrium` compare a distribution
with the uniform one. `shannon_bits` is the entropy of a plain array of probabilities.
"""

from __future__ import annotations

import math
import sys
from typing import SupportsFloat

import numpy as np

from pyentrp._common.validation import FloatArray, check_boolean, check_order
from pyentrp.distributions.distribution import Distribution, DistributionStatus


def _require_total_outcomes(distribution: Distribution) -> int:
    if distribution.total_outcomes is None:
        raise ValueError("This function requires a known total_outcomes.")
    return distribution.total_outcomes


def _positive_probabilities(distribution: Distribution) -> FloatArray:
    p = distribution.probabilities
    return p[p > 0]


def shannon_bits(p: FloatArray) -> float:
    """Return Shannon entropy in bits of the positive probabilities of a distribution."""
    h = float(-np.dot(p, np.log2(p)))
    return h if h > 0.0 else 0.0


def _normalize_bits(value: float, total_outcomes: int | None) -> float:
    """Divide by log2 of the number of outcomes, the Shannon and Rényi entropy of their uniform distribution."""
    if total_outcomes is not None and total_outcomes > 1 and value > 0:
        return value / math.log2(total_outcomes)
    return value


def _power_sum_change(p: FloatArray, offset: float) -> float:
    """Return sum(p**q) - 1 for q = 1 + offset near 1, computed directly using sum(p) = 1."""
    log_p = np.log(p, out=np.zeros_like(p), where=p > 0.0)
    return float(np.dot(p, np.expm1(offset * log_p)))


def shannon(distribution: Distribution, *, normalize: bool = False) -> float:
    """Return Shannon entropy in bits, optionally divided by log2 of `total_outcomes`.

    For a series, use `shannon_entropy`, which returns the entropy of the distribution of its values. The result is 0.0
    if the probabilities are undefined.

    Raises
    ------
    TypeError
        If `normalize` is not a boolean.
    ValueError
        If `normalize` is True and `total_outcomes` is unknown.

    """
    total_outcomes = _require_total_outcomes(distribution) if check_boolean("normalize", normalize) else None
    if distribution.status != DistributionStatus.OK:
        return 0.0
    return _normalize_bits(shannon_bits(_positive_probabilities(distribution)), total_outcomes)


def renyi(distribution: Distribution, *, q: SupportsFloat = 2.0, normalize: bool = False) -> float:
    """Return Rényi entropy in bits of order q.

    Parameters
    ----------
    distribution : Distribution
        The distribution of the outcomes.
    q : float, default=2
        A finite number > 0 other than 1.
    normalize : bool, default=False
        Divide by the entropy of the uniform distribution over `total_outcomes`.

    Returns
    -------
    entropy : float
        At least 0. It is 0.0 if the probabilities are undefined.

    Raises
    ------
    TypeError
        If `normalize` is not a boolean.
    ValueError
        If q is out of range, or `normalize` is True and `total_outcomes` is unknown.

    """
    q = check_order(q)
    total_outcomes = _require_total_outcomes(distribution) if check_boolean("normalize", normalize) else None
    if distribution.status != DistributionStatus.OK:
        return 0.0
    p = _positive_probabilities(distribution)
    if len(p) < 2:
        return 0.0
    offset = q - 1.0
    if abs(offset) < 0.01:
        h = -math.log1p(_power_sum_change(p, offset)) / (offset * math.log(2.0))
    else:
        power_sum = float(np.sum(p**q))
        if power_sum < sys.float_info.min * p.size:
            # Factor out the largest probability if all the powers may be subnormal.
            p_max = float(p.max())
            scaled_sum = float(np.sum((p / p_max) ** q))
            h = -math.log2(p_max) * (1.0 + 1.0 / offset) - math.log2(scaled_sum) / offset
        else:
            h = -math.log2(power_sum) / offset
    return _normalize_bits(h if h > 0.0 else 0.0, total_outcomes)


def _normalize_tsallis(value: float, n_states: int, q: float) -> float:
    """Divide a positive Tsallis entropy by that of a uniform distribution over `n_states`."""
    offset = q - 1.0
    exponent = -offset * math.log(n_states)
    if exponent > 0.0 and exponent >= math.log(sys.float_info.max * -offset):
        # The uniform entropy overflows, and exp(exponent) - 1 rounds to exp(exponent).
        return math.exp(math.log(value) + math.log(-offset) - exponent)
    maximum = -math.expm1(exponent) / offset
    return value / maximum


def tsallis(distribution: Distribution, *, q: SupportsFloat = 2.0, normalize: bool = False) -> float:
    """Return Tsallis entropy of order q.

    Parameters
    ----------
    distribution : Distribution
        The distribution of the outcomes.
    q : float, default=2
        A finite number > 0 other than 1.
    normalize : bool, default=False
        Divide by the entropy of the uniform distribution over `total_outcomes`.

    Returns
    -------
    entropy : float
        At least 0. It is 0.0 if the probabilities are undefined.

    Raises
    ------
    TypeError
        If `normalize` is not a boolean.
    ValueError
        If q is out of range, or `normalize` is True and `total_outcomes` is unknown.

    """
    q = check_order(q)
    total_outcomes = _require_total_outcomes(distribution) if check_boolean("normalize", normalize) else None
    if distribution.status != DistributionStatus.OK:
        return 0.0
    p = _positive_probabilities(distribution)
    if len(p) < 2:
        return 0.0
    offset = q - 1.0
    if abs(offset) < 0.01:
        h = -_power_sum_change(p, offset) / offset
    else:
        h = (1.0 - float(np.sum(p**q))) / offset
    if not h > 0.0:
        return 0.0
    if total_outcomes is None or total_outcomes <= 1:
        return h
    return _normalize_tsallis(h, total_outcomes, q)


def jensen_shannon_complexity(distribution: Distribution) -> float:
    """Return normalized Shannon entropy times normalized Jensen-Shannon divergence from uniform.

    For a series, use `statistical_complexity`, which applies this function to the distribution of the ordinal patterns.
    The result is 0.0 if the probabilities are undefined.

    Raises
    ------
    ValueError
        If `total_outcomes` is unknown.

    """
    total_outcomes = _require_total_outcomes(distribution)
    if distribution.status != DistributionStatus.OK or total_outcomes <= 1:
        return 0.0
    p = distribution.probabilities
    p = p[p > 0]
    if len(p) <= 1:
        return 0.0
    uniform = 1 / total_outcomes
    log_uniform = -math.log(total_outcomes)
    h = float(-np.dot(p, np.log(p)))
    if uniform == 0.0:
        return h / -log_uniform
    # the unobserved outcomes each have the mixture probability uniform / 2 and are added in closed form
    mixture = (p + uniform) / 2
    mixture_h = float(-np.dot(mixture, np.log(mixture)))
    mixture_h -= (1 - len(p) / total_outcomes) / 2 * (log_uniform - math.log(2))
    divergence = mixture_h - h / 2 + log_uniform / 2
    maximum = math.log(2) - (math.log1p(uniform) + math.log(total_outcomes + 1) * uniform) / 2
    return max(0.0, (divergence / maximum) * (h / -log_uniform))


def disequilibrium(distribution: Distribution, *, normalize: bool = False) -> float:
    """Return the disequilibrium D: the squared distance from the uniform distribution over all outcomes.

    D = sum (p_i - 1 / N) ** 2 over all N = `total_outcomes` outcomes, including those with probability 0
    (Lopez-Ruiz et al. 1995). Rosso et al. use the same word for their normalized Jensen-Shannon
    divergence, which is a factor of `jensen_shannon_complexity`.

    Parameters
    ----------
    distribution : Distribution
        A distribution with a known `total_outcomes`.
    normalize : bool, default=False
        Divide by 1 - 1 / N, the value for a single outcome, so the result is between 0 and 1.

    Returns
    -------
    disequilibrium : float
        D, at least 0. It is 0.0 if the probabilities are undefined or N is 1.

    Raises
    ------
    TypeError
        If `normalize` is not a boolean.
    ValueError
        If `total_outcomes` is unknown.

    References
    ----------
    .. [1] Lopez-Ruiz, R., Mancini, H. L., & Calbet, X. (1995). A statistical measure of complexity. Physics
           Letters A, 209(5-6), 321-326.

    """
    normalize = check_boolean("normalize", normalize)
    total_outcomes = _require_total_outcomes(distribution)
    if distribution.status != DistributionStatus.OK or total_outcomes <= 1:
        return 0.0
    p = distribution.probabilities
    p = p[p > 0]
    uniform = 1 / total_outcomes
    distance = float(np.dot(p, p)) - uniform
    if normalize:
        distance /= 1 - uniform
    return max(0.0, distance)

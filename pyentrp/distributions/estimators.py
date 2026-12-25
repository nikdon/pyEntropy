"""Estimators of probabilities and of entropy from few observations.

The plug-in estimate, the entropy of the relative frequencies, is too low when the observations are few for the
number of outcomes. Every function here needs the number of observations, so it takes a distribution with counts.

`additive_smoothing` and `james_stein` are probability estimators: they return a new distribution. `miller_madow` and
`chao_shen` are estimators of the Shannon entropy: they return a number. `miller_madow` is a bias correction of the
plug-in estimate.
"""

from __future__ import annotations

import math
import operator
from typing import SupportsFloat

import numpy as np

from pyentrp._common.validation import FloatArray  # noqa: TC001 - runtime annotation
from pyentrp.distributions.distribution import BINCOUNT_MAX_PATTERNS, Distribution, Outcomes
from pyentrp.distributions.information import shannon


def _observations(distribution: Distribution) -> tuple[FloatArray, float]:
    """Return the counts as floats and their total N."""
    if distribution.counts is None:
        raise ValueError(f"This estimator needs observation counts, not {distribution.kind}.")
    counts = distribution.counts.astype(float)
    total = float(counts.sum())
    if total == 0:
        raise ValueError("This estimator needs at least one observation.")
    return counts, total


def _over_all_outcomes(distribution: Distribution, counts: FloatArray) -> tuple[FloatArray, Outcomes | None]:
    """Return one count for each of the K outcomes of the outcome space, with their labels."""
    size = distribution.total_outcomes
    if size is None or size > BINCOUNT_MAX_PATTERNS:
        raise ValueError(f"This estimator needs a known total_outcomes of at most {BINCOUNT_MAX_PATTERNS}.")
    outcomes = distribution.outcomes
    if outcomes is None or len(outcomes) == size:
        return counts, outcomes
    # The labels of unobserved outcomes are unknown, except for integer IDs, which are 0 .. K - 1.
    if outcomes.ndim != 1 or outcomes.dtype.kind not in "iu" or np.any(outcomes < 0) or np.any(outcomes >= size):
        raise ValueError("The unobserved outcomes have no labels. Use integer outcome IDs or list every outcome.")
    dense = np.zeros(size)
    dense[outcomes.astype(np.intp)] = counts
    return dense, None


def _estimated(distribution: Distribution, p: FloatArray, outcomes: Outcomes | None) -> Distribution:
    return Distribution._from_owned(
        p,
        "probabilities",
        outcomes,
        distribution.total_outcomes,
        operator.index(np.count_nonzero(p)),
        distribution.outcome_space,
    )


def additive_smoothing(distribution: Distribution, *, pseudocount: SupportsFloat = 1.0) -> Distribution:
    """Estimate probabilities by additive smoothing: add a pseudocount c to the count of every outcome.

    With n_i observations of outcome i, N in total and K outcomes, ``p_i = (n_i + c) / (N + c K)``. This is the
    mean of the posterior under a symmetric Dirichlet prior. c = 1 is Laplace's rule, and c = 1/2 the estimator
    of Krichevsky and Trofimov.

    Parameters
    ----------
    distribution : Distribution
        Counts with a known `total_outcomes` of at most a million.
    pseudocount : float, default=1.0
        The finite number c > 0.

    Returns
    -------
    distribution : Distribution
        Probabilities of all K outcomes.

    Raises
    ------
    ValueError
        If pseudocount is not a finite number > 0, the distribution has no counts or observations,
        `total_outcomes` is unknown or too large, or unobserved outcomes have no labels.

    References
    ----------
    .. [1] Krichevsky, R., & Trofimov, V. (1981). The performance of universal encoding. IEEE Transactions on
           Information Theory, 27(2), 199-207.

    """
    c = float(pseudocount)
    if not (c > 0 and math.isfinite(c)):
        raise ValueError("pseudocount must be a finite number > 0.")
    counts, total = _observations(distribution)
    counts, outcomes = _over_all_outcomes(distribution, counts)
    return _estimated(distribution, (counts + c) / (total + c * len(counts)), outcomes)


def james_stein(distribution: Distribution) -> Distribution:
    """Estimate probabilities with the James-Stein-type shrinkage estimator, towards the uniform distribution.

    With the frequencies ``f_i = n_i / N`` over K outcomes, ``p_i = lambda / K + (1 - lambda) f_i``. The
    intensity is estimated from the data, ``lambda = (1 - sum f_i ** 2) / ((N - 1) sum (1 / K - f_i) ** 2)``,
    and clipped to [0, 1]. It is 1 for a single observation, which says nothing about the variance.

    Parameters
    ----------
    distribution : Distribution
        Counts with a known `total_outcomes` of at most a million.

    Returns
    -------
    distribution : Distribution
        Probabilities of all K outcomes.

    Raises
    ------
    ValueError
        If the distribution has no counts or observations, `total_outcomes` is unknown or too large, or unobserved
        outcomes have no labels.

    References
    ----------
    .. [1] Hausser, J., & Strimmer, K. (2009). Entropy inference and the James-Stein estimator, with
           application to nonlinear gene association networks. Journal of Machine Learning Research, 10,
           1469-1484.

    """
    counts, total = _observations(distribution)
    counts, outcomes = _over_all_outcomes(distribution, counts)
    frequencies = counts / total
    uniform = 1 / len(counts)
    distance = float(np.sum((uniform - frequencies) ** 2))
    intensity = 1.0
    # for uniform frequencies every intensity gives the same result
    if total > 1 and distance > 0:
        variance = 1.0 - float(np.dot(frequencies, frequencies))
        intensity = min(max(variance / ((total - 1) * distance), 0.0), 1.0)
    return _estimated(distribution, intensity * uniform + (1 - intensity) * frequencies, outcomes)


def miller_madow(distribution: Distribution) -> float:
    """Return the Miller-Madow estimate of the Shannon entropy in bits, the plug-in estimate with a bias correction.

    To the plug-in entropy it adds ``(m - 1) / (2 N)`` nats, converted to bits, where N is the number of
    observations and m the number of outcomes that were observed.

    Parameters
    ----------
    distribution : Distribution
        Counts. `total_outcomes` need not be known.

    Returns
    -------
    entropy : float
        The corrected entropy in bits. It can be above log2 of `total_outcomes`.

    Raises
    ------
    ValueError
        If the distribution has no counts or observations.

    References
    ----------
    .. [1] Miller, G. A. (1955). Note on the bias of information estimates. In H. Quastler (Ed.), Information
           Theory in Psychology (pp. 95-100). Free Press.

    """
    _, total = _observations(distribution)
    return shannon(distribution) + (distribution.support_size - 1) / (2 * total * math.log(2))


def chao_shen(distribution: Distribution) -> float:
    """Return the coverage-adjusted entropy estimate of Chao and Shen in bits.

    With f1 outcomes observed exactly once in N observations, the estimated coverage of the sample is
    ``C = 1 - f1 / N``. The adjusted probabilities ``q_i = C n_i / N`` enter a Horvitz-Thompson estimator,
    ``H = -sum q_i log2 q_i / (1 - (1 - q_i) ** N)``, over the observed outcomes. If every observation is a
    singleton, f1 is taken as N - 1, so that the coverage is not zero.

    Parameters
    ----------
    distribution : Distribution
        Counts. `total_outcomes` need not be known.

    Returns
    -------
    entropy : float
        The estimated entropy in bits. It can be above log2 of `total_outcomes`.

    Raises
    ------
    ValueError
        If the distribution has no counts or observations.

    References
    ----------
    .. [1] Chao, A., & Shen, T.-J. (2003). Nonparametric estimation of Shannon's index of diversity when there
           are unseen species in sample. Environmental and Ecological Statistics, 10, 429-443.

    """
    counts, total = _observations(distribution)
    counts = counts[counts > 0]
    singletons = np.count_nonzero(counts == 1)
    if singletons == total:
        singletons -= 1
    q = (1 - singletons / total) * counts / total
    # the probability that an outcome appears in a sample of N; log1p(-1) is -inf for a certain outcome
    with np.errstate(divide="ignore"):
        inclusion = -np.expm1(total * np.log1p(-q))
    h = float(-np.sum(q * np.log2(q) / inclusion))
    return h if h > 0.0 else 0.0

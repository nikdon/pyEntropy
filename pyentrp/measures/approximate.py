"""Approximate entropy: unlike sample entropy, it counts each template as a match of itself."""

from __future__ import annotations

from dataclasses import dataclass
from typing import SupportsIndex

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.validation import FloatArray, IntArray, Series, check_integer, settle
from pyentrp.measure import FittedStatistic, compute_statistic
from pyentrp.template_matching.search import count_matches_per_template, entropy_rate
from pyentrp.template_matching.tolerance import (
    DEFAULT_TOLERANCE,
    StandardDeviationTolerance,
    Tolerance,
    check_tolerance,
    default_tolerance,
    fit_matching,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class TemplatewiseMatches:
    """The two mean log fractions of matching templates that give approximate entropy.

    Values from several series are not pooled, because each is a mean of logarithms.

    Attributes
    ----------
    m : int
        Embedding dimension.
    tolerance : float
        Tolerance r of the matches.
    n_samples : int
        Number of samples.
    phi_m : float
        Phi^m. For each template of m samples, take the log of the fraction of templates that match it, then average
        these logs.
    phi_m1 : float
        Phi^(m+1), the same for templates of m + 1 samples.

    """

    m: int
    tolerance: float
    n_samples: int
    phi_m: float
    phi_m1: float

    def entropy_rate(self) -> float:
        """Calculate approximate entropy in nats, Phi^m - Phi^(m+1)."""
        return self.phi_m - self.phi_m1


@dataclass(frozen=True, slots=True, init=False)
class TemplatewiseMatching:
    """Compare every template of a series with all templates, including itself.

    Attributes
    ----------
    m : int, default=2
        Embedding dimension: templates of m samples are compared with templates of m + 1 samples (m >= 1).
    tolerance : float or StandardDeviationTolerance, default=StandardDeviationTolerance()
        Largest Chebyshev distance between matching templates.

    """

    m: int
    tolerance: float | StandardDeviationTolerance

    def __init__(self, *, m: SupportsIndex = 2, tolerance: Tolerance = DEFAULT_TOLERANCE) -> None:
        settle(self, m=check_integer("m", m, 1), tolerance=check_tolerance(tolerance))

    def fit(self, original: Series) -> FittedStatistic[TemplatewiseMatches]:
        """Calibrate the tolerance on the original series."""
        # one template of m + 1 samples
        return fit_matching(original, self.tolerance, self._compute, min_length=self.m + 1)

    def _compute(self, x: FloatArray, tolerance: float) -> TemplatewiseMatches:
        n, m = len(x), self.m
        # matches of the n - m templates of m + 1 values, on their first m and on all m + 1 values
        per_template = count_matches_per_template(x, m + 1, tolerance, inclusive=True)
        count_m1: IntArray = per_template[m] + 1
        count_m = np.append(per_template[m - 1], 0) + 1
        # the last template of m values has no (m + 1)-th value, so it is not one of those templates
        last = x[n - m :]
        with np.errstate(over="ignore"):  # a difference that overflows to inf is rightly no match
            hits = np.max(np.abs(sliding_window_view(x[: n - 1], m) - last), axis=1) <= tolerance
        count_m[: n - m] += hits
        count_m[n - m] += np.count_nonzero(hits)
        return TemplatewiseMatches(
            m=m,
            tolerance=tolerance,
            n_samples=n,
            phi_m=float(np.mean(np.log(count_m / (n - m + 1)))),
            phi_m1=float(np.mean(np.log(count_m1 / (n - m)))),
        )


def approximate_entropy(time_series: ArrayLike, *, m: SupportsIndex = 2, tolerance: Tolerance | None = None) -> float:
    """Calculate approximate entropy (ApEn): unlike sample entropy, it counts each template as a match of itself.

    ApEn(m, r) = Phi^m - Phi^(m+1). To get Phi^k, take for each template of k samples the fraction of templates within
    the tolerance r of it (Chebyshev distance d <= r). Phi^k is the mean of the logs of these fractions. Each template
    matches itself, so ApEn is always defined. On short series the self-match also biases ApEn towards regularity, a
    bias that sample entropy avoids.

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of finite values, with at least m + 1 samples.
    m : int, default=2
        Embedding dimension: templates of m samples are compared with templates of m + 1 samples (m >= 1).
    tolerance : float or StandardDeviationTolerance, optional
        The tolerance r. A number is in the units of the series. The default is 0.2 * std(time_series)
        (population std), or 1.0 for a constant series, where every positive tolerance gives the same result.

    Returns
    -------
    apen : float
        Approximate entropy in nats.

    Raises
    ------
    TypeError
        If m is not an integer.
    ValueError
        If m < 1, tolerance is not greater than 0, or time_series is not 1D,
        contains non-finite values or has fewer than m + 1 samples.

    References
    ----------
    .. [1] Pincus, S. M. (1991). Approximate entropy as a measure of system complexity. Proceedings of
           the National Academy of Sciences, 88(6), 2297-2301.

    Examples
    --------
    >>> import numpy as np
    >>> round(approximate_entropy(np.sin(np.arange(300) / 4), m=2), 3)
    0.165

    """
    return entropy_rate(
        compute_statistic(time_series, TemplatewiseMatching(m=m, tolerance=default_tolerance(tolerance)))
    )

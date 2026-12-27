"""Sample entropy, from the number of matching templates of m and of m + 1 samples."""

from __future__ import annotations

from collections.abc import Sequence  # noqa: TC003 - runtime annotation
from dataclasses import dataclass
from enum import Enum, StrEnum
from functools import reduce
from typing import SupportsIndex

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.validation import FloatArray, Series, check_integer, settle
from pyentrp.measure import FittedStatistic, compute_statistic
from pyentrp.template_matching.search import count_matches, entropy_rate, log_match_ratio
from pyentrp.template_matching.tolerance import (
    DEFAULT_TOLERANCE,
    StandardDeviationTolerance,
    Tolerance,
    check_tolerance,
    default_tolerance,
    fit_matching,
    pooled_tolerance,
)


def count_template_matches(time_series: ArrayLike, sample_length: int, tolerance: float) -> FloatArray:
    """Count the matching pairs of templates for every length k = 0 .. sample_length.

    Entry k >= 1 counts the unordered pairs of distinct templates of `sample_length` samples whose first k values
    all differ by less than the tolerance. Entry 0 is n * (n - 1) / 2 for a series of n samples.
    The other entries are 0 if there are fewer than two templates.

    """
    # Floating point input avoids wrap-around in the differences of unsigned integer series
    x = np.asarray(time_series, dtype=float)
    counts = count_matches(x, sample_length, tolerance)
    counts[0] = len(x) * (len(x) - 1) / 2
    return counts


class SampleStatus(StrEnum):
    """Whether the sample entropy of `TemplateMatches` is finite.

    - OK: it is finite.
    - NO_MATCHES_M: no templates of m samples match, so the entropy is NaN.
    - NO_MATCHES_M1: no templates of m + 1 samples match, so the entropy is inf.
    """

    OK = "ok"
    NO_MATCHES_M = "no_matches_m"
    NO_MATCHES_M1 = "no_matches_m1"

    __repr__ = Enum.__str__


@dataclass(frozen=True, slots=True, kw_only=True)
class TemplateMatches:
    """The numbers of matching template pairs that give sample entropy: B at length m and A at length m + 1.

    Both counts use the templates of m + 1 samples, and templates match only when their Chebyshev distance is strictly
    below the tolerance. For m = 0, `matches_m` follows the PhysioNet convention and counts all unordered pairs of
    sample positions. In a pooled value the counts, `n_samples` and `n_templates` are sums.

    Attributes
    ----------
    m : int
        Embedding dimension.
    tolerance : float
        Tolerance r of the matches, or NaN if pooled values used different ones.
    n_samples : int
        Number of samples.
    n_templates : int
        Number of templates compared, N - m for N samples.
    matches_m : int
        B: number of template matches of length m, on the first m values.
    matches_m1 : int
        A: number of template matches of length m + 1.

    """

    m: int
    tolerance: float
    n_samples: int
    n_templates: int
    matches_m: int
    matches_m1: int

    @property
    def status(self) -> SampleStatus:
        """Whether the entropy rate is finite, and if not, which matches are missing."""
        match self.matches_m1, self.matches_m:
            case 0, 0:
                return SampleStatus.NO_MATCHES_M
            case 0, _:
                return SampleStatus.NO_MATCHES_M1
            case _:
                return SampleStatus.OK

    def entropy_rate(self) -> float:
        """Calculate sample entropy ln(B / A) in nats, warning if no template of length m + 1 matches."""
        return log_match_ratio(self.matches_m, self.matches_m1)


def _add(a: TemplateMatches, b: TemplateMatches) -> TemplateMatches:
    if a.m != b.m:
        raise ValueError("Cannot pool matches with different m.")
    return TemplateMatches(
        m=a.m,
        tolerance=pooled_tolerance(a.tolerance, b.tolerance),
        n_samples=a.n_samples + b.n_samples,
        n_templates=a.n_templates + b.n_templates,
        matches_m=a.matches_m + b.matches_m,
        matches_m1=a.matches_m1 + b.matches_m1,
    )


def _pool(parts: Sequence[TemplateMatches]) -> TemplateMatches:
    return reduce(_add, parts)


@dataclass(frozen=True, slots=True, init=False)
class TemplateMatching:
    """Count the template matches of a series, B at length m and A at length m + 1. Pooling adds the counts.

    Attributes
    ----------
    m : int, default=2
        Embedding dimension: templates of m samples are compared with templates of m + 1 samples (m >= 0).
    tolerance : float or StandardDeviationTolerance, default=StandardDeviationTolerance()
        Strict upper bound on the Chebyshev distance between matching templates.

    """

    m: int
    tolerance: float | StandardDeviationTolerance

    def __init__(self, *, m: SupportsIndex = 2, tolerance: Tolerance = DEFAULT_TOLERANCE) -> None:
        settle(self, m=check_integer("m", m, 0), tolerance=check_tolerance(tolerance))

    def fit(self, original: Series) -> FittedStatistic[TemplateMatches]:
        """Calibrate the tolerance on the original series."""
        # two templates of m + 1 samples
        return fit_matching(original, self.tolerance, self._compute, min_length=self.m + 2, pool=_pool)

    def _compute(self, x: FloatArray, tolerance: float) -> TemplateMatches:
        counts = count_template_matches(x, self.m + 1, tolerance)
        return TemplateMatches(
            m=self.m,
            tolerance=tolerance,
            n_samples=len(x),
            n_templates=len(x) - self.m,
            matches_m=int(counts[self.m]),
            matches_m1=int(counts[self.m + 1]),
        )


def sample_entropy(time_series: ArrayLike, *, m: SupportsIndex = 2, tolerance: Tolerance | None = None) -> float:
    """Calculate sample entropy (SampEn) from the fraction of matching templates that still match one sample later.

    SampEn(m, r) is the negative logarithm of the fraction of the template matches of length m that still match at
    length m + 1, -ln(A / B). Two templates match when all their samples differ by less than r, the tolerance
    (Chebyshev distance d < r).

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of finite values.
    m : int, default=2
        Embedding dimension: templates of length m are compared with templates of length m + 1 (m >= 0).
    tolerance : float or StandardDeviationTolerance, optional
        The tolerance r: strict upper bound on the Chebyshev distance between templates. A number is in the units
        of the series. The default is 0.2 * std(time_series) (population std), or 1.0 for a constant series,
        where every positive tolerance gives the same result.

    Returns
    -------
    sampen : float
        Sample entropy in nats: ln(B / A), where B = N[m] and A = N[m + 1]. N[k] counts the pairs of distinct
        templates of m + 1 samples that match on their first k values. The result is inf when no template of length
        m + 1 matches, and NaN when none of length m does either.

    Raises
    ------
    TypeError
        If m is not an integer.
    ValueError
        If m < 0, the tolerance is not greater than 0, or time_series is not 1D, contains non-finite
        values or has fewer than m + 2 samples.

    Warns
    -----
    RuntimeWarning
        When no template of length m + 1 matches.

    Notes
    -----
    Counting follows the PhysioNet sampen implementation [2]: the strict test d < tolerance and
    N[0] = n(n - 1) / 2.

    References
    ----------
    .. [1] Richman, J. S., & Moorman, J. R. (2000). Physiological time-series analysis using
           approximate entropy and sample entropy. American Journal of Physiology-Heart and
           Circulatory Physiology, 278(6), H2039-H2049.
    .. [2] Sample Entropy Estimation (sampen) software, PhysioNet.
           https://physionet.org/content/sampen/1.0.0/

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).standard_normal(1000)
    >>> round(sample_entropy(x, m=2, tolerance=0.2 * np.std(x)), 3)
    2.212

    """
    return entropy_rate(compute_statistic(time_series, TemplateMatching(m=m, tolerance=default_tolerance(tolerance))))

"""Fuzzy entropy: sample entropy with a degree of similarity instead of a binary match."""

from __future__ import annotations

import math
from collections.abc import Sequence  # noqa: TC003 - runtime annotation
from dataclasses import dataclass
from enum import Enum, StrEnum
from functools import reduce
from typing import SupportsFloat, SupportsIndex

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.validation import FloatArray, Series, check_integer, settle, warn
from pyentrp.measure import FittedStatistic, compute_statistic
from pyentrp.template_matching.search import entropy_rate
from pyentrp.template_matching.tolerance import (
    DEFAULT_TOLERANCE,
    StandardDeviationTolerance,
    Tolerance,
    check_tolerance,
    default_tolerance,
    fit_matching,
    pooled_tolerance,
)


def prepare_centered_T(x: FloatArray, m: int, n_vectors: int, inv_tol: float) -> FloatArray | None:
    """Return the first `n_vectors` templates of `m` samples, centered on their means and divided by the tolerance.

    `inv_tol` is 1 / tolerance, so distances between the vectors are in units of the tolerance. The array has one
    column per template and one row per coordinate, but a single row for m = 2, where both coordinates have the same
    magnitude. It is None for m = 1, where every centered template is zero.

    """
    if m == 1:
        return None

    x = x[: n_vectors + m - 1]
    if m == 2:
        # a centered template of 2 samples is ((a - b) / 2, (b - a) / 2): one coordinate carries all the distance
        c0 = (x[:-1] - x[1:]) * (0.5 * inv_tol)
        return c0[None, :]

    emb = sliding_window_view(x, m)
    cent = (emb - np.mean(emb, axis=1, keepdims=True)) * inv_tol
    return np.ascontiguousarray(cent.T)


def _representable(x: FloatArray, tolerance: float, m: int) -> tuple[FloatArray, float]:
    """Scale the series and the tolerance by the same power of two, which leaves every distance / tolerance as it is.

    Both are returned unchanged unless 1 / tolerance or the sum of a template of m + 1 samples would overflow.

    """
    exponent = math.frexp(float(np.max(np.abs(x))))[1]
    up = -math.frexp(tolerance)[1] if tolerance < np.finfo(float).tiny else 0
    shift = min(up, int(np.finfo(float).maxexp) - (m + 1).bit_length() - exponent)
    if not shift:
        return x, tolerance
    # scaling down must not round a tiny tolerance to 0
    return np.ldexp(x, shift), max(math.ldexp(tolerance, shift), math.ulp(0.0))


def compute_phi(cent_T: FloatArray | None, exponent: float, chunk_size: int = 32) -> float:
    """Return the mean of exp(-d ** exponent) over all pairs of distinct vectors.

    d is the Chebyshev distance between two columns of `cent_T`, the output of `prepare_centered_T`. If `cent_T` is
    None, all distances are 0 and the mean is 1. `chunk_size` is the number of vectors compared at once with all later
    ones.

    """
    if cent_T is None:
        return 1.0

    m_eff, n_vec = cent_T.shape
    n_pairs = n_vec * (n_vec - 1) // 2
    total = 0.0

    # triu_mask[r, c] is True when c >= r, i.e. when the column vector comes after the row vector
    triu_mask = np.triu(np.ones((chunk_size, chunk_size - 1), dtype=np.bool_))
    flat_dist = np.empty(chunk_size * (n_vec - 1))
    flat_tmp = np.empty(chunk_size * (n_vec - 1) if m_eff > 1 else 0)

    # a distance, or its power, that overflows to inf rightly gives a similarity of exp(-inf) = 0
    with np.errstate(over="ignore"):
        for start in range(0, n_vec - 1, chunk_size):
            end = min(start + chunk_size, n_vec - 1)
            b_len = end - start
            w_len = n_vec - start - 1
            size = b_len * w_len

            dist_1d = flat_dist[:size]
            dist = dist_1d.reshape(b_len, w_len)
            np.subtract(cent_T[0, start:end, None], cent_T[0, start + 1 :], out=dist)

            if m_eff > 1:
                # chebyshev distance: running maximum of the absolute coordinate differences
                np.abs(dist_1d, out=dist_1d)
                tmp_1d = flat_tmp[:size]
                tmp = tmp_1d.reshape(b_len, w_len)
                for k in range(1, m_eff):
                    np.subtract(cent_T[k, start:end, None], cent_T[k, start + 1 :], out=tmp)
                    np.abs(tmp_1d, out=tmp_1d)
                    np.maximum(dist_1d, tmp_1d, out=dist_1d)
            elif exponent != 2:
                np.abs(dist_1d, out=dist_1d)

            if exponent == 2:
                np.square(dist_1d, out=dist_1d)
            elif exponent != 1:
                np.power(dist_1d, exponent, out=dist_1d)

            np.negative(dist_1d, out=dist_1d)
            np.exp(dist_1d, out=dist_1d)

            # zero out pairs (row, column) with column vector <= row vector (self- and double-counts)
            if b_len > 1:
                dist[:, : b_len - 1] *= triu_mask[:b_len, : b_len - 1]

            total += float(np.sum(dist_1d))

    return total / n_pairs


class FuzzyStatus(StrEnum):
    """Whether the fuzzy entropy of `FuzzyTemplateMatches` is defined.

    - OK: both mean similarities are positive.
    - ZERO_SIMILARITY: a mean similarity is not positive, so the entropy is NaN.
    """

    OK = "ok"
    ZERO_SIMILARITY = "zero_similarity"

    __repr__ = Enum.__str__


@dataclass(frozen=True, slots=True, kw_only=True)
class FuzzyTemplateMatches:
    """Mean similarities of the centered templates of m and of m + 1 samples, used for fuzzy entropy.

    A pooled value holds the sums of the similarities and of `n_samples` over the pooled series. Only the ratio of the
    two similarities enters the entropy rate, so the sums give the same result as the means.

    Attributes
    ----------
    m : int
        Embedding dimension.
    tolerance : float
        Tolerance r in the membership function, or NaN if pooled values used different ones.
    exponent : float
        Power of the scaled distance in the membership function.
    n_samples : int
        Number of samples.
    similarity_m : float
        Mean similarity of the pairs of templates of length m.
    similarity_m1 : float
        Mean similarity of the pairs of templates of length m + 1.

    """

    m: int
    tolerance: float
    exponent: float
    n_samples: int
    similarity_m: float
    similarity_m1: float

    @property
    def status(self) -> FuzzyStatus:
        """Whether both similarities are positive, so that the entropy rate is defined."""
        positive = self.similarity_m > 0 and self.similarity_m1 > 0
        return FuzzyStatus.OK if positive else FuzzyStatus.ZERO_SIMILARITY

    def entropy_rate(self) -> float:
        """Calculate fuzzy entropy in nats. Warn and return NaN if a similarity is zero."""
        if self.status != FuzzyStatus.OK:
            warn("Fuzzy similarity degrees vanished to zero. Returning NaN.", RuntimeWarning)
            return math.nan
        return float(np.log(self.similarity_m) - np.log(self.similarity_m1))


def _add(a: FuzzyTemplateMatches, b: FuzzyTemplateMatches) -> FuzzyTemplateMatches:
    if (a.m, a.exponent) != (b.m, b.exponent):
        raise ValueError("Cannot pool matches with different m or exponent.")
    return FuzzyTemplateMatches(
        m=a.m,
        tolerance=pooled_tolerance(a.tolerance, b.tolerance),
        exponent=a.exponent,
        n_samples=a.n_samples + b.n_samples,
        similarity_m=a.similarity_m + b.similarity_m,
        similarity_m1=a.similarity_m1 + b.similarity_m1,
    )


def _pool(parts: Sequence[FuzzyTemplateMatches]) -> FuzzyTemplateMatches:
    return reduce(_add, parts)


@dataclass(frozen=True, slots=True, init=False)
class FuzzyTemplateMatching:
    """Average the similarities of the template pairs of a series. Pooling adds the mean similarities.

    Attributes
    ----------
    m : int, default=2
        Embedding dimension: templates of m samples are compared with templates of m + 1 samples (m >= 1).
    tolerance : float or StandardDeviationTolerance, default=StandardDeviationTolerance()
        Tolerance r in the membership function ``exp(-(d / r)**exponent)``.
    exponent : float, default=2
        Power of the scaled distance d / r, positive.

    """

    m: int
    tolerance: float | StandardDeviationTolerance
    exponent: float

    def __init__(
        self, *, m: SupportsIndex = 2, tolerance: Tolerance = DEFAULT_TOLERANCE, exponent: SupportsFloat = 2.0
    ) -> None:
        m = check_integer("m", m, 1)
        tolerance = check_tolerance(tolerance)
        exponent = float(exponent)
        if not exponent > 0:
            raise ValueError("exponent must be greater than 0.")
        settle(self, m=m, tolerance=tolerance, exponent=exponent)

    def fit(self, original: Series) -> FittedStatistic[FuzzyTemplateMatches]:
        """Calibrate the tolerance on the original series."""
        # two templates of m + 1 samples
        return fit_matching(original, self.tolerance, self._compute, min_length=self.m + 2, pool=_pool)

    def _compute(self, x: FloatArray, tolerance: float) -> FuzzyTemplateMatches:
        m, exponent = self.m, self.exponent
        if np.all(x == x[0]):
            similarity_m = similarity_m1 = 1.0
        else:
            # both lengths use the same number of templates (the first n_vectors)
            n_vectors = len(x) - m
            x, scaled = _representable(x, tolerance, m)
            inv_tol = 1.0 / scaled
            similarity_m = compute_phi(prepare_centered_T(x, m, n_vectors, inv_tol), exponent)
            similarity_m1 = compute_phi(prepare_centered_T(x, m + 1, n_vectors, inv_tol), exponent)
        return FuzzyTemplateMatches(
            m=m,
            tolerance=tolerance,
            exponent=exponent,
            n_samples=len(x),
            similarity_m=similarity_m,
            similarity_m1=similarity_m1,
        )


def fuzzy_entropy(
    time_series: ArrayLike,
    *,
    m: SupportsIndex = 2,
    tolerance: Tolerance | None = None,
    exponent: SupportsFloat = 2,
) -> float:
    """Calculate fuzzy entropy (FuzzyEn): sample entropy with a degree of similarity instead of a binary match.

    Fuzzy entropy measures the regularity of a time series. Where sample entropy counts a pair as a match or not,
    fuzzy entropy gives each pair a similarity from a continuous exponential membership function. It also centers each
    template on its mean.

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of finite values.
    m : int, default=2
        Embedding dimension: templates of length m are compared with templates of
        length m + 1.
    tolerance : float or StandardDeviationTolerance, optional
        The tolerance r in ``exp(-(d / r)**exponent)``, where d is the Chebyshev distance between centered templates.
        A number is in the units of the series. Chen et al. (2007) use ``exp(-d**n / r)``, which depends on the unit of
        the series. To reproduce it, pass ``tolerance=r ** (1 / n)`` and ``exponent=n``. The default is
        0.2 * std(time_series) (population std).
    exponent : float, default=2
        Power n of the scaled distance in the membership function. Larger values make the boundary sharper.

    Returns
    -------
    fuzzyen : float
        Fuzzy entropy in nats, ln(s_m / s_m1), where s_m and s_m1 are the mean similarities of the template pairs of
        length m and m + 1, without self-matches. It is 0.0 for a constant series, and NaN if s_m or s_m1 is zero.

    Raises
    ------
    TypeError
        If m is not an integer.
    ValueError
        If m < 1, exponent <= 0, tolerance is not greater than 0, time_series
        is not 1D or contains non-finite values, or time_series is shorter than m + 2.

    Warns
    -----
    RuntimeWarning
        When either mean similarity is zero. The result is then NaN.

    References
    ----------
    .. [1] Chen, W., et al. "Characterization of surface EMG signal based on fuzzy entropy."
           IEEE Transactions on Neural Systems and Rehabilitation Engineering 15.2 (2007): 266-272.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).standard_normal(1000)
    >>> round(fuzzy_entropy(x, m=2, tolerance=0.2 * np.std(x)), 3)
    2.14

    """
    statistic = FuzzyTemplateMatching(m=m, tolerance=default_tolerance(tolerance), exponent=exponent)
    return entropy_rate(compute_statistic(time_series, statistic))

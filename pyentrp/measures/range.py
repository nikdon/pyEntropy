"""Range entropy: sample or approximate entropy with a distance that is independent of the amplitude.

`range_entropy` is the measure, and `range_match_blocks` finds the pairs within the range distance.
"""

from __future__ import annotations

from collections.abc import Iterator  # noqa: TC003 - runtime annotation
from typing import Literal, SupportsFloat, SupportsIndex, get_args

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import rescale_signal
from pyentrp._common.validation import (
    BoolArray,
    FloatArray,
    IntArray,
    check_choice,
    check_fraction,
    check_integer,
    check_length,
    validate_series,
)
from pyentrp.template_matching.search import CHUNK_ROWS, LATER, log_match_ratio

RangeMethod = Literal["sample", "approximate"]


def within_range_distance(largest: FloatArray, smallest: FloatArray, tolerance: float) -> BoolArray:
    """Return (largest - smallest) / (largest + smallest) <= tolerance, with 0 / 0 (identical templates) True."""
    total = largest + smallest
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((largest - smallest) / total <= tolerance) | (total == 0)


def range_match_blocks(x: FloatArray, m: int, tolerance: float) -> Iterator[tuple[int, BoolArray, BoolArray]]:
    """Yield the template pairs within the range distance, block by block, for m and m + 1 values.

    The range distance of two templates is (max |d_k| - min |d_k|) / (max |d_k| + min |d_k|) over their
    element-wise differences d_k, computed as written so that values on the threshold compare as in the
    definition (common for integer data). Identical templates (0 / 0) match.

    Yields
    ------
    start, match_m, match_m1
        ``match_m[r, c]``: templates start + r and start + 1 + c (of m values, c >= r) match.
        ``match_m1``: the same for the leading rows and columns that have an (m + 1)-th value.

    """
    n = len(x)
    n_m, n_m1 = n - m + 1, n - m
    for start in range(0, n_m - 1, CHUNK_ROWS):
        stop = min(start + CHUNK_ROWS, n_m - 1)
        rows = stop - start
        # largest and smallest absolute difference over the m values of each pair (row, start + 1 + c)
        diff = np.abs(x[start:stop, None] - x[None, start + 1 : n_m])
        largest, smallest = diff, diff.copy()
        for k in range(1, m):
            diff = np.abs(x[start + k : stop + k, None] - x[None, start + 1 + k : n_m + k])
            np.maximum(largest, diff, out=largest)
            np.minimum(smallest, diff, out=smallest)
        match_m = within_range_distance(largest, smallest, tolerance)
        match_m[:, :rows] &= LATER[:rows, :rows]

        # extend the pairs that both have an (m + 1)-th value
        r1, c1 = max(min(stop, n_m1) - start, 0), max(n_m1 - start - 1, 0)
        diff = np.abs(x[start + m : start + m + r1, None] - x[None, start + 1 + m : start + 1 + m + c1])
        match_m1 = match_m[:r1, :c1] & within_range_distance(
            np.maximum(largest[:r1, :c1], diff), np.minimum(smallest[:r1, :c1], diff), tolerance
        )
        yield start, match_m, match_m1


def range_pair_counts(x: FloatArray, m: int, tolerance: float) -> tuple[int, int]:
    """Return the matching pairs among the first n - m templates, for m and m + 1 values (RangeEn-B)."""
    b = a = 0
    for _start, match_m, match_m1 in range_match_blocks(x, m, tolerance):
        b += np.count_nonzero(match_m[: match_m1.shape[0], : match_m1.shape[1]])
        a += np.count_nonzero(match_m1)
    return b, a


def range_template_counts(x: FloatArray, m: int, tolerance: float) -> tuple[IntArray, IntArray]:
    """Return how many other templates each template matches, for m values and for m + 1 values (RangeEn-A)."""
    n_m, n_m1 = len(x) - m + 1, len(x) - m
    counts_m, counts_m1 = np.zeros(n_m, dtype=np.int64), np.zeros(n_m1, dtype=np.int64)
    for start, match_m, match_m1 in range_match_blocks(x, m, tolerance):
        counts_m[start : start + match_m.shape[0]] += np.count_nonzero(match_m, axis=1)
        counts_m[start + 1 : n_m] += np.count_nonzero(match_m, axis=0)
        counts_m1[start : start + match_m1.shape[0]] += np.count_nonzero(match_m1, axis=1)
        counts_m1[start + 1 : start + 1 + match_m1.shape[1]] += np.count_nonzero(match_m1, axis=0)
    return counts_m, counts_m1


def range_entropy(
    time_series: ArrayLike,
    *,
    m: SupportsIndex = 2,
    tolerance: SupportsFloat = 0.2,
    method: RangeMethod = "sample",
) -> float:
    """Calculate range entropy (RangeEn): sample entropy with a distance that is independent of the amplitude.

    RangeEn-B (method="sample") is sample entropy and RangeEn-A (method="approximate") is approximate entropy.
    Both replace the Chebyshev distance by the range distance of two templates. The range distance is
    ``(max |d_k| - min |d_k|) / (max |d_k| + min |d_k|)`` over the element-wise differences d_k. It lies in
    [0, 1], so the tolerance needs no scaling by the standard deviation, and the measure is robust to changes
    of the signal amplitude.

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of finite values.
    m : int, default=2
        Embedding dimension (m >= 1).
    tolerance : float, default=0.2
        Threshold r in [0, 1] for the range distance (d <= r).
    method : {"sample", "approximate"}, default="sample"
        RangeEn-B (pairs of distinct templates, as in sample entropy) or RangeEn-A (self matches
        included, as in approximate entropy).

    Returns
    -------
    rangeen : float
        Range entropy in nats. For method="sample", inf when no templates of m + 1 samples match and NaN when no
        templates of m samples match, as in sample entropy.

    Raises
    ------
    TypeError
        If m is not an integer.
    ValueError
        If m < 1, tolerance is outside [0, 1], method is unknown, or time_series is not 1D, contains
        non-finite values or has fewer than m + 2 samples.

    Warns
    -----
    RuntimeWarning
        When method="sample" and no templates of m + 1 samples match.

    Notes
    -----
    The range distance is 0 / 0 for identical templates; they are counted as matches. Counting them gives
    RangeEn-A its self-matches and treats repeated templates of RangeEn-B as the closest possible
    pair.

    References
    ----------
    .. [1] Omidvarnia, A., Mesbah, M., Pedersen, M., & Jackson, G. (2018). Range entropy: A bridge
           between signal complexity and self-similarity. Entropy, 20(12), 962.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).standard_normal(500)
    >>> round(range_entropy(x, m=2, tolerance=0.2), 3)
    1.475

    """
    x = validate_series(time_series)
    m = check_integer("m", m, 1)
    tolerance = check_fraction("tolerance", tolerance, closed=True)
    check_choice("method", method, get_args(RangeMethod))
    check_length(x, m + 2)

    # The denominator adds two differences, each at most twice the input peak.
    x = rescale_signal(x, headroom=2)
    if method == "sample":
        b, a = range_pair_counts(x, m, tolerance)
        return log_match_ratio(b, a)
    counts_m, counts_m1 = range_template_counts(x, m, tolerance)
    phi_m = np.mean(np.log((counts_m + 1) / len(counts_m)))
    phi_m1 = np.mean(np.log((counts_m1 + 1) / len(counts_m1)))
    return float(phi_m - phi_m1)

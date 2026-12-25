"""Bubble entropy, from the number of swaps that sort each window.

`bubble_entropy` is the measure, and `inversion_counts` gives the swaps of every window.
"""

from __future__ import annotations

import math
from typing import SupportsIndex

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import window_length
from pyentrp._common.validation import InsufficientDataError, IntArray, Series, check_integer, validate_series


def inversion_counts(x: Series, m: int, delay: int) -> IntArray:
    """Return the number of inversions (pairs a < b with x_b < x_a) of every window (embedding vector) of `m` samples.

    This is the number of swaps bubble sort makes to sort the window, which counts only strictly
    larger earlier samples, so ties are never swapped.

    """
    n_win = len(x) - (m - 1) * delay
    counts = np.zeros(n_win, dtype=np.int64)
    for b in range(1, m):
        later = x[b * delay : b * delay + n_win]
        for a in range(b):
            counts += later < x[a * delay : a * delay + n_win]
    return counts


def _renyi2_of_counts(values: IntArray, n_bins: int) -> float:
    """Return the Renyi entropy of order 2, -ln(sum p ** 2), of the distribution of small integers."""
    p = np.bincount(values, minlength=n_bins) / len(values)
    return -math.log(float(np.dot(p, p)))


def bubble_entropy(time_series: ArrayLike, *, m: SupportsIndex, delay: SupportsIndex = 1) -> float:
    """Calculate bubble entropy from the number of swaps that sort each window.

    Each window gets the number of swaps that bubble sort needs to sort it (its number of
    inversions). Let H(k) be the Renyi entropy of order 2 of these swap counts for windows of k samples.
    Bubble entropy is (H(m + 1) - H(m)) / ln((m + 1) / (m - 1)). It needs no tolerance.

    Parameters
    ----------
    time_series : list | np.ndarray
        1D series of finite values.
    m : int
        Embedding dimension (m >= 2). There is no default, because the result changes strongly with m.
    delay : int, default=1
        Time delay between the samples of a window.

    Returns
    -------
    bubble : float
        Bubble entropy (no unit; the ratio of logarithms does not depend on their base).

    Raises
    ------
    TypeError
        If m or delay is not an integer.
    ValueError
        If m < 2, delay < 1, or time_series is not 1D, contains non-finite values or has fewer than
        m * delay + 1 samples.

    References
    ----------
    .. [1] Manis, G., Aktaruzzaman, M., & Sassi, R. (2017). Bubble entropy: An entropy almost free of
           parameters. IEEE Transactions on Biomedical Engineering, 64(11), 2711-2718.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.sin(np.arange(200) / 5)
    >>> round(bubble_entropy(x, m=3), 3)
    0.203

    """
    x = validate_series(time_series, keep_integer=True)
    m = check_integer("m", m, 2)
    delay = check_integer("delay", delay, 1)
    min_length = window_length(m + 1, delay)
    if len(x) < min_length:
        raise InsufficientDataError(f"Time series length ({len(x)}) must be at least m * delay + 1 ({min_length}).")

    inversions_m = inversion_counts(x, m, delay)
    # a window of m + 1 samples adds the inversions of its last sample to those of its first m samples
    n_win = len(x) - m * delay
    last = x[m * delay : m * delay + n_win]
    inversions_m1 = inversions_m[:n_win].copy()
    for a in range(m):
        inversions_m1 += last < x[a * delay : a * delay + n_win]

    h_m = _renyi2_of_counts(inversions_m, m * (m - 1) // 2 + 1)
    h_m1 = _renyi2_of_counts(inversions_m1, (m + 1) * m // 2 + 1)
    return (h_m1 - h_m) / math.log((m + 1) / (m - 1))

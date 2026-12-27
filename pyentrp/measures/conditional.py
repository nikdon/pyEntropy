"""Corrected conditional entropy: how well the preceding levels of a series predict the next one."""

from __future__ import annotations

import math
import operator
from typing import SupportsIndex

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import as_float_without_integer_offset, rescale_signal
from pyentrp._common.validation import (
    Counts,
    FloatArray,
    IntArray,
    check_boolean,
    check_integer,
    check_length,
    validate_series,
)


def quantize(x: FloatArray, levels: int) -> IntArray:
    """Map values to levels 0 .. levels - 1 by equal-width bins over [min, max] (the maximum goes to the top)."""
    # so that the range cannot overflow
    x = rescale_signal(x)
    span = np.ptp(x)
    if span == 0:
        return np.zeros(len(x), dtype=np.int64)
    return np.minimum(np.floor(levels * (x - np.min(x)) / span).astype(np.int64), levels - 1)


def entropy_nats(counts: Counts) -> float:
    """Return the Shannon entropy in nats of the distribution given by positive counts."""
    p = counts / counts.sum()
    return float(-np.dot(p, np.log(p)))


def extend_patterns(labels: IntArray, length: int, target: int) -> tuple[IntArray, IntArray]:
    """Return a label for every pattern of `target` symbols and the count of each label.

    `labels` holds the labels of the patterns of `length` symbols, numbered from 0 without gaps. The new labels are
    numbered the same way.

    Two overlapping patterns identify a longer one, so each step at most doubles the length.

    """
    while length < target:
        shift = min(length, target - length)
        radix = int(labels.max()) + 1
        pairs = labels[:-shift] * radix + labels[shift:]
        if radix * radix <= pairs.size:
            # Compact in key order, using at most one counter per window.
            observed = np.bincount(pairs) != 0
            labels = np.cumsum(observed, dtype=np.intp)[pairs] - 1
        else:
            labels = np.unique(pairs, return_inverse=True)[1].ravel()
        length += shift
    return labels, np.bincount(labels)


def _hopeless_lengths(counts: IntArray, remaining: int, e_first: float, best: float) -> int:
    """Return how many of the next `remaining` pattern lengths are sure to give no CCE below `best`.

    `counts` are those of the patterns of the current length, and `e_first` is the entropy of single symbols.
    Each longer length has one window less. Longer patterns only split the shorter ones, so the entropy
    falls only through the lost window, by at most the entropy of telling that window apart. A pattern that
    occurs once stays unique when extended, so at most one singleton is lost per length as well.

    """
    singletons = operator.index(np.count_nonzero(counts == 1))
    n_windows = int(counts.sum())
    # The bound decreases as windows are lost. Past the singleton count it is nonpositive.
    low, high = 0, min(remaining, singletons)
    threshold = best + 1e-9
    while low < high:
        lost = (low + high + 1) // 2
        windows = n_windows - lost
        drop = math.log1p(1 / windows) + math.log(windows) / (windows + 1)
        bound = (singletons - lost) / windows * e_first - drop
        if bound > threshold:
            low = lost
        else:
            high = lost - 1
    return low


def corrected_conditional_entropy(
    time_series: ArrayLike,
    *,
    levels: SupportsIndex = 6,
    max_length: SupportsIndex | None = None,
    normalize: bool = False,
) -> float:
    """Calculate corrected conditional entropy (CCE): the entropy of the next level given the preceding levels.

    The series is quantized into `levels` equal-width levels. Let E(L) be the Shannon entropy of the
    patterns of L consecutive levels. With no history, CCE(1) is the unconditional entropy E(1). For pattern
    lengths L >= 2, the conditional entropy of the next level is corrected for patterns seen only once.
    CCE(L) = E(L) - E(L - 1) + perc(L) * E(1), where perc(L) is the fraction of windows whose
    pattern occurs exactly once. The result is the minimum of CCE(L) over L, which is low for regular series.

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of finite values.
    levels : int, default=6
        Number of quantization levels (2 to 2**53). Porta et al. use 6.
    max_length : int, optional
        Largest pattern length L. By default L grows until every pattern occurs once. Beyond that length,
        CCE(L) = E(1) - ln((w + 1) / w), where w = n - L + 1 is the number of windows. CCE(L) therefore falls as
        w gets small. An explicit limit evaluates these lengths too. With a limit close to n, a low result may reflect
        the lack of windows, not a regular series.
    normalize : bool, default=False
        Divide by E(1), the Shannon entropy of the levels, so the result is between 0 and 1. The regularity index of
        Porta et al. is 1 minus this result.

    Returns
    -------
    cce : float
        Minimum corrected conditional entropy over L, in nats (or normalized). 0.0 for a constant series.

    Raises
    ------
    TypeError
        If levels or max_length is not an integer, or normalize is not a boolean.
    ValueError
        If levels < 2 or above 2**53, max_length < 1, or time_series is not 1D, contains non-finite values or has fewer
        than two samples.

    References
    ----------
    .. [1] Porta, A., Baselli, G., Liberati, D., Montano, N., Cogliati, C., Gnecchi-Ruscone, T., Malliani,
           A., & Cerutti, S. (1998). Measuring regularity by means of a corrected conditional entropy in
           sympathetic outflow. Biological Cybernetics, 78(1), 71-78.

    Examples
    --------
    >>> import numpy as np
    >>> round(corrected_conditional_entropy(np.sin(np.arange(500) / 4)), 3)
    0.105

    """
    x = validate_series(time_series, keep_integer=True)
    levels = check_integer("levels", levels, 2, 2**53)
    normalize = check_boolean("normalize", normalize)
    if max_length is not None:
        max_length = check_integer("max_length", max_length, 1)
    check_length(x, 2)

    # Compact the observed levels before encoding pairs. Memory then depends on
    # the sample count even when the requested quantization is very fine.
    quantized = quantize(as_float_without_integer_offset(x), levels)
    _, symbols, counts = np.unique(quantized, return_inverse=True, return_counts=True)
    symbols = symbols.ravel()
    alphabet = len(counts)
    if alphabet == 1:
        return 0.0
    n = len(symbols)
    limit = n if max_length is None else min(max_length, n)
    patterns, length = symbols, 1
    e_first = e_previous = best = entropy_nats(counts)
    while length < limit:
        if len(counts) == patterns.size:
            # All longer patterns are also singletons. With an explicit limit
            # the smallest remaining correction is at the last requested length.
            if max_length is not None:
                remaining = n - limit + 1
                best = min(best, e_first + math.log(remaining / (remaining + 1)))
            break
        skip = _hopeless_lengths(counts, limit - length, e_first, best)
        if skip:
            patterns, counts = extend_patterns(patterns, length, length + skip)
            length += skip
            e_previous = entropy_nats(counts)
            continue
        patterns, counts = extend_patterns(patterns, length, length + 1)
        length += 1
        e = entropy_nats(counts)
        single = np.count_nonzero(counts == 1) / patterns.size
        best = min(best, e - e_previous + single * e_first)
        if best <= 0.0:
            return 0.0
        e_previous = e

    cce = best / e_first if normalize else best
    return float(cce) if cce > 0.0 else 0.0

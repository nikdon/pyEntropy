"""Operations on the samples of a signal: delay embedding and scaling.

`time_delay_embedding` returns the embedding vectors (windows) of a series. `window_length` returns the number of
samples that one window spans. `rescale_signal` scales by a power of two, so that squares and sums do not overflow.
"""

from __future__ import annotations

import math
from typing import Any, SupportsIndex

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray  # noqa: TC002

from pyentrp._common.validation import FloatArray, Series, check_integer, check_length, check_unmasked


def as_float_without_integer_offset(x: Series) -> FloatArray:
    """Convert to float64, removing a common integer offset from each row before rounding."""
    if x.size and x.dtype.kind in "iu":
        low, high = x.min(axis=-1, keepdims=True), x.max(axis=-1, keepdims=True)
        # The value nearest zero in the range keeps the difference within the original integer dtype.
        offset = np.clip(np.zeros_like(low), low, high)
        x = x - offset
    return x.astype(float, copy=False)


def integer_offset(x: Series) -> int:
    """Return the integer to subtract from a series so that means and differences keep their precision in float64.

    It is 0 for floats, and for integers that float64 holds exactly (magnitude up to 2**53). For larger integers it
    is the value in the range of the series nearest zero, so that ``x - offset`` fits the dtype of x.

    """
    if x.dtype.kind not in "iu" or not x.size:
        return 0
    low, high = int(x.min()), int(x.max())
    if max(-low, high) <= 2**53:
        return 0
    return min(max(low, 0), high)


def rescale_signal(x: FloatArray, *, headroom: int | None = None) -> FloatArray:
    """Scale by a power of two for amplitude-invariant calculations.

    By default the peak magnitude ends up in [0.5, 1), so that squares and sums of it do not overflow. With
    `headroom`, a peak of 1 or more is lowered only when it comes within that many bits of the largest float. Small
    samples next to a large one then keep their digits.

    """
    peak = float(np.max(np.abs(x), initial=0.0))
    exponent = math.frexp(peak)[1]
    limit = 0 if headroom is None else np.finfo(float).maxexp - headroom
    target = min(max(exponent, 0), limit)
    return x if target == exponent else np.ldexp(x, target - exponent)


def mean_and_std(x: Series) -> tuple[float, float]:
    """Return the mean and population standard deviation of a nonempty array at any finite amplitude."""
    # Squares and sums of the original values can overflow or underflow. Scaling by a power of two is exact.
    exponent = math.frexp(max(-float(x.min()), float(x.max())))[1]
    scaled = np.ldexp(x, -exponent)
    return math.ldexp(float(np.mean(scaled)), exponent), math.ldexp(float(np.std(scaled)), exponent)


def window_length(m: int, delay: int) -> int:
    """Return the number of samples that a window of `m` samples taken `delay` apart spans."""
    return (m - 1) * delay + 1


def time_delay_embedding(time_series: ArrayLike, *, m: SupportsIndex, delay: SupportsIndex) -> NDArray[Any]:
    """Return the time-delay embedding: every embedding vector (window) of `m` samples taken `delay` apart, one per row.

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of n samples.
    m : int
        Embedding dimension: the number of samples in each window (>= 1).
    delay : int
        Number of steps between the samples of a window (>= 1).

    Returns
    -------
    embedded : ndarray
        One window per row, with shape (n - (m - 1) * delay, m).
        For an array the result is a read-only view of its data (no copy is made), so copy it
        before modifying it in place.

    Raises
    ------
    TypeError
        If m or delay is not an integer.
    ValueError
        If m or delay is below 1, the series is too short or a value is masked.

    Examples
    --------
    >>> time_delay_embedding([1, 2, 3, 4, 5], m=3, delay=1)
    array([[1, 2, 3],
           [2, 3, 4],
           [3, 4, 5]])

    """
    m = check_integer("m", m, 1)
    delay = check_integer("delay", delay, 1)
    check_unmasked(time_series)
    window = window_length(m, delay)
    if np.ndim(time_series) == 1:  # InsufficientDataError, so that a multiscale procedure gives NaN
        check_length(np.asarray(time_series), window)
    view = sliding_window_view(time_series, window_shape=window)
    return view[:, ::delay] if delay > 1 else view

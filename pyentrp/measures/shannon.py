"""Shannon entropy of the values of a series, regardless of their order.

`shannon_entropy` also accepts strings, bytes and sequences of any values.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.validation import check_unmasked
from pyentrp.distributions.information import shannon_bits


def _symbol(value: object) -> object:
    """Return math.nan for every NaN and NaT, so that they count as one symbol. Otherwise return the value."""
    missing = isinstance(value, (float, complex, np.inexact, np.datetime64, np.timedelta64)) and value != value  # noqa: PLR0124
    # isinstance narrows value to NumPy types of unknown precision, though it is returned as an object
    return math.nan if missing else value  # pyright: ignore[reportUnknownVariableType]


def shannon_entropy(time_series: ArrayLike) -> float:
    """Calculate the Shannon entropy of the distribution of the values, regardless of their order.

    The entropy is -sum p log2 p over the frequencies p of the distinct values. This function takes a series.
    `shannon` takes a `Distribution`.

    Parameters
    ----------
    time_series : np.ndarray | list | str | bytes
        1D sample data. Each distinct value, or character of a string, is one symbol, and NaN is a symbol too.
        Values of a list may have different types and need no order. Equal numbers, such as 1 and 1.0, are one symbol.

    Returns
    -------
    ent : float
        The Shannon entropy in bits. It is 0.0 when only one symbol occurs.

    Raises
    ------
    TypeError
        If time_series is not a sequence, such as an iterator, a set or a single number, or a value is unhashable.
    ValueError
        If time_series is empty or not one-dimensional, or a value is masked.

    Examples
    --------
    >>> shannon_entropy("aabb")
    1.0
    >>> shannon_entropy([1, 2, 3, 4])
    2.0

    """
    check_unmasked(time_series)
    if isinstance(time_series, (str, bytes)):
        counts = np.fromiter(Counter(time_series).values(), dtype=float)
    else:
        # A common dtype would merge 1 with "1", or round large integers. Only an array already has one.
        values = np.asarray(time_series, dtype=None if hasattr(time_series, "__array__") else object)
        # NumPy wraps an iterator or a set as one object, which would count as a single symbol
        if values.ndim == 0:
            raise TypeError(f"time_series must be a sequence of values, got {type(time_series).__name__}.")
        if values.ndim > 1:
            raise ValueError("time_series must be a 1D array.")
        if values.dtype == object:
            counts = np.fromiter(Counter(map(_symbol, values)).values(), dtype=float)
        else:
            _, counts = np.unique(values, return_counts=True)

    if counts.size == 0:
        raise ValueError("time_series must not be empty.")
    return shannon_bits(counts / counts.sum())

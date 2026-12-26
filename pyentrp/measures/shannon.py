"""Shannon entropy of the values of a series, regardless of their order.

`shannon_entropy` also accepts strings, bytes and sequences of any values.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp.distributions.information import shannon_bits


def shannon_entropy(time_series: ArrayLike) -> float:
    """Calculate the Shannon entropy of the distribution of the values, regardless of their order.

    The entropy is -sum p log2 p over the frequencies p of the distinct values. This function takes a series.
    `shannon` takes a `Distribution`.

    Parameters
    ----------
    time_series : np.ndarray | list | str | bytes
        One-dimensional sample data; each distinct value (or character of a string) is a symbol, and so is NaN.

    Returns
    -------
    ent : float
        The Shannon entropy in bits; 0.0 when only one symbol occurs.

    Raises
    ------
    TypeError
        If time_series is not a sequence, such as an iterator, a set or a single number.
    ValueError
        If time_series is empty or not one-dimensional.

    Examples
    --------
    >>> shannon_entropy("aabb")
    1.0
    >>> shannon_entropy([1, 2, 3, 4])
    2.0

    """
    if isinstance(time_series, (str, bytes)):
        counts = np.fromiter(Counter(time_series).values(), dtype=float)
    else:
        values = np.asarray(time_series)
        # NumPy wraps an iterator or a set as one object, which would count as a single symbol
        if values.ndim == 0:
            raise TypeError(f"time_series must be a sequence of values, got {type(time_series).__name__}.")
        if values.ndim > 1:
            raise ValueError("time_series must be a 1D array.")
        _, counts = np.unique(values, return_counts=True)

    if counts.size == 0:
        raise ValueError("time_series must not be empty.")
    return shannon_bits(counts / counts.sum())

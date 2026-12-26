"""Batches of series: their rows, the arrays of results, and views that protect the input."""

from __future__ import annotations

from typing import Any, SupportsFloat, SupportsIndex, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray  # noqa: TC002 - resolve annotations at runtime

from pyentrp._common.validation import FloatArray, Series, as_array

Features = dict[str, FloatArray]


def read_only_view(x: Series) -> Series:
    """Return a read-only view, so that the array of the caller stays as it is."""
    if not x.flags.writeable:
        return x
    view = x.view()
    view.flags.writeable = False
    return view


def batch_series(time_series: ArrayLike, axis: SupportsIndex) -> NDArray[Any]:
    """Return the array with time as its last axis, keeping integers exact."""
    rows = np.moveaxis(as_array(time_series), axis, -1)
    if 0 in rows.shape[:-1]:
        raise ValueError("The batch must contain at least one series.")
    return rows


def as_scalar(value: SupportsFloat) -> float:
    """Return a real number as a float. Reject an array with one or more dimensions, even if it has one element."""
    if isinstance(value, np.ndarray) and value.ndim:
        raise TypeError("A measure must end with a function that returns one real number.")
    # the check above narrows the type of value to an array of an unknown dtype
    return float(cast("SupportsFloat", value))


def empty_values(shape: tuple[int, ...], names: tuple[str, ...] | None) -> FloatArray | Features:
    """Return an array of NaN, or one for each name."""
    if names is None:
        return np.full(shape, np.nan)
    return {name: np.full(shape, np.nan) for name in names}


def store(values: FloatArray | Features, index: tuple[int, ...], result: Any) -> None:
    """Write the result of a measure into the arrays of `empty_values`."""
    if isinstance(values, dict):
        for name, array in values.items():
            array[index] = result[name]
    else:
        values[index] = result

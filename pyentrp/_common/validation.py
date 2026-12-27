"""Input checks and small tools shared by every part of the library.

`validate_series` and the `check_...` functions reject invalid input, with the same wording everywhere. `warn` points a
warning at the line of the caller. `InsufficientDataError` says that a series is too short to be measured.
"""

from __future__ import annotations

import math
import operator
import os
import sys
import warnings
from typing import TYPE_CHECKING, Any, Literal, SupportsFloat, SupportsIndex, TypeGuard, TypeVar, cast, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from collections.abc import Iterable


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.integer[Any]]
BoolArray = NDArray[np.bool_]
Series = FloatArray | IntArray  # a validated series: floats, or integers where only comparisons matter
Counts = IntArray | FloatArray  # np.bincount gives integers, or floats when weighted

# the root of pyentrp, one level above this module
PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


class InsufficientDataError(ValueError):
    """The series does not hold enough data for the measure. The multiscale procedures turn this into NaN."""


def warn(message: str, category: type[Warning]) -> None:
    """Issue a warning attributed to the first caller outside pyentrp, however deep the call."""
    frame, level = sys._getframe(0), 1
    while frame is not None and frame.f_code.co_filename.startswith(PACKAGE_DIR):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, category, stacklevel=level)


def settle(frozen: object, **fields: object) -> None:
    """Store the validated fields of a frozen dataclass, whose constructor does not allow direct assignment."""
    for name, value in fields.items():
        object.__setattr__(frozen, name, value)


DType = TypeVar("DType", bound=np.generic)


def freeze(array: NDArray[DType]) -> NDArray[DType]:
    """Make an array and the arrays that it views unwritable, and return a view of it."""
    array.setflags(write=False)
    base = array.base
    while isinstance(base, np.ndarray):
        base.setflags(write=False)
        base = base.base
    return array.view()


def check_length(x: Series, minimum: int) -> None:
    """Raise InsufficientDataError if the series is shorter than `minimum`."""
    if len(x) < minimum:
        raise InsufficientDataError(f"Time series length ({len(x)}) must be at least {minimum}.")


def check_integer(name: str, value: SupportsIndex, minimum: int, maximum: int | None = None) -> int:
    """Validate the bounds and return a Python int, so that NumPy integers do not narrow index arithmetic.

    Raises
    ------
    TypeError
        If value is not an integer.
    ValueError
        If value is below the minimum or above the maximum (when given).

    """
    # operator.index would read True as 1
    if isinstance(value, (bool, np.bool_)) or not hasattr(value, "__index__"):
        raise TypeError(f"{name} must be an integer, got {type(cast('object', value)).__name__}.")
    value = operator.index(value)
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be an integer <= {maximum}.")
    return value


def check_boolean(name: str, value: object) -> bool:
    """Return a Python bool. Other values raise TypeError, because a text such as "False" is true."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean, got {type(value).__name__}.")
    return bool(cast("object", value))


def is_integer(value: object) -> TypeGuard[int | np.integer[Any]]:
    """Return True for a Python or NumPy integer."""
    return isinstance(value, (int, np.integer))


def all_uint64(values: Iterable[object]) -> bool:
    """Return True if every value is an integer that an unsigned 64-bit integer holds."""
    return all(is_integer(value) and 0 <= int(value) < 2**64 for value in values)


def is_list_or_tuple(raw: object) -> bool:
    """Return True for a list or a tuple. Unlike isinstance, it leaves the static type of `raw` as it is."""
    return isinstance(raw, (list, tuple))


def check_unmasked(raw: object, name: str = "time_series") -> None:
    """Raise ValueError if a value is masked. A conversion to an array would use the value under the mask."""
    if np.ma.is_masked(raw):
        raise ValueError(f"{name} must not contain masked values.")


def _check_numbers(array: NDArray[Any]) -> None:
    """Raise for text and missing times, which a conversion to float would turn into ordinary numbers."""
    match array.dtype.kind:
        case "S" | "U":
            raise TypeError("time_series must contain real numbers.")
        case "O" if any(isinstance(value, (str, bytes)) for value in array.flat):
            raise TypeError("time_series must contain real numbers.")
        case "M" | "m" if np.any(np.isnat(array)):
            raise ValueError("time_series must contain only finite values.")
        case _:
            pass


def as_array(raw: ArrayLike) -> NDArray[Any]:
    """Convert to an array of numbers. Raise if a value is masked, a text or a missing time.

    Large unsigned integers of a list stay exact, which NumPy alone would round to float.
    """
    check_unmasked(raw)
    array = np.asarray(raw)
    if is_list_or_tuple(raw):
        if array.ndim > 1:  # a batch given as a list of series, each of which may have a mask
            for row in cast("Iterable[object]", raw):
                check_unmasked(row)
        if array.dtype == np.float64 and np.any(array >= 2**63) and all_uint64(np.asarray(raw, dtype=object).flat):
            return np.asarray(raw, dtype=np.uint64)
    _check_numbers(array)
    return array


@overload
def validate_series(time_series: ArrayLike, keep_integer: Literal[False] = False) -> FloatArray: ...
@overload
def validate_series(time_series: ArrayLike, keep_integer: bool) -> FloatArray | IntArray: ...
def validate_series(time_series: ArrayLike, keep_integer: bool = False) -> FloatArray | IntArray:
    """Check that the series is 1D and finite, and return it as an array of floats.

    With `keep_integer`, integer input keeps its dtype. Use this where values are only compared, because
    float64 rounds integers above 2**53. For example, it makes 2**53 and 2**53 + 1 equal.

    Raises
    ------
    TypeError
        If the series contains complex numbers or text.
    ValueError
        If the series is not 1D or contains NaN, NaT, infinite or masked values.

    """
    time_series = as_array(time_series)
    if np.iscomplexobj(time_series):
        raise TypeError("time_series must contain real numbers.")
    if not (keep_integer and time_series.dtype.kind in "iu"):
        time_series = time_series.astype(float, copy=False)

    if time_series.ndim != 1:
        raise ValueError("time_series must be a 1D array.")

    if not np.all(np.isfinite(time_series)):
        raise ValueError("time_series must contain only finite values.")

    return time_series


def check_order(q: SupportsFloat) -> float:
    """Return the parameter q of the Rényi and Tsallis entropies as a float.

    Raises
    ------
    ValueError
        If q is not a finite number > 0 other than 1.

    """
    q = float(q)
    if not (q > 0 and q != 1 and math.isfinite(q)):
        raise ValueError("q must be a finite number > 0 other than 1 (q = 1 is the Shannon entropy).")
    return q


def check_fraction(name: str, value: SupportsFloat, *, closed: bool) -> float:
    """Return a number between 0 and 1 as a float. `closed` states whether 0 and 1 are allowed.

    Raises
    ------
    ValueError
        If value is outside the interval (this includes NaN).

    """
    value = float(value)
    if not (0 <= value <= 1 if closed else 0 < value < 1):
        raise ValueError(f"{name} must be in {'[0, 1]' if closed else '(0, 1)'}.")
    return value

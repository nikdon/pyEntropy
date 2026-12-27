"""The result of a multiscale procedure with diagnostics.

With ``diagnostics=True``, a procedure returns a `MultiscaleResult`. It holds the results and, for each of them, the
value of the statistic and a status.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, StrEnum
from numbers import Real
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray  # noqa: TC002 - resolve annotations at runtime

from pyentrp._common.batch import Features  # noqa: TC001 - runtime annotation
from pyentrp._common.validation import FloatArray  # noqa: TC001 - runtime annotation

if TYPE_CHECKING:
    from collections.abc import Iterable


class MultiscaleStatus(StrEnum):
    """The statuses that a multiscale procedure gives a result itself.

    - OK: the value of the statistic is usable.
    - TOO_SHORT: the derived series is shorter than the statistic accepts.
    - INSUFFICIENT_DATA: the statistic or the functional raised `InsufficientDataError`.
    - UNDEFINED_VARIANCE: the variance at scale 1.
    """

    OK = "ok"
    TOO_SHORT = "too_short"
    INSUFFICIENT_DATA = "insufficient_data"
    UNDEFINED_VARIANCE = "undefined_variance"

    __repr__ = Enum.__str__


@dataclass(frozen=True, slots=True, eq=False)
class MultiscaleResult:
    """The results of a procedure and, for each of them, the value of the statistic and a status.

    The arrays are read-only. Each has the batch shape followed by one axis along `coordinates`.

    Attributes
    ----------
    values : np.ndarray or dict of str to np.ndarray
        What the procedure returns without diagnostics.
    statistics : np.ndarray of object
        The value of the statistic behind each result, or None if there is none. For `composite_multiscale` it is a
        tuple with one value per offset. For `refined_composite_multiscale` it is the pooled value.
    status : np.ndarray of str
        TOO_SHORT, INSUFFICIENT_DATA or UNDEFINED_VARIANCE of `MultiscaleStatus`, or else the `status` attribute of the
        value of the statistic if that is a string, such as a member of a `StrEnum`, and OK otherwise. For a tuple it
        is OK if every item is, and otherwise the first status that is not OK. The array holds the strings, which
        compare equal to the members.
    n_samples : np.ndarray of int
        Length of the derived series, or of the first one if there are several. A series that is too short still
        reports its length, and UNDEFINED_VARIANCE reports 0.
    coordinates : tuple of int
        The scales, or the node positions of `hierarchical`.

    """

    values: FloatArray | Features
    statistics: NDArray[np.object_]
    status: NDArray[np.str_]
    n_samples: NDArray[np.int64]
    coordinates: tuple[int, ...]

    def __post_init__(self) -> None:
        """Make the arrays read-only."""
        values = self.values.values() if isinstance(self.values, dict) else (self.values,)
        for array in (*values, self.statistics, self.status, self.n_samples):
            array.flags.writeable = False

    def __reduce__(self) -> tuple[type[MultiscaleResult], tuple[object, ...]]:
        """Pickle the fields, and rebuild the result from them."""
        # through the constructor, because unpickled arrays would be writable
        return type(self), (self.values, self.statistics, self.status, self.n_samples, self.coordinates)

    def attribute(self, name: str) -> NDArray[Any]:
        """Return the attribute `name` of every item of `statistics`, NaN where there is none.

        A tuple of values of the statistic gives the tuple of their attributes. Real numbers give a numeric array, and
        other attributes an array of objects.
        """
        statistics = cast("Iterable[object]", self.statistics.flat)  # NumPy does not type the None entries
        found = [np.nan if statistic is None else _attribute(statistic, name) for statistic in statistics]
        if all(isinstance(value, Real) for value in found):
            array = np.array(found)
        else:
            array = np.empty(len(found), dtype=object)
            for i, value in enumerate(found):
                array[i] = value
        array = array.reshape(self.statistics.shape)
        array.flags.writeable = False
        return array


def _attribute(statistic: Any, name: str) -> Any:
    if type(statistic) is tuple:
        parts = cast("tuple[Any, ...]", statistic)
        return tuple(getattr(part, name) for part in parts)
    return getattr(statistic, name)

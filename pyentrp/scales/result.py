"""The result of a multiscale procedure with diagnostics.

A procedure returns a `MultiscaleResult` with ``diagnostics=True``: the values, and behind each one the value of the
statistic and the status.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
from numpy.typing import NDArray  # noqa: TC002 - resolve annotations at runtime

from pyentrp._common.batch import Features  # noqa: TC001 - runtime annotation
from pyentrp._common.validation import FloatArray  # noqa: TC001 - runtime annotation


@dataclass(frozen=True, slots=True, eq=False)
class MultiscaleResult:
    """The values of a procedure and, behind each of them, the value of the statistic and the status.

    The arrays are read-only. Each has the batch shape followed by one axis along `coordinates`.

    Attributes
    ----------
    values : np.ndarray or dict of str to np.ndarray
        What the procedure returns without diagnostics.
    statistics : np.ndarray of object
        The value of the statistic behind each value, or None if there is none. `composite_multiscale` has a tuple
        with one for each offset, and `refined_composite_multiscale` has the pooled one.
    status : np.ndarray of str
        "too_short", "insufficient_data", "undefined_variance", or the `status` of the value of the statistic, which
        is "ok" if it has none. A tuple is "ok" if all of its items are, else it has the first other status.
    n_samples : np.ndarray of int
        Length of the derived series, of the first one if there are several, and 0 if there is none.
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
        found = [np.nan if statistic is None else _attribute(statistic, name) for statistic in self.statistics.flat]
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
        return tuple(getattr(part, name) for part in statistic)
    return getattr(statistic, name)

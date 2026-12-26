"""What a measure is made of: a statistic that is computed from a series, and a functional of its value.

::

    series --statistic--> value of the statistic --functional--> number

A `Measure` holds these two parts. A statistic is a function of a series, or an object with a `fit` method if it needs
to be calibrated on the original series before it is computed from shorter series derived from it. Nothing in this
module knows a particular statistic, measure or multiscale procedure.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Protocol, SupportsFloat, SupportsIndex, TypeVar, cast, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray  # noqa: TC002 - resolve annotations at runtime

from pyentrp._common.validation import FloatArray, Series, as_array, check_length, settle, validate_series

S = TypeVar("S")
R = TypeVar("R", bound=float | dict[str, float])
T = TypeVar("T")

Kind = Literal["mean", "variance", "difference"]
Features = dict[str, FloatArray]


@dataclass(frozen=True, slots=True)
class DerivedSeries:
    """One series and its place in a multiscale decomposition.

    Attributes
    ----------
    series : np.ndarray
        The samples, read-only.
    scale : int
        Number of input samples per derived sample, the scale factor of Costa et al.
    kind : {"mean", "variance", "difference"}
        A mean keeps the unit of the input, a variance squares it, and a half difference is centered on zero.
    offset : int
        Zero-based index of the first sample of the input that is used.
    position : int
        Zero-based breadth-first position in the tree of `hierarchical`.

    """

    series: Series
    scale: int = 1
    kind: Kind = "mean"
    offset: int = 0
    position: int = 0


@dataclass(frozen=True, slots=True)
class FittedStatistic(Generic[S]):
    """A statistic whose data-dependent settings are fixed: they were calibrated on one original series.

    Attributes
    ----------
    compute : callable
        Takes a `DerivedSeries` and returns the value of the statistic for it. It raises ValueError if the settings
        have no meaning for that kind of series.
    min_length : int
        Length of the shortest series that `compute` accepts.
    pool : callable or None
        Combines a list of values of the statistic into one, or None if there is no usual way to do it.
    check_kind : callable or None
        Checks a derived series kind ("mean", "variance", or "difference"). Raise ValueError for an incompatible
        setting. Multiscale procedures call it even if a series is too short to compute.

    """

    compute: Callable[[DerivedSeries], S]
    min_length: int = 1
    pool: Callable[[Sequence[S]], S] | None = None
    check_kind: Callable[[Kind], None] | None = field(default=None, kw_only=True)


class Statistic(Protocol[S]):
    """Anything with a `fit` method that returns a `FittedStatistic`."""

    def fit(self, original: Series, /) -> FittedStatistic[S]:
        """Calibrate on the original series, and return the statistic for that series and those derived from it."""
        ...


def fit_statistic(statistic: Statistic[S] | Callable[[Series], S], x: Series) -> FittedStatistic[S]:
    """Fit a calibrated statistic or adapt a plain function to a writable copy of each series."""
    fit = getattr(statistic, "fit", None)
    if callable(fit):
        return cast("FittedStatistic[S]", fit(x))
    if callable(statistic):
        return FittedStatistic(lambda derived: statistic(derived.series.copy()))
    raise TypeError("statistic must be a function of a series or an object with a fit method.")


@overload
def compute_statistic(time_series: ArrayLike, statistic: Statistic[S]) -> S: ...
@overload
def compute_statistic(time_series: ArrayLike, statistic: Callable[[Series], S]) -> S: ...
def compute_statistic(time_series: ArrayLike, statistic: Statistic[S] | Callable[[Series], S]) -> S:
    """Return the value of a statistic for one series.

    Objects with a `fit` method are calibrated first. A plain function gets a writable copy of the validated series.

    Examples
    --------
    >>> from pyentrp import OrdinalPatterns
    >>> compute_statistic([4, 7, 9, 10, 6, 11, 3], OrdinalPatterns(order=2)).counts
    array([4, 2])

    """
    x = readonly(validate_series(time_series, keep_integer=True))
    fitted = fit_statistic(statistic, x)
    check_length(x, fitted.min_length)
    return fitted.compute(DerivedSeries(x))


@dataclass(frozen=True, slots=True, init=False)
class Measure(Generic[S, R]):
    """A statistic and the functional that turns its value into a number.

    Call a measure with a series, or pass it to a multiscale procedure. It does not depend on any series, so one
    measure can be used many times. In `Measure[S, R]`, `S` is the type of the statistic's value and `R` is the
    result for one series.

    Attributes
    ----------
    statistic : Statistic or callable
        The statistic: an object such as `OrdinalPatterns`, or a function of a series.
    functional : callable or dict of str to callable
        A function of the value of the statistic that returns a real number. Several named functionals share one value,
        and then the result is a dict with the same names.

    Examples
    --------
    >>> from pyentrp import OrdinalPatterns, jensen_shannon_complexity, shannon
    >>> x = [4, 7, 9, 10, 6, 11, 3]
    >>> round(Measure(OrdinalPatterns(order=2), shannon)(x), 3)
    0.918
    >>> plane = Measure(OrdinalPatterns(order=2), {"H": shannon, "C": jensen_shannon_complexity})
    >>> sorted(plane(x))
    ['C', 'H']

    """

    statistic: Statistic[S] | Callable[[Series], S]
    functional: Callable[[S], SupportsFloat] | Mapping[str, Callable[[S], SupportsFloat]]

    @overload
    def __init__(
        self: Measure[T, dict[str, float]],
        statistic: Statistic[T],
        functional: Mapping[str, Callable[[T], SupportsFloat]],
    ) -> None: ...
    @overload
    def __init__(
        self: Measure[T, float],
        statistic: Statistic[T],
        functional: Callable[[T], SupportsFloat],
    ) -> None: ...
    @overload
    def __init__(
        self: Measure[T, dict[str, float]],
        statistic: Callable[[Series], T],
        functional: Mapping[str, Callable[[T], SupportsFloat]],
    ) -> None: ...
    @overload
    def __init__(
        self: Measure[T, float],
        statistic: Callable[[Series], T],
        functional: Callable[[T], SupportsFloat],
    ) -> None: ...
    def __init__(
        self,
        statistic: Statistic[S] | Callable[[Series], S],
        functional: Callable[[S], SupportsFloat] | Mapping[str, Callable[[S], SupportsFloat]],
    ) -> None:
        """Check and store the statistic and the functional or functionals."""
        if isinstance(statistic, type) or not (callable(statistic) or callable(getattr(statistic, "fit", None))):
            raise TypeError("statistic must be a function of a series or an object with a fit method.")
        if isinstance(functional, Mapping):
            functional = dict(functional)
            if not functional or not all(isinstance(name, str) and callable(f) for name, f in functional.items()):
                raise TypeError("functional must map at least one name to a function of the value of the statistic.")
        elif not callable(functional):
            raise TypeError("functional must be a function of the value of the statistic, or a dict of such functions.")
        settle(self, statistic=statistic, functional=functional)

    @property
    def names(self) -> tuple[str, ...] | None:
        """The names of the results, or None if the result is one number."""
        return tuple(self.functional) if isinstance(self.functional, Mapping) else None

    def value(self, statistic: S) -> R:
        """Apply the functional to a value of the statistic that was computed before."""
        if isinstance(self.functional, Mapping):
            return cast("R", {name: as_scalar(function(statistic)) for name, function in self.functional.items()})
        return cast("R", as_scalar(self.functional(statistic)))

    @overload
    def __call__(self, time_series: ArrayLike, *, axis: None = None) -> R: ...
    @overload
    def __call__(self: Measure[S, dict[str, float]], time_series: ArrayLike, *, axis: SupportsIndex) -> Features: ...
    @overload
    def __call__(self: Measure[S, float], time_series: ArrayLike, *, axis: SupportsIndex) -> FloatArray: ...
    def __call__(self, time_series: ArrayLike, *, axis: SupportsIndex | None = None) -> R | FloatArray | Features:
        """Return the result for one series, or for each series along the time axis `axis`."""
        if axis is None:
            return self.value(compute_statistic(time_series, self.statistic))
        rows = batch_series(time_series, axis)
        values = empty_values(rows.shape[:-1], self.names)
        for index in np.ndindex(rows.shape[:-1]):
            store(values, index, self.value(compute_statistic(rows[index], self.statistic)))
        return values


def readonly(x: Series) -> Series:
    """Return a view that cannot change the array of the caller."""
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
    """Convert a real number, and reject an array even if it has one element."""
    if isinstance(value, np.ndarray) and value.ndim:
        raise TypeError("A measure must end with a function that returns one real number.")
    return float(value)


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

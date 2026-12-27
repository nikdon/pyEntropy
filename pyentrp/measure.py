"""A measure is a statistic of a series, followed by a functional that turns the value of the statistic into a number.

::

    series --statistic--> value of the statistic --functional--> number

A `Measure` holds these two parts. A statistic is a function of a series, or an object with a `fit` method. `fit`
calibrates the statistic on the original series. The calibrated statistic is then computed from that series, or from
shorter series derived from it. Nothing in this module knows a particular statistic, measure or multiscale procedure.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from functools import partial
from typing import Any, Generic, Protocol, SupportsFloat, SupportsIndex, TypeVar, cast, overload

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - resolve annotations at runtime

from pyentrp._common.batch import Features, as_scalar, batch_series, empty_values, read_only_view, store
from pyentrp._common.validation import FloatArray, Series, check_length, settle, validate_series

S = TypeVar("S")
R = TypeVar("R", bound=float | dict[str, float])
T = TypeVar("T")


class SeriesKind(StrEnum):
    """What a derived series holds.

    - MEAN: samples or means, in the unit of the input.
    - VARIANCE: variances, in that unit squared.
    - DIFFERENCE: half differences, centered on 0.
    """

    MEAN = "mean"
    VARIANCE = "variance"
    DIFFERENCE = "difference"

    __repr__ = Enum.__str__


@dataclass(frozen=True, slots=True, eq=False)
class DerivedSeries:
    """One series and its place in a multiscale decomposition.

    Attributes
    ----------
    series : np.ndarray
        The samples, read-only.
    scale : int
        Number of input samples per derived sample: the scale factor of Costa et al.
    kind : SeriesKind
        MEAN keeps the unit of the input, VARIANCE has that unit squared, and DIFFERENCE (a half difference) is
        centered on 0.
    offset : int
        Zero-based index of the first sample of the input that is used.
    position : int
        Zero-based breadth-first position in the tree of `hierarchical`.

    """

    series: Series
    scale: int = 1
    kind: SeriesKind = SeriesKind.MEAN
    offset: int = 0
    position: int = 0


@dataclass(frozen=True, slots=True)
class FittedStatistic(Generic[S]):
    """A statistic calibrated on one original series, so that its data-dependent settings are fixed.

    Attributes
    ----------
    compute : callable
        Takes a `DerivedSeries` and returns the value of the statistic for it. It raises ValueError if the settings
        have no meaning for the kind of that series.
    min_length : int
        Length of the shortest series that `compute` accepts.
    pool : callable or None
        Combines a list of values of the statistic into one, or None if there is no usual way to do it.
    check_kind : callable or None
        Takes the kind of a derived series and raises ValueError if the settings do not fit that kind. Multiscale
        procedures call it even for a series that is too short to compute.
    location_invariant : bool
        Whether adding a constant to the series leaves the value unchanged. Multiscale procedures then subtract a
        common offset from integers above 2**53 before they coarse-grain, because float64 rounds the means of such
        integers.

    """

    compute: Callable[[DerivedSeries], S]
    min_length: int = 1
    pool: Callable[[Sequence[S]], S] | None = None
    check_kind: Callable[[SeriesKind], None] | None = field(default=None, kw_only=True)
    location_invariant: bool = field(default=False, kw_only=True)


class Statistic(Protocol[S]):
    """Anything with a `fit` method that returns a `FittedStatistic`."""

    def fit(self, original: Series, /) -> FittedStatistic[S]:
        """Calibrate on the original series, and return the statistic for that series and those derived from it."""
        ...


def fit_statistic(statistic: Statistic[S] | Callable[[Series], S], x: Series) -> FittedStatistic[S]:
    """Fit a statistic on a series. A plain function is wrapped so that it gets a writable copy of each series."""
    _check_statistic(statistic)
    fit = getattr(statistic, "fit", None)
    if callable(fit):
        return cast("FittedStatistic[S]", fit(x))
    return FittedStatistic(lambda derived: cast("Callable[[Series], S]", statistic)(derived.series.copy()))


def _check_statistic(statistic: object) -> None:
    # a class with `fit` is a statistic only once it is called with its settings; another class is a function
    has_fit = callable(getattr(statistic, "fit", None))
    if (isinstance(statistic, type) and has_fit) or not (callable(statistic) or has_fit):
        raise TypeError("statistic must be a function of a series or an object with a fit method.")


@overload
def compute_statistic(time_series: ArrayLike, statistic: Statistic[S]) -> S: ...
@overload
def compute_statistic(time_series: ArrayLike, statistic: Callable[[Series], S]) -> S: ...
def compute_statistic(time_series: ArrayLike, statistic: Statistic[S] | Callable[[Series], S]) -> S:
    """Return the value of a statistic for one series.

    A statistic with a `fit` method is calibrated on the series first. A plain function gets a writable copy of the
    validated series.

    Examples
    --------
    >>> from pyentrp import OrdinalPatterns
    >>> compute_statistic([4, 7, 9, 10, 6, 11, 3], OrdinalPatterns(order=2)).counts
    array([4, 2])

    """
    x = read_only_view(validate_series(time_series, keep_integer=True))
    fitted = fit_statistic(statistic, x)
    check_length(x, fitted.min_length)
    return fitted.compute(DerivedSeries(x))


def _comparable(part: object) -> object:
    """Return what a statistic or a functional is compared and hashed by.

    A `partial` equals only itself, so its function and arguments stand for it, unless an argument, such as an array,
    cannot be hashed.

    """
    if not isinstance(part, partial):
        return part
    call = cast("partial[Any]", part)
    key = (call.func, call.args, tuple(sorted(call.keywords.items())))
    try:
        hash(key)
    except TypeError:
        return call
    return key


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Measure(Generic[S, R]):
    """A statistic and the functional that turns its value into a number.

    Call a measure with a series, or pass it to a multiscale procedure. A measure holds no data of a series, so one
    measure serves any number of series. In `Measure[S, R]`, `S` is the type of the value of the statistic and `R` is
    the type of the result for one series.

    Two measures are equal if their statistics and functionals are. A `partial` is compared by its function and
    arguments. Any other function is equal only to itself, so two lambdas with the same code are unequal.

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
        _check_statistic(statistic)
        if isinstance(functional, Mapping):
            functional = dict(cast("Mapping[str, Callable[[S], SupportsFloat]]", functional))
            if not functional or not all(isinstance(name, str) and callable(f) for name, f in functional.items()):
                raise TypeError("functional must map at least one name to a function of the value of the statistic.")
        elif not callable(functional):
            raise TypeError("functional must be a function of the value of the statistic, or a dict of such functions.")
        settle(self, statistic=statistic, functional=functional)

    def __eq__(self, other: object) -> bool:
        """Return True if `other` is a measure of the same statistic and functional."""
        if not isinstance(other, Measure):
            return NotImplemented
        return self._parts() == cast("Measure[Any, Any]", other)._parts()

    def __hash__(self) -> int:
        """Hash the parts that are compared."""
        return hash(self._parts())

    def _parts(self) -> tuple[object, object]:
        named = self._named_functionals()
        if named is None:
            return _comparable(self.statistic), _comparable(self.functional)
        # names are unique, so sorting never compares two functions
        return _comparable(self.statistic), tuple(sorted((name, _comparable(f)) for name, f in named.items()))

    @property
    def names(self) -> tuple[str, ...] | None:
        """The names of the results, or None if the result is one number."""
        named = self._named_functionals()
        return None if named is None else tuple(named)

    def _named_functionals(self) -> Mapping[str, Callable[[S], SupportsFloat]] | None:
        """Return the functions by name, or None if the functional is one function."""
        functional: object = self.functional
        if isinstance(functional, Mapping):
            return cast("Mapping[str, Callable[[S], SupportsFloat]]", functional)
        return None

    def value(self, statistic: S) -> R:
        """Apply the functional to a value of the statistic that was computed before."""
        named = self._named_functionals()
        if named is not None:
            return cast("R", {name: as_scalar(function(statistic)) for name, function in named.items()})
        return cast("R", as_scalar(cast("Callable[[S], SupportsFloat]", self.functional)(statistic)))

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

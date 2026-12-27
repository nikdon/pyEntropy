"""How close two templates must be to match: tolerance settings and their calibration.

`StandardDeviationTolerance` is a tolerance in units of the standard deviation. A statistic of matches checks its
setting with `check_tolerance` and calibrates it on the original series with `fit_matching`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence  # noqa: TC003 - runtime annotation
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import SupportsFloat, TypeVar

from pyentrp._common.signal import as_float_without_integer_offset, mean_and_std
from pyentrp._common.validation import FloatArray, Series, settle
from pyentrp.measure import DerivedSeries, FittedStatistic, SeriesKind

S = TypeVar("S")


class ToleranceReference(StrEnum):
    """Which series `StandardDeviationTolerance` takes the standard deviation of.

    - ORIGINAL: the original series, for every series that a multiscale procedure derives from it.
    - DERIVED: each derived series itself.
    """

    ORIGINAL = "original"
    DERIVED = "derived"

    __repr__ = Enum.__str__


@dataclass(frozen=True, slots=True, init=False)
class StandardDeviationTolerance:
    """A tolerance that is a positive multiple of the population standard deviation.

    A constant series has a tolerance of 1.0 under either reference.

    Attributes
    ----------
    factor : float, default=0.2
        The multiple of the standard deviation, positive and finite.
    reference : ToleranceReference, default=ToleranceReference.ORIGINAL
        ORIGINAL takes the standard deviation of the original series once. DERIVED takes it of each series derived
        from it.

    """

    factor: float
    reference: ToleranceReference

    def __init__(
        self, factor: SupportsFloat = 0.2, *, reference: ToleranceReference = ToleranceReference.ORIGINAL
    ) -> None:
        factor = float(factor)
        if not (factor > 0 and math.isfinite(factor)):
            raise ValueError("factor must be a positive finite number.")
        reference = ToleranceReference(reference)
        settle(self, factor=factor, reference=reference)

    def _radius(self, x: FloatArray) -> float:
        """Return factor * std(x), or 1.0 if x is constant or empty.

        A zero tolerance would match nothing under the strict `<` test, and every positive one gives the same match
        counts for a constant series, because all differences are 0. Such a series is recognized by its range,
        because its std may be a tiny nonzero number. An empty series has no std. It gets the same placeholder and is
        rejected by its length later.

        """
        if x.size == 0:
            return 1.0
        low, high = float(x.min()), float(x.max())
        if low == high:
            return 1.0
        radius = self.factor * mean_and_std(x)[1]
        if radius == 0 or not math.isfinite(radius):
            raise ValueError("The relative tolerance is outside the representable range. Rescale the series or factor.")
        return radius


# An absolute tolerance in the units of the series, or one relative to its standard deviation
Tolerance = SupportsFloat | StandardDeviationTolerance
DEFAULT_TOLERANCE = StandardDeviationTolerance()


def check_tolerance(tolerance: Tolerance) -> float | StandardDeviationTolerance:
    """Validate the tolerance setting of a statistic, and return an absolute tolerance as a float."""
    if isinstance(tolerance, StandardDeviationTolerance):
        return tolerance
    radius = float(tolerance)
    if not radius > 0:  # also rejects NaN
        raise ValueError("tolerance must be greater than 0.")
    return radius


def default_tolerance(tolerance: Tolerance | None) -> Tolerance:
    """Return the setting for the `tolerance` argument of a named function, where None means the default."""
    return DEFAULT_TOLERANCE if tolerance is None else tolerance


def pooled_tolerance(a: float, b: float) -> float:
    """Return the tolerance that two pooled values share, or NaN if they used different ones."""
    return a if a == b else math.nan


def _radius_rule(tolerance: float | StandardDeviationTolerance, original: Series) -> Callable[[FloatArray], float]:
    """Return the function that gives the tolerance r for a series derived from `original`."""
    match tolerance:
        case StandardDeviationTolerance():
            match tolerance.reference:
                case ToleranceReference.DERIVED:
                    return tolerance._radius
                case ToleranceReference.ORIGINAL:
                    radius = tolerance._radius(as_float_without_integer_offset(original))
        case _:
            radius = tolerance
    return lambda _: radius


def fit_matching(
    original: Series,
    tolerance: float | StandardDeviationTolerance,
    compute: Callable[[FloatArray, float], S],
    *,
    min_length: int,
    pool: Callable[[Sequence[S]], S] | None = None,
) -> FittedStatistic[S]:
    """Calibrate a statistic of template matches on the original series.

    `compute` receives a derived series as floats, so that differences of integers do not wrap around, and the
    tolerance r to match it with.

    """
    radius_of = _radius_rule(tolerance, original)
    relative_to_original = (
        isinstance(tolerance, StandardDeviationTolerance) and tolerance.reference == ToleranceReference.ORIGINAL
    )

    def check_kind(kind: SeriesKind) -> None:
        # A variance has the squared unit of the series, so a tolerance from the series itself has no meaning.
        if kind == SeriesKind.VARIANCE and relative_to_original:
            raise ValueError(
                "Variance scaling requires an absolute tolerance, or a StandardDeviationTolerance with "
                "reference=ToleranceReference.DERIVED."
            )

    def compute_derived(derived: DerivedSeries) -> S:
        check_kind(derived.kind)
        x = as_float_without_integer_offset(derived.series)
        return compute(x, radius_of(x))

    return FittedStatistic(compute_derived, min_length, pool, check_kind=check_kind, location_invariant=True)

"""How close two templates must be to match: tolerance settings and their calibration.

`StandardDeviationTolerance` is a tolerance in units of the standard deviation. A statistic of matches checks its
setting with `check_tolerance` and calibrates it on the original series with `fit_matching`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence  # noqa: TC003 - runtime annotation
from dataclasses import dataclass
from typing import Literal, SupportsFloat, TypeVar, get_args

import numpy as np

from pyentrp._common.signal import as_float_without_integer_offset
from pyentrp._common.validation import FloatArray, Series, check_choice, settle
from pyentrp.measure import DerivedSeries, FittedStatistic, Kind

S = TypeVar("S")

ToleranceReference = Literal["original", "derived"]


@dataclass(frozen=True, slots=True, init=False)
class StandardDeviationTolerance:
    """A tolerance that is a positive multiple of the population standard deviation.

    A constant series has a tolerance of 1.0 under either reference.

    Attributes
    ----------
    factor : float, default=0.2
        The multiple of the standard deviation, positive and finite.
    reference : {"original", "derived"}, default="original"
        Take the standard deviation of the original series once, or of each series derived from it.

    """

    factor: float
    reference: ToleranceReference

    def __init__(self, factor: SupportsFloat = 0.2, reference: ToleranceReference = "original") -> None:
        """Check and store the settings, described under Attributes."""
        factor = float(factor)
        if not (factor > 0 and math.isfinite(factor)):
            raise ValueError("factor must be a positive finite number.")
        check_choice("reference", reference, get_args(ToleranceReference))
        settle(self, factor=factor, reference=reference)

    def _radius(self, x: FloatArray) -> float:
        """Return factor * std(x), or 1.0 if x is constant or empty.

        A zero tolerance would match nothing under the strict `<` test, and every positive one gives the same match
        counts for a constant series, because all differences are 0. Such a series is recognized by its range,
        because its std can be a tiny nonzero number. An empty series has no std; it gets the same placeholder and is
        rejected by its length later.

        """
        if x.size == 0:
            return 1.0
        low, high = float(x.min()), float(x.max())
        if low == high:
            return 1.0
        # Squaring deviations can overflow or underflow long before the radius
        # itself does. Scale by an exact power of two only for extreme ranges.
        magnitude = max(abs(low), abs(high))
        if 1e-135 <= magnitude <= 1e140:
            radius = self.factor * float(np.std(x))
        else:
            exponent = math.frexp(magnitude)[1]
            radius = self.factor * math.ldexp(float(np.std(np.ldexp(x, -exponent))), exponent)
        if radius == 0 or not math.isfinite(radius):
            raise ValueError("The relative tolerance is outside the representable range. Rescale the series or factor.")
        return radius


# An absolute tolerance in the units of the series, or one relative to its standard deviation
Tolerance = SupportsFloat | StandardDeviationTolerance
DEFAULT_TOLERANCE = StandardDeviationTolerance()


def check_tolerance(tolerance: Tolerance) -> float | StandardDeviationTolerance:
    """Validate the tolerance setting of a statistic; an absolute tolerance is returned as a float."""
    if isinstance(tolerance, StandardDeviationTolerance):
        return tolerance
    radius = float(tolerance)
    if not radius > 0:  # also rejects NaN
        raise ValueError("tolerance must be greater than 0.")
    return radius


def default_tolerance(tolerance: SupportsFloat | None) -> Tolerance:
    """Return the setting for the `tolerance` argument of a named function, where None means the default."""
    return DEFAULT_TOLERANCE if tolerance is None else tolerance


def pooled_tolerance(a: float, b: float) -> float:
    """Return the tolerance that two pooled values share, or NaN if they used different ones."""
    return a if a == b else math.nan


def _radius_rule(tolerance: float | StandardDeviationTolerance, original: Series) -> Callable[[FloatArray], float]:
    """Return the function that gives the tolerance r for a series derived from `original`."""
    if isinstance(tolerance, StandardDeviationTolerance):
        if tolerance.reference == "derived":
            return tolerance._radius
        radius = tolerance._radius(as_float_without_integer_offset(original))
    else:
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

    `compute` receives a derived series as floats, so that differences of integers cannot wrap around, and the
    tolerance r to match it with.

    """
    radius_of = _radius_rule(tolerance, original)
    relative_to_original = isinstance(tolerance, StandardDeviationTolerance) and tolerance.reference == "original"

    def check_kind(kind: Kind) -> None:
        # A variance has the squared unit of the series, so a tolerance from the series itself has no meaning.
        if kind == "variance" and relative_to_original:
            raise ValueError(
                "Variance scaling requires an absolute tolerance or StandardDeviationTolerance(reference='derived')."
            )

    def compute_derived(derived: DerivedSeries) -> S:
        check_kind(derived.kind)
        x = as_float_without_integer_offset(derived.series)
        return compute(x, radius_of(x))

    return FittedStatistic(compute_derived, min_length, pool, check_kind=check_kind)

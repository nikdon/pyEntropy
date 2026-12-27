"""`Distribution`, a discrete probability distribution.

It holds the counts, weights or probabilities of outcomes. Many statistics of a series return one, such as those of
patterns and spectra. The information measures and estimators of this package take it, and the pooling functions combine
several of them.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable  # noqa: TC003 - runtime annotation
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import TYPE_CHECKING, Any, SupportsIndex, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pyentrp._common.validation import (
    FloatArray,
    IntArray,
    all_uint64,
    check_integer,
    check_unmasked,
    freeze,
    is_integer,
    is_list_or_tuple,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

# Largest number of outcomes (such as order!) held in a dense array: patterns are counted with np.bincount up to here,
# and with np.unique above, and the probability estimators list every outcome only up to here.
BINCOUNT_MAX_PATTERNS = 1_000_000


Outcomes = NDArray[Any]


class DistributionKind(StrEnum):
    """What a distribution was made from.

    - COUNTS: the number of observations of each outcome.
    - WEIGHTS: the weight of each outcome.
    - PROBABILITIES: the probability of each outcome.
    """

    COUNTS = "counts"
    WEIGHTS = "weights"
    PROBABILITIES = "probabilities"

    __repr__ = Enum.__str__


class DistributionStatus(StrEnum):
    """Whether the probabilities of a distribution are defined, and if not, why.

    - OK: the probabilities are defined.
    - EMPTY: there are no observations.
    - ZERO_WEIGHT: there are observations, and all have weight 0.
    """

    OK = "ok"
    EMPTY = "empty"
    ZERO_WEIGHT = "zero_weight"

    __repr__ = Enum.__str__


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Distribution:
    """A discrete distribution: read-only counts, weights or probabilities of outcomes.

    Make one with `from_counts`, `from_weights` or `from_probabilities`. Each takes a 1D vector and, by keyword,
    `outcomes`, `total_outcomes` and `outcome_space`. `outcomes` is a 1D array of unique labels or a 2D array of unique
    rows. Without outcomes, the entries are numbered 0, 1, 2 and so on, and `total_outcomes` is the number of entries.
    With outcomes, an omitted `total_outcomes` means that the size of the outcome space is unknown. `outcome_space`
    names how the outcomes are defined. Pooling distributions with different ones raises ValueError.

    Counts are kept as integers. Weights describe relative frequency and carry no sample count. If the counts or weights
    sum to zero, the probabilities are undefined. `status` then tells whether there were no observations or only
    observations of weight zero.

    Attributes
    ----------
    outcomes : np.ndarray or None
        Labels of the outcomes, or None if they are the integers 0 to the number of entries minus 1.
    total_outcomes : int or None
        Number of possible outcomes, including those with probability 0, or None if it is unknown.
    counts : np.ndarray or None
        Number of observations of each outcome, if the distribution was made from counts.
    weights : np.ndarray or None
        Weight of each outcome, if the distribution was made from weights.
    kind : DistributionKind
        What the distribution was made from: COUNTS, WEIGHTS or PROBABILITIES.
    status : DistributionStatus
        OK if the probabilities are defined. EMPTY if there are no observations, and ZERO_WEIGHT if there are
        observations that all have weight 0.
    observed_outcomes : int
        Number of distinct outcomes observed, including those with weight 0.
    support_size : int
        Number of outcomes with positive probability.
    outcome_space : tuple, str or None
        Definition of the outcomes.

    """

    _probabilities: FloatArray
    outcomes: Outcomes | None
    total_outcomes: int | None
    counts: IntArray | None
    weights: FloatArray | None
    kind: DistributionKind
    status: DistributionStatus
    observed_outcomes: int
    support_size: int
    outcome_space: tuple[object, ...] | str | None

    def __init__(self) -> None:
        """Raise TypeError: use from_counts, from_weights or from_probabilities."""
        raise TypeError("Use Distribution.from_counts, from_weights or from_probabilities.")

    def __reduce__(self) -> tuple[Callable[..., Distribution], tuple[object, ...]]:
        """Pickle the counts, weights or probabilities, and rebuild the distribution from them."""
        # rebuild from the counts or weights, because unpickled arrays would be writable
        given = self.counts if self.counts is not None else self.weights
        values = self._probabilities if given is None else given
        args = (values, self.kind, self.outcomes, self.total_outcomes, self.observed_outcomes, self.outcome_space)
        return Distribution._from_owned, args

    @property
    def probabilities(self) -> FloatArray:
        """Probability of each outcome. Raise ValueError if the counts or weights are all zero or missing."""
        if self.status != DistributionStatus.OK:
            raise ValueError(f"Probabilities are undefined for a distribution with status {self.status.value!r}.")
        return self._probabilities

    @classmethod
    def from_counts(
        cls,
        counts: ArrayLike,
        *,
        outcomes: ArrayLike | None = None,
        total_outcomes: SupportsIndex | None = None,
        outcome_space: tuple[object, ...] | str | None = None,
    ) -> Distribution:
        """Construct from nonnegative integer counts of observations."""
        check_unmasked(counts, "Counts, weights and probabilities")
        values = np.array(counts, copy=True)
        if is_list_or_tuple(counts) and values.ndim == 1:
            if values.size == 0:
                values = values.astype(np.int64)
            elif values.dtype.kind not in "iu" and all_uint64(cast("Sequence[object]", counts)):
                values = np.asarray(counts, dtype=np.uint64)
        if values.dtype.kind not in "iu":
            raise TypeError("counts must be integers.")
        return cls._validated(values, DistributionKind.COUNTS, outcomes, total_outcomes, outcome_space)

    @classmethod
    def from_weights(
        cls,
        weights: ArrayLike,
        *,
        outcomes: ArrayLike | None = None,
        total_outcomes: SupportsIndex | None = None,
        outcome_space: tuple[object, ...] | str | None = None,
    ) -> Distribution:
        """Construct from finite nonnegative relative weights."""
        return cls._validated(_real_array(weights), DistributionKind.WEIGHTS, outcomes, total_outcomes, outcome_space)

    @classmethod
    def from_probabilities(
        cls,
        probabilities: ArrayLike,
        *,
        outcomes: ArrayLike | None = None,
        total_outcomes: SupportsIndex | None = None,
        outcome_space: tuple[object, ...] | str | None = None,
    ) -> Distribution:
        """Construct from finite nonnegative probabilities summing to one.

        The sum may differ from one by 1e-12. For float16 and float32 input it may differ by the number of
        probabilities times the machine epsilon of the type, at most by the square root of that epsilon. The
        probabilities are then normalized in float64.
        """
        given = np.asarray(probabilities)
        sum_tolerance = 1e-12
        if given.dtype.kind == "f" and given.dtype.itemsize < np.dtype(float).itemsize:
            # rounding or normalizing n probabilities in this precision shifts their sum by at most about n epsilons
            epsilon = float(np.finfo(given.dtype).eps)
            sum_tolerance = max(sum_tolerance, min(given.size * epsilon, math.sqrt(epsilon)))
        return cls._validated(
            _real_array(probabilities),
            DistributionKind.PROBABILITIES,
            outcomes,
            total_outcomes,
            outcome_space,
            sum_tolerance=sum_tolerance,
        )

    @classmethod
    def _validated(
        cls,
        values: IntArray | FloatArray,
        kind: DistributionKind,
        outcomes: ArrayLike | None,
        total_outcomes: SupportsIndex | None,
        outcome_space: tuple[object, ...] | str | None,
        *,
        sum_tolerance: float = 1e-12,
    ) -> Distribution:
        if values.ndim != 1 or np.any(values < 0) or not np.isfinite(values).all():
            raise ValueError(f"{kind} must be a 1D array of finite nonnegative values.")
        if outcome_space is not None:
            hash(outcome_space)  # a definition given by the caller must not change later, as a list could
        labels = None if outcomes is None else _outcome_array(outcomes)
        size = None if total_outcomes is None else check_integer("total_outcomes", total_outcomes, len(values))
        if labels is None:
            if size is not None and size != len(values):
                raise ValueError("Sparse distributions require explicit outcomes.")
            size = len(values)
        else:
            if labels.ndim not in (1, 2) or len(labels) != len(values) or (labels.ndim == 2 and labels.shape[1] == 0):
                raise ValueError("outcomes must be a 1D or 2D array with one label per value.")
            if labels.dtype.kind not in "biufUS":
                raise TypeError("outcomes must be numeric or text labels.")
            if labels.dtype.kind == "f" and not np.isfinite(labels).all():
                raise ValueError("outcomes must be finite.")
            strictly_increasing = labels.ndim == 1 and np.all(labels[1:] > labels[:-1])
            if not strictly_increasing and len(np.unique(labels, axis=0 if labels.ndim == 2 else None)) != len(labels):
                raise ValueError("outcomes must be unique.")
        if kind == DistributionKind.PROBABILITIES:
            total = float(values.sum())
            if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=sum_tolerance):
                raise ValueError("Probabilities must sum to one.")
            if total != 1.0:
                values = values / total
        # Each explicitly supplied weight identifies an encountered outcome,
        # even when it is zero. Dense pattern extraction supplies its own count.
        observed = len(values) if kind == DistributionKind.WEIGHTS else operator.index(np.count_nonzero(values))
        return cls._from_owned(values, kind, labels, size, observed, outcome_space)

    @classmethod
    def _from_owned(
        cls,
        values: IntArray | FloatArray,
        kind: DistributionKind,
        outcomes: Outcomes | None,
        total_outcomes: int | None,
        observed_outcomes: int,
        outcome_space: tuple[object, ...] | str | None,
    ) -> Distribution:
        result = object.__new__(cls)
        match kind:
            case DistributionKind.PROBABILITIES:
                probabilities = values.astype(float, copy=False)
            case DistributionKind.COUNTS:
                # Sum integer counts in float to avoid integer overflow.
                probabilities = _normalized(values, float(values.sum(dtype=float)))
            case DistributionKind.WEIGHTS:
                # very large weights may have a sum that does not fit in a float
                with np.errstate(over="ignore"):
                    total = float(values.sum(dtype=float))
                probabilities = _normalized(values, total)
        values_view = freeze(values)
        probabilities = freeze(probabilities)
        if outcomes is not None:
            outcomes = freeze(outcomes)
        support_size = operator.index(np.count_nonzero(probabilities))
        match support_size, observed_outcomes:
            case 0, 0:
                status = DistributionStatus.EMPTY
            case 0, _:
                status = DistributionStatus.ZERO_WEIGHT
            case _:
                status = DistributionStatus.OK
        # not `settle`: this runs for every distribution, and the direct calls are measurably faster
        object.__setattr__(result, "_probabilities", probabilities)
        object.__setattr__(result, "outcomes", outcomes)
        object.__setattr__(result, "total_outcomes", total_outcomes)
        object.__setattr__(result, "counts", values_view if kind == DistributionKind.COUNTS else None)
        object.__setattr__(result, "weights", values_view if kind == DistributionKind.WEIGHTS else None)
        object.__setattr__(result, "kind", kind)
        object.__setattr__(result, "status", status)
        object.__setattr__(result, "observed_outcomes", observed_outcomes)
        object.__setattr__(result, "support_size", support_size)
        object.__setattr__(result, "outcome_space", outcome_space)
        return result


def _normalized(values: IntArray | FloatArray, total: float) -> FloatArray:
    """Return the values divided by their sum `total`, or zeros if the sum is 0."""
    if math.isinf(total):
        # scale by the largest value first, so that the sum fits
        scaled = values / values.max()
        return scaled / scaled.sum()
    return values / total if total else np.zeros(len(values))


def _outcome_array(outcomes: ArrayLike) -> Outcomes:
    result = np.array(outcomes, copy=True)
    if not isinstance(outcomes, np.ndarray) and result.dtype.kind == "f":
        original = np.asarray(outcomes, dtype=object)
        if all_uint64(original.flat):
            result = np.asarray(outcomes, dtype=np.uint64)
        elif any(is_integer(value) and int(float(value)) != value for value in original.flat):
            raise ValueError("Outcome labels must share a dtype that preserves their exact values.")
    return result


def _real_array(values: ArrayLike) -> FloatArray:
    check_unmasked(values, "Counts, weights and probabilities")
    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        raise TypeError("Weights and probabilities must be real numbers.")
    return array.astype(float, copy=True)

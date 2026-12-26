"""Combine the distributions of several series into one.

`mean_distribution` averages probabilities, and `pooled_counts` adds observation counts. Both take a list of
distributions with the same outcomes.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence  # noqa: TC003 - runtime annotation
from typing import Any

import numpy as np
from numpy.typing import NDArray  # noqa: TC002 - runtime annotation

from pyentrp._common.validation import IntArray  # noqa: TC001 - runtime annotation
from pyentrp.distributions.distribution import Distribution, DistributionKind, DistributionStatus, Outcomes


def _shared_definition(distribution: Distribution) -> tuple[object, ...]:
    """Return what two distributions must share so that equal labels mean equal outcomes."""
    outcomes = distribution.outcomes
    width = 0 if outcomes is None or outcomes.ndim == 1 else outcomes.shape[1]
    labels = "numeric" if outcomes is None or outcomes.dtype.kind in "biuf" else outcomes.dtype.kind
    return distribution.total_outcomes, distribution.outcome_space, width, labels


def _check_poolable(parts: Sequence[Distribution]) -> None:
    if not parts:
        raise ValueError("Pooling needs at least one distribution.")
    if any(part.outcome_space is None for part in parts):
        raise ValueError(
            "Only distributions with an outcome_space can be pooled: outcome_space= names the definition of the "
            "outcomes, including fitted settings such as thresholds."
        )
    # compared, not hashed: an outcome_space may name a function of the caller that has no hash
    definition = _shared_definition(parts[0])
    if any(_shared_definition(part) != definition for part in parts[1:]):
        raise ValueError("Cannot pool distributions with incompatible total_outcomes, outcomes or outcome_space.")


def _join_outcomes(outcomes: list[Outcomes]) -> Outcomes:
    """Concatenate outcome labels without rounding integers, as NumPy does if it mixes them with other numbers."""
    outcomes = [k for k in outcomes if len(k)] or outcomes[:1]
    joined = np.concatenate(outcomes)
    integers = [k for k in outcomes if k.dtype.kind in "iu"]
    if joined.dtype.kind != "f" or not integers:
        return joined
    inexact = ValueError("The outcomes do not share a type that preserves their exact values.")
    if len(integers) < len(outcomes):
        if any(k.min() < -(2**53) or k.max() > 2**53 for k in integers):
            raise inexact
        return joined
    # signed and uint64 labels: one of the two integer types may hold them all
    if all(k.min() >= 0 for k in outcomes):
        return np.concatenate([k.astype(np.uint64) for k in outcomes])
    if any(k.max() > np.iinfo(np.int64).max for k in outcomes):
        raise inexact
    return np.concatenate([k.astype(np.int64) for k in outcomes])


def _sum_at(index: IntArray, values: NDArray[Any], size: int) -> NDArray[Any]:
    if values.dtype.kind == "f":
        return np.bincount(index, weights=values, minlength=size).astype(values.dtype, copy=False)
    totals = np.zeros(size, dtype=values.dtype)
    np.add.at(totals, index, values)  # np.bincount would round large integers to float
    return totals


def _sum_by_outcome(
    parts: Sequence[Distribution], values_by_part: list[NDArray[Any]]
) -> tuple[Outcomes | None, NDArray[Any]]:
    """Add the values of equal outcomes. The arrays of `values_by_part` must have one dtype.

    The result is dense if any part is dense, because an array over the whole outcome space then exists already.
    """
    dtype = values_by_part[0].dtype
    dense = [m for part, m in zip(parts, values_by_part, strict=True) if part.outcomes is None]
    if len(dense) == len(parts):
        return None, np.sum(dense, axis=0, dtype=dtype)
    outcomes = _join_outcomes([part.outcomes for part in parts if part.outcomes is not None])
    values = np.concatenate([m for part, m in zip(parts, values_by_part, strict=True) if part.outcomes is not None])
    size = parts[0].total_outcomes
    if dense:
        n_outcomes = len(dense[0])  # a dense array has one entry for each outcome, and all parts share the number
        if len(outcomes) and (
            outcomes.ndim != 1 or outcomes.dtype.kind not in "iu" or outcomes.min() < 0 or outcomes.max() >= n_outcomes
        ):
            raise ValueError("The labels of the sparse outcomes do not match the dense integer outcomes.")
        return None, _sum_at(outcomes.astype(np.intp), values, n_outcomes) + np.sum(dense, axis=0, dtype=dtype)
    outcomes, index = np.unique(outcomes, axis=0 if outcomes.ndim == 2 else None, return_inverse=True)
    if size is not None and len(outcomes) > size:
        raise ValueError("The combined outcomes exceed the declared total_outcomes.")
    return outcomes, _sum_at(index.ravel(), values, len(outcomes))


def mean_distribution(parts: Sequence[Distribution]) -> Distribution:
    """Average the probabilities of distributions with the same outcomes.

    Each distribution with defined probabilities has the same weight. Empty and zero-weight distributions are left out.
    The result has no counts or weights, also if only one distribution was pooled.

    Raises
    ------
    ValueError
        If there is no distribution, one has no `outcome_space`, or their outcomes are not compatible.

    """
    _check_poolable(parts)
    first = parts[0]
    if len(parts) == 1:
        # the same probabilities bit for bit, but no counts or weights, as for any other pool
        return Distribution._from_owned(
            first._probabilities,
            DistributionKind.PROBABILITIES,
            first.outcomes,
            first.total_outcomes,
            first.observed_outcomes,
            first.outcome_space,
        )
    defined = tuple(part for part in parts if part.status == DistributionStatus.OK)
    pool = defined or parts
    outcomes, p = _sum_by_outcome(pool, [part._probabilities for part in pool])
    if len(defined) > 1:
        np.divide(p, len(defined), out=p)
    observed = operator.index(np.count_nonzero(p)) if defined else max(part.observed_outcomes for part in parts)
    return Distribution._from_owned(
        p, DistributionKind.PROBABILITIES, outcomes, first.total_outcomes, observed, first.outcome_space
    )


def pooled_counts(parts: Sequence[Distribution]) -> Distribution:
    """Add the observation counts of distributions with the same outcomes.

    Unlike `mean_distribution`, it gives a distribution with more observations more influence.

    Raises
    ------
    ValueError
        As in `mean_distribution`, if a distribution has no counts, or if the total does not fit in 64 bits.

    """
    _check_poolable(parts)
    counts = [part.counts for part in parts if part.counts is not None]
    if len(counts) < len(parts):
        raise ValueError("pooled_counts requires observation counts; weights and probabilities have none.")
    total = sum(float(c.sum(dtype=float)) for c in counts)
    if total >= 2.0**64:
        raise ValueError("The total count does not fit in a 64-bit integer.")
    dtype = np.int64 if total < 2.0**63 else np.uint64
    outcomes, sums = _sum_by_outcome(parts, [c.astype(dtype) for c in counts])
    observed = operator.index(np.count_nonzero(sums))
    return Distribution._from_owned(
        sums, DistributionKind.COUNTS, outcomes, parts[0].total_outcomes, observed, parts[0].outcome_space
    )

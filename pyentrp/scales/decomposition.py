"""Turn a series into derived series: coarse-grained blocks, their offsets and the nodes of a hierarchical tree.

`coarse_grain` summarizes blocks of one series. `scale_grid` and `tree_grid` return a `Grid`. For a given series, a
grid lists one cell for each value of a procedure, and a cell holds the derived series for that value.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence  # noqa: TC003 - runtime annotation
from dataclasses import dataclass, replace
from enum import Enum, StrEnum
from functools import partial
from typing import Literal, SupportsIndex

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - resolve annotations at runtime

from pyentrp._common.batch import read_only_view
from pyentrp._common.signal import as_float_without_integer_offset, integer_offset
from pyentrp._common.validation import FloatArray, Series, check_integer, validate_series
from pyentrp.measure import DerivedSeries, SeriesKind
from pyentrp.scales.result import MultiscaleStatus


class CoarseGraining(StrEnum):
    """How a multiscale procedure summarizes each block of samples.

    - MEAN: the mean of the block.
    - VARIANCE: the unbiased variance of the block.
    """

    MEAN = "mean"
    VARIANCE = "variance"

    __repr__ = Enum.__str__


# the tree has 2**depth - 1 nodes, about a million at this depth
MAX_TREE_DEPTH = 20


def coarse_grain(
    time_series: ArrayLike, *, scale: SupportsIndex, method: CoarseGraining = CoarseGraining.MEAN
) -> FloatArray:
    """Summarize consecutive non-overlapping blocks of `scale` samples.

    Parameters
    ----------
    time_series : array_like
        1D series of finite values.
    scale : int
        Length of the blocks, at least 1, and at least 2 for the variance. An incomplete last block is dropped.
    method : CoarseGraining, default=CoarseGraining.MEAN
        MEAN gives the mean of each block, and VARIANCE its unbiased variance.

    Returns
    -------
    np.ndarray
        A new float array with one value per block.

    Raises
    ------
    TypeError
        If scale is not an integer.
    ValueError
        If scale is too small, method is unknown, time_series is not 1D or contains non-finite values, or the variances
        are too large or too small for float64.

    Examples
    --------
    >>> coarse_grain([1, 3, 5, 7, 9], scale=2)
    array([2., 6.])
    >>> coarse_grain([1, 3, 5, 7, 9], scale=2, method=CoarseGraining.VARIANCE)
    array([2., 2.])

    """
    x = validate_series(time_series, keep_integer=True)
    method = CoarseGraining(method)
    scale = check_integer("scale", scale, 2 if method == CoarseGraining.VARIANCE else 1)
    return np.array(_coarse(x, scale, method), dtype=np.float64)


def _coarse(x: Series, scale: int, method: CoarseGraining) -> Series:
    """Summarize the blocks of a validated series. The mean at scale 1 is `x` itself, so integers stay exact."""
    if scale == 1 and method == CoarseGraining.MEAN:
        return x
    b = len(x) // scale
    blocks = x[: b * scale].reshape(b, scale)
    with np.errstate(over="ignore", invalid="ignore"):
        match method:
            case CoarseGraining.MEAN:
                result = np.mean(blocks, axis=1)
            case CoarseGraining.VARIANCE:
                result = _block_variances(as_float_without_integer_offset(blocks))
    # A reduction can overflow even if the result fits. Recompute only those
    # blocks in binary-scaled units and restore the original units afterward.
    retry = ~np.isfinite(result)
    if np.any(retry):
        rows = blocks[retry].astype(float, copy=False)
        _, exponents = np.frexp(np.max(np.abs(rows), axis=1))
        rows = np.ldexp(rows, -exponents[:, None])
        match method:
            case CoarseGraining.MEAN:
                means = np.clip(np.mean(rows, axis=1), rows.min(axis=1), rows.max(axis=1))
                result[retry] = np.ldexp(means, exponents)
            case CoarseGraining.VARIANCE:
                rows -= rows[:, :1]
                with np.errstate(over="ignore"):  # a variance that does not fit raises below
                    result[retry] = np.ldexp(np.var(rows, axis=1, ddof=1), 2 * exponents)
    if method == CoarseGraining.VARIANCE:
        # variances that are all 0 although samples differ come from squares too small to hold, not from the series
        too_small = np.max(result, initial=0.0) < np.finfo(float).tiny and np.any(blocks != blocks[:, :1])
        if too_small or not np.all(np.isfinite(result)):
            raise ValueError("The block variances are too large or too small for float64. Rescale time_series.")
    return result


def _block_variances(blocks: FloatArray) -> FloatArray:
    """Return the unbiased variance of each row. Rows of whole numbers with equal variance give equal floats."""
    size = blocks.shape[1]
    # The rounded mean of a constant block would leave a spurious variance; differences are exactly 0.
    differences = blocks - blocks[:, :1]
    # np.var rounds by the order of the samples. For small whole numbers, the numerator below is exact, so that only the
    # division rounds.
    whole = np.all(differences == np.trunc(differences))
    if whole and size * np.max(np.abs(differences), initial=0.0) < 2**26:
        total = np.sum(differences, axis=1)
        return (size * np.sum(differences**2, axis=1) - total**2) / (size * (size - 1))
    return np.var(differences, axis=1, ddof=1)


def _half_sum(a: FloatArray, b: FloatArray) -> FloatArray:
    """Average pairs without losing subnormal inputs or overflowing the intermediate sum."""
    with np.errstate(over="ignore"):
        result = (a + b) / 2.0
    overflow = np.isinf(result)
    if np.any(overflow):
        result[overflow] = a[overflow] / 2.0 + b[overflow] / 2.0
    return result


@dataclass(frozen=True, slots=True)
class Cell:
    """The derived series behind one value of the result, or the reason why there are none."""

    number: int  # the scale or level, as named in warnings
    n_samples: int = 0
    series: Iterable[DerivedSeries] = ()
    missing: MultiscaleStatus | None = None


@dataclass(frozen=True, slots=True)
class Grid:
    """The coordinates of a procedure, and the function that lists the cells of a series at them."""

    coordinates: tuple[int, ...]
    unit: Literal["scale", "level"]
    kinds: tuple[SeriesKind, ...]
    cells: Callable[[Series, int], Iterator[Cell]]  # takes the series and the shortest length that can be computed on


def _check_scales(scales: Sequence[SupportsIndex]) -> tuple[int, ...]:
    if isinstance(scales, (set, frozenset, dict)) or not np.iterable(scales):
        raise TypeError("scales must be an ordered sequence of positive integers.")
    grid = tuple(check_integer("scale", value, 1) for value in scales)
    if not grid:
        raise ValueError("scales must be nonempty.")
    if len(grid) != len(set(grid)):
        raise ValueError("scales must not contain duplicates.")
    return grid


# Which offsets of a coarse-graining a procedure uses: only offset 0, all of them, or those that leave enough samples
_Offsets = Literal["first", "all", "long_enough"]


def scale_grid(scales: Sequence[SupportsIndex], method: CoarseGraining, offsets: _Offsets) -> Grid:
    """Return the grid of the coarse-grained series at each scale, with the wanted offsets."""
    method = CoarseGraining(method)
    grid = _check_scales(scales)
    kinds = () if method == CoarseGraining.VARIANCE and grid == (1,) else (SeriesKind(method),)
    return Grid(grid, "scale", kinds, partial(_scale_cells, grid, method, offsets))


def _scale_cells(
    grid: tuple[int, ...], method: CoarseGraining, offsets: _Offsets, x: Series, min_length: int
) -> Iterator[Cell]:
    for scale in grid:
        if method == CoarseGraining.VARIANCE and scale == 1:
            yield Cell(scale, missing=MultiscaleStatus.UNDEFINED_VARIANCE)
            continue
        # the offsets to use, and the number of them that a scale needs
        match offsets:
            case "first":
                wanted, required = 1, 1
            case "all":
                wanted, required = scale, scale
            case "long_enough":
                wanted, required = scale, 1
        # Offset j leaves (len(x) - j) // scale samples, so the largest offsets are the first to become too short.
        usable = min(wanted, len(x) - scale * min_length + 1)
        n_samples = len(x) // scale
        if usable >= required:
            yield Cell(scale, n_samples, _offset_series(x, scale, method, usable))
        else:
            yield Cell(scale, n_samples, missing=MultiscaleStatus.TOO_SHORT)


def _offset_series(x: Series, scale: int, method: CoarseGraining, offsets: int) -> Iterator[DerivedSeries]:
    for offset in range(offsets):
        series = read_only_view(_coarse(x[offset:], scale, method))
        yield DerivedSeries(series, scale, SeriesKind(method), offset=offset)


def tree_grid(depth: SupportsIndex) -> Grid:
    """Return the grid of the nodes of the hierarchical tree with `depth` levels."""
    levels = check_integer("depth", depth, 1, MAX_TREE_DEPTH)
    kinds = (SeriesKind.MEAN, SeriesKind.DIFFERENCE) if levels > 1 else (SeriesKind.MEAN,)
    return Grid(tuple(range((1 << levels) - 1)), "level", kinds, partial(_tree_cells, levels))


def _tree_cells(depth: int, x: Series, min_length: int) -> Iterator[Cell]:
    """Yield the nodes of the tree in breadth-first order, for the longest prefix whose length is a power of two."""
    size = 1 << (len(x).bit_length() - 1) if len(x) else 0
    root = x[:size]
    # Half differences of large integers are lost if the integers are rounded first. The tree is built without
    # their offset, which is added back to the averages, the only nodes that keep the level of the series.
    offset = integer_offset(root)
    nodes = [DerivedSeries(read_only_view(root - offset) if offset else root)]
    for level in range(1, depth + 1):
        n_samples = size >> (level - 1)
        if n_samples < min_length:
            yield from (Cell(level, n_samples, missing=MultiscaleStatus.TOO_SHORT) for _ in range(1 << (level - 1)))
            continue
        if level > 1:
            nodes = [child for parent in nodes for child in _children(parent)]
        yield from (Cell(level, n_samples, (_restore_level(node, offset),)) for node in nodes)


def _restore_level(node: DerivedSeries, offset: int) -> DerivedSeries:
    if not offset or node.kind != SeriesKind.MEAN:
        return node
    return replace(node, series=read_only_view(node.series + offset))


def _children(parent: DerivedSeries) -> tuple[DerivedSeries, DerivedSeries]:
    x = np.asarray(parent.series, dtype=float)
    even, odd = x[0::2], x[1::2]
    scale, position = 2 * parent.scale, 2 * parent.position + 1
    return (
        DerivedSeries(read_only_view(_half_sum(even, odd)), scale, parent.kind, position=position),
        DerivedSeries(read_only_view(_half_sum(even, -odd)), scale, SeriesKind.DIFFERENCE, position=position + 1),
    )

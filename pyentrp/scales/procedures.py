"""Evaluate any measure on scale grids and hierarchical decompositions.

The procedures are `multiscale`, `composite_multiscale`, `refined_composite_multiscale` and `hierarchical`.

All four work the same way. A grid from `pyentrp.scales.decomposition` lists one cell for each value of the result, and
a cell holds the derived series for that value. One of three functions computes the value of a cell:

- `_of_one` applies the measure to the single derived series.
- `_averaged` applies the measure to the series of each offset and averages the results.
- `_pooled` pools the values of the statistic, then applies the functional.

`_traverse` calls that function for every input series and every cell. Nothing here knows a particular statistic or
measure.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Generic, Literal, SupportsFloat, SupportsIndex, TypeVar, cast, overload

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - resolve annotations at runtime

from pyentrp._common.batch import Features, as_scalar, batch_series, empty_values, read_only_view, store
from pyentrp._common.signal import integer_offset
from pyentrp._common.validation import (
    FloatArray,
    InsufficientDataError,
    IntArray,
    Series,
    check_boolean,
    validate_series,
    warn,
)
from pyentrp.measure import DerivedSeries, FittedStatistic, Measure, Statistic, fit_statistic
from pyentrp.scales.decomposition import CoarseGraining, Grid, scale_grid, tree_grid
from pyentrp.scales.result import MultiscaleResult, MultiscaleStatus

S = TypeVar("S")
R = TypeVar("R", bound=float | dict[str, float])
ScalarFunction = Callable[[Series], SupportsFloat]
_Pool = Callable[[Sequence[S]], S]

# From the derived series of a cell to its value. Each function returns the value of the statistic for a
# MultiscaleResult, and the value of the measure.

_Result = tuple[Any, float | dict[str, float]]


def _of_one(measure: Measure[S, R], fitted: FittedStatistic[S], series: Iterable[DerivedSeries]) -> _Result:
    (derived,) = series
    statistic = fitted.compute(derived)
    return statistic, measure.value(statistic)


def _averaged(measure: Measure[S, R], fitted: FittedStatistic[S], series: Iterable[DerivedSeries]) -> _Result:
    """Apply the functional to every value of the statistic, and average the results."""
    statistics = tuple(map(fitted.compute, series))
    values: list[Any] = [measure.value(statistic) for statistic in statistics]
    if measure.names is None:
        return statistics, _mean(values)
    return statistics, {name: _mean([value[name] for value in values]) for name in measure.names}


def _mean(values: list[float]) -> float:
    # Not sum(): it rounds differently before and after Python 3.12. Dividing first cannot overflow.
    total = 0.0
    for value in values:
        total += value / len(values)
    return total


def _require_pool(fitted: FittedStatistic[S]) -> _Pool[S]:
    """Return the pooling function of a fitted statistic. Raise TypeError if it has none."""
    if fitted.pool is None:
        raise TypeError("The values of this statistic have no usual way to be pooled. Pass a function as pool=.")
    return fitted.pool


@dataclass(frozen=True, slots=True)
class _PoolingStatistic(Generic[S]):
    """A statistic whose fitted form has a pooling function: the given one, or else the usual one of the statistic."""

    statistic: Statistic[S] | Callable[[Series], S]
    pool: _Pool[S] | None

    def fit(self, original: Series) -> FittedStatistic[S]:
        fitted = fit_statistic(self.statistic, original)
        if self.pool is not None:
            return replace(fitted, pool=self.pool)
        pool = _require_pool(fitted)

        def combine(parts: Sequence[S]) -> S:
            return parts[0] if len(parts) == 1 else pool(parts)

        return replace(fitted, pool=combine)


def _pooled(measure: Measure[S, R], fitted: FittedStatistic[S], series: Iterable[DerivedSeries]) -> _Result:
    """Pool the values of the statistic of the series that hold enough data, and apply the functional to the result."""
    pool = _require_pool(fitted)  # _PoolingStatistic.fit has set it
    statistics: list[S] = []
    failure = None
    for derived in series:
        try:
            statistics.append(fitted.compute(derived))
        except InsufficientDataError as error:
            failure = error
    if failure is not None and not statistics:
        raise failure
    statistic = pool(statistics)
    return statistic, measure.value(statistic)


# Traversal


def _status(statistic: Any) -> str:
    if type(statistic) is tuple:
        parts = cast("tuple[Any, ...]", statistic)
        return next((status for status in map(_status, parts) if status != MultiscaleStatus.OK), MultiscaleStatus.OK)
    # only a string is a status: results of other libraries use the same name for codes of their own
    match getattr(statistic, "status", None):
        case str() as status:
            return status
        case _:
            return MultiscaleStatus.OK


def _recordings(time_series: ArrayLike, axis: SupportsIndex | None) -> tuple[tuple[int, ...], Iterable[Any]]:
    """Return the batch shape, and each index with its series."""
    if axis is None:
        return (), (((), time_series),)
    rows = batch_series(time_series, axis)
    shape = rows.shape[:-1]
    return shape, ((index, rows[index]) for index in np.ndindex(shape))


def _traverse(
    time_series: ArrayLike,
    measure: Measure[S, R],
    grid: Grid,
    evaluate: Callable[[Measure[S, R], FittedStatistic[S], Iterable[DerivedSeries]], _Result],
    *,
    axis: SupportsIndex | None,
    diagnostics: bool,
) -> FloatArray | Features | MultiscaleResult:
    """Fill one value for each series and coordinate. A value that needs more data stays NaN, with one warning."""
    diagnostics = check_boolean("diagnostics", diagnostics)
    batch, recordings = _recordings(time_series, axis)
    shape = (*batch, len(grid.coordinates))
    values = empty_values(shape, measure.names)
    details = (
        (
            np.full(shape, None, dtype=object),
            np.full(shape, MultiscaleStatus.OK, dtype=object),
            np.zeros(shape, dtype=np.int64),
        )
        if diagnostics
        else None
    )
    first_problem = None
    for row, series in recordings:
        x = read_only_view(validate_series(series, keep_integer=True))
        fitted = fit_statistic(measure.statistic, x)
        offset = integer_offset(x) if fitted.location_invariant else 0
        if offset:
            # calibrate again, because the settings must refer to the series that is now coarse-grained
            x = read_only_view(x - offset)
            fitted = fit_statistic(measure.statistic, x)
        if fitted.check_kind is not None:
            for kind in grid.kinds:
                fitted.check_kind(kind)
        for column, cell in enumerate(grid.cells(x, fitted.min_length)):
            index = (*row, column)
            status = cell.missing
            statistic = None
            if status is None:
                try:
                    statistic, value = evaluate(measure, fitted, cell.series)
                except InsufficientDataError as error:
                    status = MultiscaleStatus.INSUFFICIENT_DATA
                    first_problem = first_problem or f"Cannot compute the measure at {grid.unit} {cell.number}: {error}"
                else:
                    store(values, index, value)
            elif status == MultiscaleStatus.TOO_SHORT:
                first_problem = first_problem or (
                    f"Coarse-grained series are shorter than {fitted.min_length} samples at {grid.unit} {cell.number}."
                )
            if details is not None:
                statistics, statuses, n_samples = details
                statistics[index] = statistic
                statuses[index] = status or _status(statistic)
                n_samples[index] = cell.n_samples
    if first_problem is not None:
        warn(f"{first_problem} Returning NaN for affected {grid.unit}s.", RuntimeWarning)
    if details is None:
        return values
    statistics, statuses, n_samples = details
    return MultiscaleResult(values, statistics, statuses.astype(str), n_samples, grid.coordinates)


# Procedures


def _require_measure(measure: Measure[S, R]) -> Measure[S, R]:
    if not isinstance(measure, Measure):
        raise TypeError(
            "measure= takes a Measure, such as compositions.permutation_entropy(). "
            "Pass a function of a series as func=."
        )
    return measure


def _as_measure(measure: Measure[Any, Any] | None, func: ScalarFunction | None) -> Measure[Any, Any]:
    """Return the measure to apply. An ordinary function is a statistic whose value is the result."""
    if measure is not None and func is None:
        return _require_measure(measure)
    if measure is not None or func is None:
        raise TypeError("Pass exactly one of measure= or func=.")
    if not callable(func):
        raise TypeError("func must be a function of a series that returns a real number.")

    def callback(series: Series) -> SupportsFloat:
        # func= evaluates each series independently, even when the callable has a fit method.
        return func(series)

    return Measure(callback, as_scalar)


@overload
def multiscale(
    time_series: ArrayLike,
    *,
    scales: Sequence[SupportsIndex] | IntArray,
    measure: Measure[Any, Any] | None = None,
    func: ScalarFunction | None = None,
    axis: SupportsIndex | None = None,
    coarse_graining: CoarseGraining = CoarseGraining.MEAN,
    diagnostics: Literal[True],
) -> MultiscaleResult: ...
@overload
def multiscale(
    time_series: ArrayLike,
    *,
    scales: Sequence[SupportsIndex] | IntArray,
    measure: Measure[Any, dict[str, float]],
    func: None = None,
    axis: SupportsIndex | None = None,
    coarse_graining: CoarseGraining = CoarseGraining.MEAN,
    diagnostics: Literal[False] = False,
) -> Features: ...
@overload
def multiscale(
    time_series: ArrayLike,
    *,
    scales: Sequence[SupportsIndex] | IntArray,
    measure: Measure[Any, float] | None = None,
    func: ScalarFunction | None = None,
    axis: SupportsIndex | None = None,
    coarse_graining: CoarseGraining = CoarseGraining.MEAN,
    diagnostics: Literal[False] = False,
) -> FloatArray: ...
def multiscale(
    time_series: ArrayLike,
    *,
    scales: Sequence[SupportsIndex] | IntArray,
    measure: Measure[Any, Any] | None = None,
    func: ScalarFunction | None = None,
    axis: SupportsIndex | None = None,
    coarse_graining: CoarseGraining = CoarseGraining.MEAN,
    diagnostics: bool = False,
) -> FloatArray | Features | MultiscaleResult:
    """Evaluate a measure on the coarse-grained series at each scale (Costa et al.).

    At scale k, each block of k samples gives one sample: its mean, its variance or its first sample. Only
    TIME_SHIFT also uses an incomplete last block.

    Parameters
    ----------
    time_series : array_like
        Finite values: one series, or several if `axis` is given.
    scales : sequence or array of int
        Distinct block lengths, at least 1. The results are in the order of `scales`.
    measure : Measure, optional
        A statistic and a functional of its value. The statistic is calibrated once on each original series.
    func : callable, optional
        A function of a series that returns a real number, instead of `measure`. It gets a writable copy of each
        coarse-grained series with its dtype preserved. It computes data-dependent settings, such as the default
        tolerance of `sample_entropy`, from each of those series. Use `measure` to fix them on the original series.
    axis : int, optional
        The time axis of `time_series` if it holds several series. The result keeps the other axes in order and appends
        the scale axis.
    coarse_graining : CoarseGraining, default=CoarseGraining.MEAN
        MEAN summarizes each block by its mean (Costa et al. 2002), VARIANCE by its unbiased variance (Costa &
        Goldberger 2015).
        The mean at scale 1 is the series itself. The variance at scale 1 is undefined and gives NaN.
        TIME_SHIFT keeps the first sample of each block, which is plain downsampling here. With
        `composite_multiscale` it is time-shift multiscale entropy (Pham 2017). It applies no filter, so frequencies
        above half the new sampling rate appear as lower ones (aliasing).
    diagnostics : bool, default=False
        Return a `MultiscaleResult`, which also holds the value of the statistic behind each result.

    Returns
    -------
    np.ndarray, dict of str to np.ndarray, or MultiscaleResult
        One value per scale, or an array for each name if the measure has named results.

    Raises
    ------
    TypeError
        If scales is not an ordered sequence of integers, or not exactly one of measure and func is given.
        If diagnostics is not a boolean.
    ValueError
        If the scales are empty, repeated or not positive, the series or a setting is invalid, or the block variances
        are too large or too small for float64.

    Warns
    -----
    RuntimeWarning
        Once per call, if a value is NaN because a coarse-grained series holds too little data.

    References
    ----------
    .. [1] Costa, M., Goldberger, A. L., & Peng, C.-K. (2002). Multiscale entropy analysis of
           complex physiologic time series. Physical Review Letters, 89(6), 068102.

    Examples
    --------
    >>> import numpy as np
    >>> multiscale([1, 3, 5, 7, 9, 11], scales=[1, 2, 3], func=np.max)
    array([11., 10.,  9.])

    """
    measure = _as_measure(measure, func)
    grid = scale_grid(scales, coarse_graining, "first")
    return _traverse(time_series, measure, grid, _of_one, axis=axis, diagnostics=diagnostics)


@overload
def composite_multiscale(
    time_series: ArrayLike,
    *,
    scales: Sequence[SupportsIndex] | IntArray,
    measure: Measure[Any, Any] | None = None,
    func: ScalarFunction | None = None,
    axis: SupportsIndex | None = None,
    coarse_graining: CoarseGraining = CoarseGraining.MEAN,
    diagnostics: Literal[True],
) -> MultiscaleResult: ...
@overload
def composite_multiscale(
    time_series: ArrayLike,
    *,
    scales: Sequence[SupportsIndex] | IntArray,
    measure: Measure[Any, dict[str, float]],
    func: None = None,
    axis: SupportsIndex | None = None,
    coarse_graining: CoarseGraining = CoarseGraining.MEAN,
    diagnostics: Literal[False] = False,
) -> Features: ...
@overload
def composite_multiscale(
    time_series: ArrayLike,
    *,
    scales: Sequence[SupportsIndex] | IntArray,
    measure: Measure[Any, float] | None = None,
    func: ScalarFunction | None = None,
    axis: SupportsIndex | None = None,
    coarse_graining: CoarseGraining = CoarseGraining.MEAN,
    diagnostics: Literal[False] = False,
) -> FloatArray: ...
def composite_multiscale(
    time_series: ArrayLike,
    *,
    scales: Sequence[SupportsIndex] | IntArray,
    measure: Measure[Any, Any] | None = None,
    func: ScalarFunction | None = None,
    axis: SupportsIndex | None = None,
    coarse_graining: CoarseGraining = CoarseGraining.MEAN,
    diagnostics: bool = False,
) -> FloatArray | Features | MultiscaleResult:
    """Average a measure over the k coarse-grained series with offsets 0 to k - 1 at each scale k (Wu et al.).

    At scale k the series is coarse-grained starting at each of its first k samples, and the k values of the measure
    are averaged.

    Parameters
    ----------
    time_series, scales, measure, func, axis, coarse_graining, diagnostics
        As in `multiscale`.

    Returns
    -------
    np.ndarray, dict of str to np.ndarray, or MultiscaleResult
        As in `multiscale`. A value is NaN unless the series of all k offsets hold enough data. NaN and infinity in
        any of the k results propagate to their mean.

    Raises
    ------
    TypeError
        As in `multiscale`.
    ValueError
        As in `multiscale`.

    Warns
    -----
    RuntimeWarning
        As in `multiscale`.

    References
    ----------
    .. [1] Wu, S.-D., Wu, C.-W., Lin, S.-G., Wang, C.-C., & Lee, K.-Y. (2013). Time series
           analysis using composite multiscale entropy. Entropy, 15(3), 1069-1084.
    .. [2] Pham, T. D. (2017). Time-shift multiscale entropy analysis of physiological signals.
           Entropy, 19(6), 257.

    Examples
    --------
    >>> import numpy as np
    >>> composite_multiscale([1, 3, 5, 7, 9, 11], scales=[1, 2], func=np.max)
    array([11.,  9.])

    With TIME_SHIFT, the two series at scale 2 are the samples 1, 5, 9 and 3, 7, 11.

    >>> composite_multiscale([1, 3, 5, 7, 9, 11], scales=[2], func=np.max, coarse_graining=CoarseGraining.TIME_SHIFT)
    array([10.])

    """
    measure = _as_measure(measure, func)
    grid = scale_grid(scales, coarse_graining, "all")
    return _traverse(time_series, measure, grid, _averaged, axis=axis, diagnostics=diagnostics)


@overload
def refined_composite_multiscale(
    time_series: ArrayLike,
    *,
    scales: Sequence[SupportsIndex] | IntArray,
    measure: Measure[S, Any],
    pool: _Pool[S] | None = None,
    axis: SupportsIndex | None = None,
    coarse_graining: CoarseGraining = CoarseGraining.MEAN,
    diagnostics: Literal[True],
) -> MultiscaleResult: ...
@overload
def refined_composite_multiscale(
    time_series: ArrayLike,
    *,
    scales: Sequence[SupportsIndex] | IntArray,
    measure: Measure[S, dict[str, float]],
    pool: _Pool[S] | None = None,
    axis: SupportsIndex | None = None,
    coarse_graining: CoarseGraining = CoarseGraining.MEAN,
    diagnostics: Literal[False] = False,
) -> Features: ...
@overload
def refined_composite_multiscale(
    time_series: ArrayLike,
    *,
    scales: Sequence[SupportsIndex] | IntArray,
    measure: Measure[S, float],
    pool: _Pool[S] | None = None,
    axis: SupportsIndex | None = None,
    coarse_graining: CoarseGraining = CoarseGraining.MEAN,
    diagnostics: Literal[False] = False,
) -> FloatArray: ...
def refined_composite_multiscale(
    time_series: ArrayLike,
    *,
    scales: Sequence[SupportsIndex] | IntArray,
    measure: Measure[S, Any],
    pool: _Pool[S] | None = None,
    axis: SupportsIndex | None = None,
    coarse_graining: CoarseGraining = CoarseGraining.MEAN,
    diagnostics: bool = False,
) -> FloatArray | Features | MultiscaleResult:
    """Evaluate a measure once per scale k, from the pooled values of its statistic for the offsets 0 to k - 1.

    `composite_multiscale` applies the functional k times and averages the results. This procedure first pools the k
    values of the statistic into one and applies the functional once, so fewer results are undefined on short series.

    Parameters
    ----------
    time_series, scales, axis, coarse_graining, diagnostics
        As in `multiscale`.
    measure : Measure
        A statistic and a functional of its value.
    pool : callable, optional
        Takes the list of the values of the statistic for the offsets and returns one such value. By default,
        `TemplateMatching` adds its match counts, `FuzzyTemplateMatching` adds its mean similarities, and statistics of
        patterns average their distributions (`mean_distribution`). Other statistics have no default. With the default
        and a single usable offset, the value of that offset is kept unchanged, including any counts. For a count-based
        estimator across several offsets, pass `pool=pooled_counts`.

    Returns
    -------
    np.ndarray, dict of str to np.ndarray, or MultiscaleResult
        As in `multiscale`. Offsets whose series holds too little data are left out. A value is NaN if every offset is
        left out.

    Raises
    ------
    TypeError
        If pool is missing and the statistic has no default, or as in `multiscale`.
    ValueError
        As in `multiscale`.

    Warns
    -----
    RuntimeWarning
        As in `multiscale`.

    References
    ----------
    .. [1] Wu, S.-D., Wu, C.-W., Lin, S.-G., Lee, K.-Y., & Peng, C.-K. (2014). Analysis of
           complex time series using refined composite multiscale entropy. Physics Letters A,
           378(20), 1369-1374.

    Examples
    --------
    >>> from pyentrp import Measure
    >>> refined_composite_multiscale(range(9), scales=[1, 2], measure=Measure(len, float), pool=sum)
    array([9., 8.])

    """
    measure = _require_measure(measure)
    measure = Measure(_PoolingStatistic(measure.statistic, pool), measure.functional)
    grid = scale_grid(scales, coarse_graining, "long_enough")
    return _traverse(time_series, measure, grid, _pooled, axis=axis, diagnostics=diagnostics)


@overload
def hierarchical(
    time_series: ArrayLike,
    *,
    depth: SupportsIndex = 3,
    measure: Measure[Any, Any] | None = None,
    func: ScalarFunction | None = None,
    axis: SupportsIndex | None = None,
    diagnostics: Literal[True],
) -> MultiscaleResult: ...
@overload
def hierarchical(
    time_series: ArrayLike,
    *,
    depth: SupportsIndex = 3,
    measure: Measure[Any, dict[str, float]],
    func: None = None,
    axis: SupportsIndex | None = None,
    diagnostics: Literal[False] = False,
) -> Features: ...
@overload
def hierarchical(
    time_series: ArrayLike,
    *,
    depth: SupportsIndex = 3,
    measure: Measure[Any, float] | None = None,
    func: ScalarFunction | None = None,
    axis: SupportsIndex | None = None,
    diagnostics: Literal[False] = False,
) -> FloatArray: ...
def hierarchical(
    time_series: ArrayLike,
    *,
    depth: SupportsIndex = 3,
    measure: Measure[Any, Any] | None = None,
    func: ScalarFunction | None = None,
    axis: SupportsIndex | None = None,
    diagnostics: bool = False,
) -> FloatArray | Features | MultiscaleResult:
    """Evaluate a measure on a tree of averages and half differences of the series (Jiang et al.).

    Coarse-graining keeps only the averages of a series. This decomposition also keeps the high-frequency part: each
    node splits into the averages and the half differences of its consecutive pairs of samples.

    Parameters
    ----------
    time_series : array_like
        Finite values: one series, or several if `axis` is given. The statistic is calibrated on each whole series,
        which is then cut to the largest power-of-two length.
    depth : int, default=3
        Number of levels of the tree, from 1 to 20. The root is the series itself.
    measure, func, axis, diagnostics
        As in `multiscale`.

    Returns
    -------
    np.ndarray, dict of str to np.ndarray, or MultiscaleResult
        ``2 ** depth - 1`` values in breadth-first order. Index 0 is the root, and the children of node i are at
        2 i + 1 (averages) and 2 i + 2 (half differences).

    Raises
    ------
    TypeError
        If depth is not an integer, or not exactly one of measure and func is given.
        If diagnostics is not a boolean.
    ValueError
        If depth is below 1 or above 20, the series or a setting is invalid, or depth > 1 and the settings have no
        meaning for half differences.

    Warns
    -----
    RuntimeWarning
        Once per call, if a value is NaN because a node holds too little data.

    References
    ----------
    .. [1] Jiang, Y., Peng, C.-K., & Xu, Y. (2011). Hierarchical entropy analysis for biological
           signals. Journal of Computational and Applied Mathematics, 236(5), 728-742.

    Examples
    --------
    >>> import numpy as np
    >>> hierarchical([1, 3, 5, 7], depth=2, func=np.mean)
    array([ 4.,  4., -1.])

    """
    measure = _as_measure(measure, func)
    return _traverse(time_series, measure, tree_grid(depth), _of_one, axis=axis, diagnostics=diagnostics)

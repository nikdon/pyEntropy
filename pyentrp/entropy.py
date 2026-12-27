"""The deprecated 2.x API, translated to version 3.

Code that uses ``from pyentrp import entropy as ent`` keeps the names, signatures, defaults and results of 2.x. Every
function warns with DeprecationWarning and names its replacement. In these expressions ``pe`` is ``pyentrp``.

The few differences, mostly for degenerate input, are listed in ``docs/how-to/migrate-from-2.md``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable  # noqa: TC003 - resolve annotations at runtime
from functools import wraps
from typing import Any, ParamSpec, TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray  # noqa: TC002 - resolve annotations at runtime

import pyentrp as pe
from pyentrp._common.validation import check_integer, validate_series, warn
from pyentrp.measures.sample import count_template_matches

__all__ = [
    "composite_multiscale_entropy",
    "dispersion_entropy",
    "fuzzy_entropy",
    "multiscale_entropy",
    "multiscale_permutation_entropy",
    "permutation_entropy",
    "rcmse",
    "refined_composite_multiscale_entropy",
    "sample_entropy",
    "shannon_entropy",
    "time_delay_embedding",
    "util_granulate_time_series",
    "util_pattern_space",
    "weighted_permutation_entropy",
]

P = ParamSpec("P")
R = TypeVar("R")

_SAMPLE_MEASURE = "pe.Measure(pe.TemplateMatching(m=sample_length - 1, tolerance=r), pe.entropy_rate)"
_DEFAULT_R = "where r is the tolerance (2.x default: 0.1 * np.std(x))"


def _deprecated(replacement: str, note: str = "") -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Warn at the line of the caller, and add the replacement to the docstring."""
    advice = f"``{replacement}``" + (f", {note}" if note else "")

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def call(*args: P.args, **kwargs: P.kwargs) -> R:
            warn(f"pyentrp.entropy.{function.__name__} is deprecated, use {advice}.", DeprecationWarning)
            return function(*args, **kwargs)

        if function.__doc__:  # None under python -OO
            call.__doc__ = f"{inspect.cleandoc(function.__doc__)}\n\n.. deprecated:: 3.0\n    Use {advice}."
        return call

    return decorate


# 2.x converted its input in three ways. A function converts it the same way before it calls the new API, which rejects
# masked values and text.


def _masked(time_series: ArrayLike) -> NDArray[Any] | None:
    """Return the input if it is a masked array, else None."""
    return cast("NDArray[Any]", time_series) if np.ma.isMaskedArray(time_series) else None


def _array(time_series: ArrayLike) -> NDArray[Any]:
    """Return an array that keeps a mask, for the block means and standard deviations that 2.x computed without it."""
    masked = _masked(time_series)
    return np.asarray(time_series) if masked is None else masked


def _data(time_series: ArrayLike) -> ArrayLike:
    """Return the values of a masked array, also those under the mask, and any other input as it is."""
    masked = _masked(time_series)
    return time_series if masked is None else np.ma.getdata(masked)


def _numbers(time_series: ArrayLike) -> ArrayLike:
    """Return `_data`, with text converted to floats."""
    data = _data(time_series)
    array = np.asarray(data)
    return array.astype(float) if array.dtype.kind in "SUO" else data


def _series(time_series: ArrayLike) -> NDArray[Any]:
    """Return a 1D array in its original dtype.

    NaN passes this check. `sample_entropy` allows it, because it matches nothing, and the functions that coarse-grain
    the series reject it.

    """
    x = _array(time_series)
    if x.ndim != 1:
        raise ValueError("time_series must be a 1D array.")
    return x


def _series_or_column(time_series: ArrayLike) -> NDArray[Any]:
    """Return `_series`, also for a column such as ``df[["x"]]``, which 2.x coarse-grained as one series."""
    x = _array(time_series)
    return _series(x.reshape(-1) if x.ndim > 1 and set(x.shape[1:]) == {1} else x)


def _tolerance(time_series: ArrayLike, tolerance: float | None) -> float:
    """Apply the 2.x default tolerance."""
    return float(0.1 * np.std(_array(time_series))) if tolerance is None else tolerance


def _scales(largest: int) -> range:
    return range(1, check_integer("scale", largest, 0) + 1)


def _sample_entropies(x: NDArray[Any], sample_length: int, tolerance: float) -> NDArray[np.float64]:
    counts = count_template_matches(x, check_integer("sample_length", sample_length, 1), tolerance)
    return -np.log(counts[1:] / counts[:-1])


def _coarse_means(x: NDArray[Any], scale: int) -> NDArray[np.floating[Any]]:
    """Return the block means, with the expression of 2.x where `pe.coarse_grain` would give another result.

    That is so for a mask, for complex and time values, and for the rounding of a float dtype other than float64.
    """
    other_float = x.dtype.kind == "f" and x.dtype.itemsize != np.dtype(float).itemsize
    if np.ma.isMaskedArray(x) or x.dtype.kind in "cmM" or other_float:
        scale = check_integer("scale", scale, 1)
        if not np.isfinite(np.ma.compressed(x)).all():
            raise ValueError("time_series must contain only finite values.")
        n_blocks = len(x) // scale
        return x[: n_blocks * scale].reshape(n_blocks, scale).mean(axis=1)
    return pe.coarse_grain(x, scale=scale)


def _coarse_sample_entropy(x: NDArray[Any], scale: int, sample_length: int, tolerance: float) -> float:
    return _sample_entropies(_coarse_means(x, scale), sample_length, tolerance)[-1]


@_deprecated("pe.time_delay_embedding(x, m=embedding_dimension, delay=delay)")
def time_delay_embedding(time_series: ArrayLike, embedding_dimension: int, delay: int) -> NDArray[Any]:
    """Return every window of `embedding_dimension` samples taken `delay` apart, one per row, as a read-only view."""
    return pe.time_delay_embedding(_data(time_series), m=embedding_dimension, delay=delay)


@_deprecated("pe.time_delay_embedding(x, m=dim, delay=lag).astype(float)")
def util_pattern_space(time_series: ArrayLike, lag: int, dim: int) -> NDArray[np.float64]:
    """Return a writable float copy of the windows of `dim` samples taken `lag` apart, one per row."""
    if lag < 1:
        raise ValueError("Lag should be greater than or equal to 1.")
    if lag * dim > len(np.asarray(time_series)):
        raise ValueError("Result matrix size limit exceeded. Adjust the lag or dim value.")
    return pe.time_delay_embedding(_data(time_series), m=dim, delay=lag).astype(float)


@_deprecated("pe.coarse_grain(x, scale=scale)")
def util_granulate_time_series(time_series: ArrayLike, scale: int) -> NDArray[np.floating[Any]]:
    """Return the means of non-overlapping blocks, preserving the input floating-point dtype."""
    return _coarse_means(_series_or_column(time_series), scale)


@_deprecated("pe.shannon_entropy(x)")
def shannon_entropy(time_series: ArrayLike) -> np.float64:
    """Return the Shannon entropy in bits of the frequencies of the values or characters."""
    masked = _masked(time_series)
    if masked is not None:  # 2.x counted what np.unique lists, which merges masked values
        counts = np.unique(masked, return_counts=True)[1]
        time_series = np.repeat(np.arange(len(counts)), counts)
    if np.ndim(time_series) > 1:  # 2.x counted all values of a multidimensional array
        time_series = np.ravel(time_series)
    return np.float64(pe.shannon_entropy(time_series))


@_deprecated(
    "pe.sample_entropy(x, m=sample_length - 1, tolerance=r)",
    f"which is the last entry of this result, {_DEFAULT_R}",
)
def sample_entropy(time_series: ArrayLike, sample_length: int, tolerance: float | None = None) -> NDArray[np.float64]:
    """Return the sample entropy in nats of every template length up to `sample_length`.

    Entry k is -log(N[k + 1] / N[k]). N[k] counts the pairs of windows of `sample_length` samples whose first k values
    differ by less than the tolerance, and N[0] = n (n - 1) / 2. The tolerance defaults to 0.1 * std.
    """
    return _sample_entropies(_series(time_series), sample_length, _tolerance(time_series, tolerance))


@_deprecated(
    f"pe.multiscale(x, measure={_SAMPLE_MEASURE}, scales=range(1, maxscale + 1))",
    _DEFAULT_R + " and maxscale defaults to len(x)",
)
def multiscale_entropy(
    time_series: ArrayLike, sample_length: int, tolerance: float | None = None, maxscale: int | None = None
) -> NDArray[np.float64]:
    """Return the sample entropy of the coarse-grained series at the scales 1 to `maxscale`.

    The tolerance defaults to 0.1 * std of the series, and `maxscale` to its length.
    """
    radius = _tolerance(time_series, tolerance)
    x = _series_or_column(time_series)
    scales = _scales(len(x) if maxscale is None else maxscale)
    return np.array([_coarse_sample_entropy(x, scale, sample_length, radius) for scale in scales], dtype=float)


@_deprecated("pe.permutation_entropy(x, order=order, delay=delay, normalize=normalize)")
def permutation_entropy(time_series: ArrayLike, order: int = 3, delay: int = 1, normalize: bool = False) -> float:
    """Return the permutation entropy in bits, or between 0 and 1 if normalized."""
    return pe.permutation_entropy(_data(time_series), order=order, delay=delay, normalize=normalize)


@_deprecated(
    "pe.multiscale(x, measure=pe.Measure(pe.OrdinalPatterns(order=m, delay=delay), pe.shannon), "
    "scales=range(1, scale + 1))"
)
def multiscale_permutation_entropy(time_series: ArrayLike, m: int, delay: int, scale: int) -> NDArray[np.float64]:
    """Return the permutation entropy of order `m` of the coarse-grained series at the scales 1 to `scale`."""
    x = _series_or_column(time_series)
    return np.array(
        [pe.permutation_entropy(_data(_coarse_means(x, k)), order=m, delay=delay) for k in _scales(scale)],
        dtype=float,
    )


@_deprecated("pe.weighted_permutation_entropy(x, order=order, delay=delay, normalize=normalize)")
def weighted_permutation_entropy(
    time_series: ArrayLike, order: int = 2, delay: int = 1, normalize: bool = False
) -> float:
    """Return the permutation entropy with every window weighted by its variance."""
    return pe.weighted_permutation_entropy(_numbers(time_series), order=order, delay=delay, normalize=normalize)


@_deprecated(f"pe.composite_multiscale(x, measure={_SAMPLE_MEASURE}, scales=range(1, scale + 1))", _DEFAULT_R)
def composite_multiscale_entropy(
    time_series: ArrayLike, sample_length: int, scale: int, tolerance: float | None = None
) -> NDArray[np.float64]:
    """Return, for the scales 1 to `scale`, the mean sample entropy over all offsets of the coarse-graining.

    The tolerance defaults to 0.1 * std of the series.
    """
    radius = _tolerance(time_series, tolerance)
    x = _series_or_column(time_series)
    return np.array(
        [
            sum(_coarse_sample_entropy(x[shift:], k, sample_length, radius) / k for shift in range(k))
            for k in _scales(scale)
        ],
        dtype=float,
    )


@_deprecated(f"pe.refined_composite_multiscale(x, measure={_SAMPLE_MEASURE}, scales=range(1, scale + 1))", _DEFAULT_R)
def rcmse(
    time_series: ArrayLike, sample_length: int, scale: int, tolerance: float | None = None
) -> NDArray[np.float64]:
    """Return the refined composite multiscale entropy in nats at the scales 1 to `scale`.

    At each scale, the match counts of all offsets of the coarse-graining are pooled. An entry is NaN, with a
    RuntimeWarning, if either pooled count is 0. The tolerance defaults to 0.1 * std of the series.
    """
    x = validate_series(np.asarray(time_series, dtype=float))
    scale = check_integer("scale", scale, 1)
    sample_length = check_integer("sample_length", sample_length, 1)
    if len(x) < sample_length + 1:
        raise ValueError(f"Time series length ({len(x)}) must be at least sample_length + 1 ({sample_length + 1}).")
    if tolerance is not None and not tolerance > 0:  # the default of a constant series is 0 and is allowed
        raise ValueError("tolerance must be greater than 0.")
    radius = _tolerance(x, tolerance)

    def entropy(k: int) -> float:
        counts = np.sum(
            [count_template_matches(pe.coarse_grain(x[shift:], scale=k), sample_length, radius) for shift in range(k)],
            axis=0,
        )
        shorter, longer = counts[-2:]
        if shorter == 0 or longer == 0:
            warn(f"No template matches found at scale {k}. Returning NaN.", RuntimeWarning)
            return np.nan
        return -np.log(longer / shorter)

    return np.array([entropy(k) for k in _scales(scale)])


# the descriptive alias of 2.x
refined_composite_multiscale_entropy = rcmse


@_deprecated("pe.fuzzy_entropy(x, m=sample_length, tolerance=tolerance, exponent=n)")
def fuzzy_entropy(
    time_series: ArrayLike, sample_length: int = 2, tolerance: float | None = None, n: float = 2
) -> float:
    """Return the fuzzy entropy in nats of templates of `sample_length` samples, with exp(-(d / tolerance) ** n)."""
    m = check_integer("sample_length", sample_length, 1)
    return pe.fuzzy_entropy(_numbers(time_series), m=m, tolerance=tolerance, exponent=n)


@_deprecated(
    "pe.dispersion_entropy(x, classes=classes, m=order, delay=delay, "
    "mapping=pe.DispersionMapping(mapping), normalize=normalize)"
)
def dispersion_entropy(
    time_series: ArrayLike,
    classes: int = 3,
    order: int = 3,
    delay: int = 1,
    mapping: str = "ncdf",
    normalize: bool = False,
) -> float:
    """Return the dispersion entropy in bits, or between 0 and 1 if normalized."""
    if not isinstance(mapping, str):
        raise TypeError(f"mapping must be a string, got {type(mapping).__name__}.")
    if not isinstance(normalize, (bool, np.bool_)):
        raise TypeError(f"normalize must be a boolean, got {type(normalize).__name__}.")
    return pe.dispersion_entropy(
        _numbers(time_series),
        classes=check_integer("classes", classes, 2),
        m=check_integer("order", order, 1),
        delay=check_integer("delay", delay, 1),
        mapping=pe.DispersionMapping(mapping),
        normalize=normalize,
    )

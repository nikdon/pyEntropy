"""Distribution entropy, from the distances between all pairs of templates.

`DistanceHistogram` is the statistic, `distribution_entropy` the measure, and `closest_pair_distance` finds the smallest
distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, SupportsIndex, get_args

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import as_float_without_integer_offset, rescale_signal, window_length
from pyentrp._common.validation import FloatArray, Series, check_integer, settle
from pyentrp.distributions.distribution import Distribution
from pyentrp.distributions.information import shannon
from pyentrp.measure import DerivedSeries, FittedStatistic, compute_statistic
from pyentrp.template_matching.search import CHUNK_ROWS, LATER, band_blocks

BinRule = Literal["sturges", "rice", "sqrt"]


def closest_pair_distance(templates: FloatArray) -> float:
    """Return the smallest Chebyshev distance between two distinct rows of `templates` (at least two rows).

    Sorting by the first column bounds the search: a pair can only beat the current best distance if
    its first values differ by less than it, and those pairs are neighbours after sorting.

    """
    order = np.argsort(templates[:, 0], kind="stable")
    w = templates[order]
    # neighbours in the sorted order give a first upper bound
    best = float(np.min(np.max(np.abs(w[1:] - w[:-1]), axis=1)))
    if best == 0.0:
        return 0.0
    first = np.ascontiguousarray(w[:, 0])
    starts, stops, ends = band_blocks(first, best)
    for start, stop, end in zip(starts.tolist(), stops.tolist(), ends.tolist(), strict=True):
        if end <= start + 1:
            continue
        d = np.max(np.abs(w[start:stop, None, :] - w[None, start + 1 : end, :]), axis=2)
        # leave out each row itself and the rows before it
        d[np.arange(d.shape[1])[None, :] < np.arange(stop - start)[:, None]] = np.inf
        best = min(best, float(np.min(d)))
    return best


def _histogram_bins(bins: int | BinRule, n_pairs: int) -> int:
    """Return the number of histogram bins, from an integer or a rule applied to the number of distances."""
    match bins:
        case "sturges":
            count = math.log2(n_pairs) + 1
        case "rice":
            count = 2 * n_pairs ** (1 / 3)
        case "sqrt":
            count = math.sqrt(n_pairs)
        case _:
            count = bins
    return max(math.ceil(count), 2)


@dataclass(frozen=True, slots=True, init=False)
class DistanceHistogram:
    """Histogram the Chebyshev distances between all pairs of distinct templates of a series.

    The bins have equal width over the range from the smallest to the largest distance, and `total_outcomes` is the
    number of bins. If all distances are equal, they are all in one bin. The bin edges depend on the series, so
    distributions of different series have no common outcomes and cannot be pooled.

    Attributes
    ----------
    m : int, default=2
        Embedding dimension (m >= 1).
    delay : int, default=1
        Time delay between the samples of a template.
    bins : int or {"sturges", "rice", "sqrt"}, default=512
        Number of bins (>= 2), or a rule applied to the number of distances.

    """

    m: int
    delay: int
    bins: int | BinRule

    def __init__(self, *, m: SupportsIndex = 2, delay: SupportsIndex = 1, bins: SupportsIndex | BinRule = 512) -> None:
        """Check and store the settings, described under Attributes."""
        m = check_integer("m", m, 1)
        delay = check_integer("delay", delay, 1)
        if not isinstance(bins, str):
            bins = check_integer("bins", bins, 2)
        elif bins not in get_args(BinRule):
            raise ValueError("bins must be an integer >= 2 or 'sturges', 'rice' or 'sqrt'.")
        settle(self, m=m, delay=delay, bins=bins)

    def fit(self, original: Series) -> FittedStatistic[Distribution]:
        """Return the fitted statistic of distance histograms. There is nothing to calibrate."""
        return FittedStatistic(self._compute, min_length=window_length(self.m, self.delay) + 1)  # two templates

    def _compute(self, derived: DerivedSeries) -> Distribution:
        x = rescale_signal(as_float_without_integer_offset(derived.series))
        m, delay = self.m, self.delay
        n_win = len(x) - (m - 1) * delay
        n_pairs = n_win * (n_win - 1) // 2
        n_bins = _histogram_bins(self.bins, n_pairs)
        templates = np.stack([x[k * delay : k * delay + n_win] for k in range(m)], axis=1)
        # the largest distance is the largest range of one coordinate; the smallest needs a search
        largest = float(np.max(np.ptp(templates, axis=0)))
        smallest = closest_pair_distance(templates)
        counts = np.zeros(n_bins, dtype=np.int64)
        # Allow for rounding at the scale of the distances themselves, which do not depend on the signal's baseline.
        if largest - smallest <= 4 * np.spacing(largest):
            counts[0] = n_pairs
            return Distribution.from_counts(counts)
        # Bins finer than the floats around the distances have no distinct edges. Such close distances
        # are measured from the smallest one, which is exact and leaves room for the edges near 0.
        origin = smallest if largest - smallest <= 2 * n_bins * np.spacing(largest) else 0.0
        limits = (smallest - origin, largest - origin)

        columns = np.ascontiguousarray(templates.T)
        dist_buf, tmp_buf = np.empty(CHUNK_ROWS * (n_win - 1)), np.empty(CHUNK_ROWS * (n_win - 1))
        for start in range(0, n_win - 1, CHUNK_ROWS):
            stop = min(start + CHUNK_ROWS, n_win - 1)
            rows, width = stop - start, n_win - start - 1
            d = dist_buf[: rows * width].reshape(rows, width)
            tmp = tmp_buf[: rows * width].reshape(rows, width)
            np.subtract(columns[0, start:stop, None], columns[0, None, start + 1 :], out=d)
            np.abs(d, out=d)
            for k in range(1, m):
                np.subtract(columns[k, start:stop, None], columns[k, None, start + 1 :], out=tmp)
                np.abs(tmp, out=tmp)
                np.maximum(d, tmp, out=d)
            d -= origin
            # np.histogram with a fixed range bins every value exactly as it would bin all distances at once
            for part in (d[:, rows:], d[:, :rows][LATER[:rows, :rows]]):
                counts += np.histogram(part, bins=n_bins, range=limits)[0]
        return Distribution.from_counts(counts)


def distribution_entropy(
    time_series: ArrayLike,
    *,
    m: SupportsIndex = 2,
    delay: SupportsIndex = 1,
    bins: SupportsIndex | BinRule = 512,
    normalize: bool = True,
) -> float:
    """Calculate distribution entropy (DistEn): the entropy of the distances between all pairs of templates.

    DistEn is the Shannon entropy of the histogram of the Chebyshev distances between all pairs of distinct
    templates. The histogram has equal-width bins over the range from the smallest to the largest distance.
    Using the whole distance distribution instead of a tolerance keeps DistEn stable on very short series.

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of finite values.
    m : int, default=2
        Embedding dimension (m >= 1).
    delay : int, default=1
        Time delay between the samples of a template.
    bins : int or {"sturges", "rice", "sqrt"}, default=512
        Number of bins (>= 2), or a rule applied to the number of distances. 512 is the choice of the
        original paper.
    normalize : bool, default=True
        Divide by log2 of the number of bins, as in the original paper, so the result is between 0 and 1.

    Returns
    -------
    distEn : float
        Distribution entropy (normalized, or in bits). 0.0 when all distances are equal.

    Raises
    ------
    TypeError
        If m, delay or bins is not an integer (bins may also name a rule).
    ValueError
        If m or delay is below 1, bins is below 2 or an unknown rule, or time_series is not 1D, contains
        non-finite values or has fewer than two templates.

    References
    ----------
    .. [1] Li, P., Liu, C., Li, K., Zheng, D., Liu, C., & Hou, Y. (2015). Assessing the complexity of
           short-term heartbeat interval series by distribution entropy. Medical & Biological
           Engineering & Computing, 53(1), 77-87.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).standard_normal(300)
    >>> round(distribution_entropy(x, m=2), 3)
    0.902

    """
    return shannon(compute_statistic(time_series, DistanceHistogram(m=m, delay=delay, bins=bins)), normalize=normalize)

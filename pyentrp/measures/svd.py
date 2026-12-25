"""Singular value decomposition entropy, from the singular values of the delay-embedding matrix.

`SingularSpectrum` is the statistic, and `svd_entropy` the measure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import SupportsIndex

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import rescale_signal, time_delay_embedding, window_length
from pyentrp._common.validation import Series, check_integer, settle
from pyentrp.distributions.distribution import Distribution
from pyentrp.distributions.information import shannon
from pyentrp.measure import DerivedSeries, FittedStatistic, compute_statistic


@dataclass(frozen=True, slots=True, init=False)
class SingularSpectrum:
    """The singular values of the delay-embedding matrix of a series, one outcome for each of its columns.

    Attributes
    ----------
    m : int, default=3
        Embedding dimension: the number of columns (>= 1).
    delay : int, default=1
        Time delay between the columns (>= 1).

    """

    m: int
    delay: int

    def __init__(self, *, m: SupportsIndex = 3, delay: SupportsIndex = 1) -> None:
        """Check and store the settings, described under Attributes."""
        settle(self, m=check_integer("m", m, 1), delay=check_integer("delay", delay, 1))

    def fit(self, original: Series) -> FittedStatistic[Distribution]:
        """Return the fitted statistic of singular spectra. There is nothing to calibrate."""
        return FittedStatistic(self._compute, min_length=window_length(self.m, self.delay))  # one row

    def _compute(self, derived: DerivedSeries) -> Distribution:
        x = derived.series.astype(float, copy=False)
        m, delay = self.m, self.delay
        # When consecutive columns touch or overlap, every sample participates.
        # Scale once before taking the view. Otherwise exclude the gaps from the scale.
        n_rows = len(x) - (m - 1) * delay
        if n_rows >= delay:
            embedded = time_delay_embedding(rescale_signal(x), m=m, delay=delay)
        else:
            embedded = rescale_signal(time_delay_embedding(x, m=m, delay=delay))
        singular = np.linalg.svd(embedded, compute_uv=False).astype(np.float64, copy=False)
        # singular values below the rank tolerance of np.linalg.matrix_rank are rounding noise
        singular[singular <= singular[0] * max(embedded.shape) * np.finfo(float).eps] = 0.0
        # A wide embedding has fewer singular values than columns. The missing ones are zero.
        return Distribution.from_weights(np.pad(singular, (0, m - len(singular))))


def svd_entropy(
    time_series: ArrayLike, *, m: SupportsIndex = 3, delay: SupportsIndex = 1, normalize: bool = False
) -> float:
    """Calculate singular value decomposition (SVD) entropy: the entropy of the normalized singular values.

    It is the Shannon entropy of the singular values of the delay-embedding matrix, each divided by their sum.
    Few dominant singular values, as in a low-dimensional, regular signal, give a low value. The mean is not
    removed, so a large mean acts as a single dominant component.

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of finite values.
    m : int, default=3
        Embedding dimension (number of columns of the embedding matrix, >= 1).
    delay : int, default=1
        Time delay between the columns.
    normalize : bool, default=False
        Divide by log2(m), so the result is between 0 and 1.

    Returns
    -------
    svd_e : float
        SVD entropy in bits (or normalized).

    Raises
    ------
    TypeError
        If m or delay is not an integer.
    ValueError
        If m or delay is below 1, or time_series is not 1D, contains non-finite values or has fewer
        than (m - 1) * delay + 1 samples.

    References
    ----------
    .. [1] Roberts, S. J., Penny, W., & Rezek, I. (1999). Temporal and spatial complexity measures for
           electroencephalogram based brain-computer interfacing. Medical & Biological Engineering &
           Computing, 37(1), 93-98.

    Examples
    --------
    >>> import numpy as np
    >>> round(svd_entropy(np.sin(np.arange(500) / 5), m=3), 3)
    0.585

    """
    return shannon(compute_statistic(time_series, SingularSpectrum(m=m, delay=delay)), normalize=normalize)

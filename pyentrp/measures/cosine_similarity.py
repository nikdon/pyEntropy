"""Cosine similarity entropy, from the angles between templates.

`cosine_similarity_entropy` is the measure.
"""

from __future__ import annotations

import math
from typing import SupportsFloat, SupportsIndex

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import rescale_signal, window_length
from pyentrp._common.validation import check_fraction, check_integer, check_length, validate_series
from pyentrp.template_matching.search import CHUNK_ROWS, LATER


def cosine_similarity_entropy(
    time_series: ArrayLike,
    *,
    m: SupportsIndex = 2,
    tolerance: SupportsFloat = 0.07,
    delay: SupportsIndex = 1,
    zero_median: bool = False,
) -> float:
    """Calculate cosine similarity entropy (CoSiEn): the binary entropy of the fraction of similar template pairs.

    Two templates are similar when their normalized angle, arccos(cosine similarity) / pi, is at most the
    tolerance. CoSiEn is the binary Shannon entropy of the fraction B of similar pairs:
    -(B log2 B + (1 - B) log2 (1 - B)). Comparing directions instead of amplitudes makes it robust to
    spikes.

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of finite values.
    m : int, default=2
        Embedding dimension (m >= 1).
    tolerance : float, default=0.07
        Angular threshold r in (0, 1); 0.07 is the value selected by the authors.
    delay : int, default=1
        Time delay between the samples of a template.
    zero_median : bool, default=False
        Subtract the median first, the authors' optional step against a baseline offset.

    Returns
    -------
    cosien : float
        Cosine similarity entropy in bits, in [0, 1]. Templates of zero norm have no angle and match
        nothing.

    Raises
    ------
    TypeError
        If m or delay is not an integer.
    ValueError
        If m or delay is below 1, tolerance is outside (0, 1), or time_series is not 1D, contains
        non-finite values or has fewer than two templates.

    References
    ----------
    .. [1] Chanwimalueang, T., & Mandic, D. P. (2017). Cosine similarity entropy: Self-correlation-based
           complexity analysis of dynamical systems. Entropy, 19(12), 652.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).standard_normal(500)
    >>> round(cosine_similarity_entropy(x, m=2), 3)
    0.367

    """
    x = validate_series(time_series)
    m = check_integer("m", m, 1)
    delay = check_integer("delay", delay, 1)
    tolerance = check_fraction("tolerance", tolerance, closed=False)
    check_length(x, window_length(m, delay) + 1)  # two templates
    n_win = len(x) - (m - 1) * delay
    if zero_median:
        x = rescale_signal(x, headroom=1)
        x = x - np.median(x)

    coords = np.stack([x[k * delay : k * delay + n_win] for k in range(m)])
    # templates of zero norm have no angle: they match nothing but still count among the pairs
    peaks = np.max(np.abs(coords), axis=0)
    valid = peaks > 0
    # unit vectors: angle <= r  <=>  cos = u . v >= cos(pi r)
    units = coords[:, valid] / peaks[valid]
    units /= np.sqrt(np.einsum("ij,ij->j", units, units))
    # Allow for the rounding of the unit vectors, their products and the threshold itself, so that pairs
    # whose angle equals the tolerance match. Opposite vectors never do, because the tolerance is below 1.
    rounding = (m + 8) * math.ulp(1.0)
    threshold = max(math.cos(math.pi * tolerance) - rounding, rounding - 1.0)
    similar = 0
    n_valid = units.shape[1]
    for start in range(0, n_valid - 1, CHUNK_ROWS):
        stop = min(start + CHUNK_ROWS, n_valid - 1)
        rows = stop - start
        dot = np.zeros((rows, n_valid - start - 1))
        for u in units:
            dot += np.outer(u[start:stop], u[start + 1 :])
        hit = dot >= threshold
        hit[:, :rows] &= LATER[:rows, :rows]
        similar += np.count_nonzero(hit)

    b = similar / (n_win * (n_win - 1) / 2)
    if b <= 0.0 or b >= 1.0:
        return 0.0
    return float(-(b * math.log2(b) + (1 - b) * math.log2(1 - b)))

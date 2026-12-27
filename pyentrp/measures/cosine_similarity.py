"""Cosine similarity entropy, from the angles between templates."""

from __future__ import annotations

import math
import operator
from typing import SupportsFloat, SupportsIndex

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import as_float_without_integer_offset, rescale_signal, window_length
from pyentrp._common.validation import (
    FloatArray,
    check_boolean,
    check_fraction,
    check_integer,
    check_length,
    validate_series,
)
from pyentrp.template_matching.search import CHUNK_ROWS, LATER


def _similar_pairs(units: FloatArray, tolerance: float) -> int:
    """Count the column pairs of `units` within the tolerance, using chord lengths if the cosine does not decide."""
    rounding = (len(units) + 8) * math.ulp(1.0)
    threshold = math.cos(math.pi * tolerance)
    lower, upper = threshold - rounding, threshold + rounding
    antipodal = tolerance > 0.5
    angle = math.pi * min(tolerance, 1 - tolerance)
    # Taking sin(angle / 2) can lose precision if the angle is subnormal.
    chord_limit = angle if angle < 1e-8 else 2 * math.sin(angle / 2)
    match_limit = chord_limit * (1 - rounding if antipodal else 1 + rounding)
    sign = -1 if antipodal else 1
    # The contraction may sum the products in a different order. Use its result only
    # when every dot in the block is far enough from the cutoff for that to be immaterial.
    margin = 5 * rounding
    guard_lower, guard_upper = threshold - margin, threshold + margin
    use_contraction = 1 < len(units) <= 64 and abs(threshold) < 1 - margin
    packed = np.ascontiguousarray(units) if use_contraction else units
    similar = 0
    n_valid = units.shape[1]
    for start in range(0, n_valid - 1, CHUNK_ROWS):
        stop = min(start + CHUNK_ROWS, n_valid - 1)
        rows = stop - start
        dot = np.einsum("ir,ic->rc", packed[:, start:stop], packed[:, start + 1 :]) if use_contraction else None
        if dot is not None and not np.any((dot >= guard_lower) & (dot <= guard_upper)):
            hit = dot >= lower
        else:
            use_contraction = False
            dot = np.zeros((rows, n_valid - start - 1))
            for u in units:
                dot += np.outer(u[start:stop], u[start + 1 :])
            hit = dot >= lower
            borderline = dot <= upper
            borderline &= hit
            borderline[:, :rows] &= LATER[:rows, :rows]
            if borderline.any():
                i, j = np.nonzero(borderline)
                # Close to 0 compare ||u-v||. Close to pi compare ||u+v|| against the complementary angle.
                left, right = start + i, start + 1 + j
                chord = np.zeros(i.size)
                for u in units:
                    np.hypot(chord, u[left] - sign * u[right], out=chord)
                hit[i, j] = chord >= match_limit if antipodal else chord <= match_limit
        hit[:, :rows] &= LATER[:rows, :rows]
        similar += operator.index(np.count_nonzero(hit))
    return similar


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
        Angular threshold r in (0, 1). The authors selected 0.07.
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
        If m or delay is not an integer, or zero_median is not a boolean.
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
    x = validate_series(time_series, keep_integer=True)
    m = check_integer("m", m, 1)
    delay = check_integer("delay", delay, 1)
    tolerance = check_fraction("tolerance", tolerance, closed=False)
    zero_median = check_boolean("zero_median", zero_median)
    check_length(x, window_length(m, delay) + 1)  # two templates
    n_win = len(x) - (m - 1) * delay
    if zero_median:
        x = rescale_signal(as_float_without_integer_offset(x), headroom=1)
        x = x - np.median(x)
    else:
        x = x.astype(float, copy=False)  # angles depend on the level

    coords = np.stack([x[k * delay : k * delay + n_win] for k in range(m)])
    # templates of zero norm have no angle: they match nothing but still count among the pairs
    peaks = np.max(np.abs(coords), axis=0)
    valid = peaks > 0
    units = coords[:, valid] / peaks[valid]
    units /= np.sqrt(np.einsum("ij,ij->j", units, units))
    similar = _similar_pairs(units, tolerance)
    b = similar / (n_win * (n_win - 1) / 2)
    if b <= 0.0 or b >= 1.0:
        return 0.0
    return float(-(b * math.log2(b) + (1 - b) * math.log2(1 - b)))

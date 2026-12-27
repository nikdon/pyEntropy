"""Template matching: pairs of templates whose Chebyshev distance is within the tolerance r.

Two exact strategies produce the same matches. The dense one compares every pair of templates. The banded one first
sorts the templates by their first value. Two templates match only if their first values are within the tolerance, and
sorting makes such templates neighbours, so only a band of pairs is compared. The banded strategy is chosen when the
series is long enough and the band is small. Both strategies produce matches block by block, so a caller counts them in
total or per template.

`match_blocks` is the search, `count_matches` and `count_matches_per_template` count its results, and `entropy_rate`
is the functional that turns a value of a statistic of matches into an entropy rate. Range and cosine similarity entropy
use other distances, and distribution entropy needs every distance, not only the matches. These three measures compare
all pairs themselves, `CHUNK_ROWS` rows at a time.
"""

from __future__ import annotations

import math
import operator
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pyentrp._common.validation import warn

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pyentrp._common.validation import BoolArray, FloatArray, IntArray


# (template length k, row positions, column positions, matches[r, c], number of matches) of one block
Block = tuple[int, slice, slice, "BoolArray", int]
# starts, stops, ends of the blocks of the banded search
Bands = tuple["IntArray", "IntArray", "IntArray"]

# the sorted band search pays off from about this many templates (its setup costs more on short series)
BANDED_MIN_WINDOWS = 512
# and below this estimated cost (band fraction * template length, relative to comparing all pairs);
# the measured break-even is about 1
BANDED_MAX_COST = 0.75

# rows of templates compared at once in the dense passes; does not change the results
CHUNK_ROWS = 64
# In a block that begins at template s, row r is template s + r and column c is template s + 1 + c. This mask of
# the leading square keeps the columns after the row, so every pair is counted once.
LATER = np.triu(np.ones((CHUNK_ROWS, CHUNK_ROWS), dtype=np.bool_))


class MatchStatistic(Protocol):
    """A value of a statistic of template matches, which gives an entropy rate."""

    def entropy_rate(self) -> float:
        """Return the estimate of the entropy rate in nats."""
        ...


def entropy_rate(matches: MatchStatistic) -> float:
    """Return the estimate of the entropy rate from a value of a statistic of template matches, in nats.

    Each of the three kinds of value gives its own estimate:

    - `TemplateMatches`: sample entropy, ln(B / A), with B = `matches_m` and A = `matches_m1`, the template matches of
      length m and of length m + 1. It is inf if A is 0, and NaN if B is 0 too. It estimates the Renyi entropy rate of
      order 2.
    - `TemplatewiseMatches`: approximate entropy, Phi^m - Phi^(m+1), with `phi_m` and `phi_m1`. It is always defined.
      It estimates the Shannon entropy rate.
    - `FuzzyTemplateMatches`: fuzzy entropy, ln(similarity_m / similarity_m1). It is NaN if either similarity is zero.
      It is included by analogy: it is sample entropy with a degree of similarity instead of a match.

    Each is an estimate at a finite embedding dimension m and tolerance r, and it is biased. It is not the limit for
    large m and small r that defines an entropy rate.

    Parameters
    ----------
    matches : TemplateMatches, FuzzyTemplateMatches or TemplatewiseMatches
        The value of a statistic of template matches.

    Returns
    -------
    float
        The entropy rate in nats per sample of the series.

    Warns
    -----
    RuntimeWarning
        When the result for `TemplateMatches` or `FuzzyTemplateMatches` is undefined.

    References
    ----------
    .. [1] Lake, D. E. (2006). Renyi entropy measures of heart rate Gaussianity. IEEE Transactions on Biomedical
           Engineering, 53(1), 21-27.
    .. [2] Darmon, D. (2016). Specific differential entropy rate estimation for continuous-valued time series.
           Entropy, 18(5), 190.

    """
    return matches.entropy_rate()


def log_match_ratio(matches_m: float, matches_m1: float) -> float:
    """Return ln(B / A) from B, the template matches of length m, and A, those of length m + 1.

    Without matches of length m + 1 the result is undefined: warn, and return inf, or NaN if nothing matched at all.

    """
    if matches_m1 > 0:
        return math.log(matches_m / matches_m1)
    result = math.inf if matches_m > 0 else math.nan
    warn(
        f"No templates of m + 1 samples match, so the entropy is {result}. Use a larger tolerance or a longer series.",
        RuntimeWarning,
    )
    return result


def match_blocks(
    x: FloatArray, length: int, tolerance: float, inclusive: bool = False
) -> tuple[IntArray | None, Iterator[Block]]:
    """Find the matching pairs of templates, block by block.

    Parameters
    ----------
    x : np.ndarray
        1D float series.
    length : int
        Template length L. Templates start at 0 .. len(x) - L.
    tolerance : float
        Two templates match at length k when every one of their first k values differs by
        less than the tolerance (or at most the tolerance, with inclusive=True).
    inclusive : bool, optional
        Use d <= tolerance instead of d < tolerance.

    Returns
    -------
    order : np.ndarray or None
        Template index of each row and column position used by the blocks (the sort order), or None
        when positions are template indices.
    blocks : iterator of (k, rows, cols, matches, count)
        For each block and length k = 1 .. L while any pair still matches: ``matches[r, c]`` is
        True when the templates at positions ``rows.start + r`` and ``cols.start + c`` match on their first k
        values. ``count`` is the number of True entries. Each matching pair of distinct templates is in exactly
        one block of rows and columns, with the row before the column. Pairs whose first values are too far apart
        to match may be in no block. The array is reused, so consume it before advancing the iterator.

    """
    n_win = len(x) - length + 1
    if n_win < 2:
        return None, iter(())
    if n_win >= BANDED_MIN_WINDOWS:
        windows = sliding_window_view(x, length)[:n_win]
        order = np.argsort(windows[:, 0], kind="stable")
        columns = [np.ascontiguousarray(windows[order, k]) for k in range(length)]
        blocks = band_blocks(columns[0], tolerance)
        starts, stops, ends = blocks
        band_pairs = float(np.sum((stops - starts) * (ends - starts - 1)))
        if band_pairs * length < BANDED_MAX_COST * n_win * (n_win - 1) / 2:
            return order, banded_blocks(columns, tolerance, blocks, inclusive)
    return None, dense_blocks(x, length, tolerance, inclusive)


def band_blocks(first: FloatArray, tolerance: float, block_size: int = 64) -> Bands:
    """Split the sorted first values into blocks of rows, and find where the column band of each block ends.

    Row p matches only columns p + 1 .. end - 1, where end is the position of the first value more than the
    tolerance above that of row p. A block takes the end of its last row, which covers all its rows.

    Returns
    -------
    starts, stops, ends : np.ndarray
        Rows start .. stop - 1 of a block are compared with columns start + 1 .. end - 1.

    """
    n_win = len(first)
    # a superset of the band: the slack covers rounding in first + tolerance, the exact test decides
    slack = 4 * np.finfo(float).eps * (float(np.max(np.abs(first))) + tolerance)
    band_end = np.searchsorted(first, first + (tolerance + slack), side="right")
    starts = np.arange(0, n_win - 1, block_size)
    stops = np.minimum(starts + block_size, n_win - 1)
    ends = np.maximum(band_end[stops - 1], starts + 1)
    return starts, stops, ends


def banded_blocks(columns: list[FloatArray], tolerance: float, blocks: Bands, inclusive: bool) -> Iterator[Block]:
    """Yield the matches of templates sorted by their first value, comparing only the band."""
    compare = np.less_equal if inclusive else np.less
    starts, stops, ends = blocks
    rows_max = int(np.max(stops - starts))
    width_max = int(np.max(ends - starts - 1))
    if width_max <= 0:
        return

    size = rows_max * width_max
    diff_buf, hit_buf, cur_buf = np.empty(size), np.empty(size, dtype=np.bool_), np.empty(size, dtype=np.bool_)
    # triu[r, c] is True when c >= r, i.e. when column position start + 1 + c comes after row position start + r
    triu = np.triu(np.ones((rows_max, rows_max), dtype=np.bool_))

    for start, stop, end in zip(starts.tolist(), stops.tolist(), ends.tolist(), strict=True):
        rows, width = stop - start, end - start - 1
        if width <= 0:
            continue
        diff = diff_buf[: rows * width].reshape(rows, width)
        hit = hit_buf[: rows * width].reshape(rows, width)
        cur = cur_buf[: rows * width].reshape(rows, width)
        row_range, col_range = slice(start, stop), slice(start + 1, end)

        # cur[r, c]: positions start + r and start + 1 + c match on every value compared so far
        for k, column in enumerate(columns):
            np.subtract(column[start:stop, None], column[None, start + 1 : end], out=diff)
            np.abs(diff, out=diff)
            if k == 0:
                compare(diff, tolerance, out=cur)
                sq = min(rows - 1, width)
                if sq > 0:
                    cur[:, :sq] &= triu[:rows, :sq]  # each unordered pair once, no self-matches
            else:
                compare(diff, tolerance, out=hit)
                cur &= hit
            count = operator.index(np.count_nonzero(cur))
            if count == 0:
                break
            yield k + 1, row_range, col_range, cur, count


def dense_blocks(
    x: FloatArray, length: int, tolerance: float, inclusive: bool, chunk_size: int = 32
) -> Iterator[Block]:
    """Yield the matches of all pairs of templates, comparing every pair once."""
    compare = np.less_equal if inclusive else np.less
    n_win = len(x) - length + 1

    # triu_full[r, c] is True when c >= r, i.e. when the second window starts after the first
    triu_full = np.triu(np.ones((chunk_size + length - 1,) * 2, dtype=np.bool_))

    # windows start .. end - 1 (rows) are compared with all later windows (columns)
    for start in range(0, n_win - 1, chunk_size):
        end = min(start + chunk_size, n_win - 1)
        b_len = end - start
        w_len = n_win - start - 1
        row_range, col_range = slice(start, end), slice(start + 1, n_win)

        # B[r, c] is True when |x[start + r] - x[start + 1 + c]| is within the tolerance. Entry (r + t, c + t)
        # is then the match of the pair (start + r, start + 1 + c) at offset t inside the windows
        diff = np.subtract(x[start : end + length - 1, None], x[None, start + 1 :])
        np.abs(diff, out=diff)
        B = compare(diff, tolerance)

        # keep only pairs whose second window starts after the first (no self- or double-matches)
        sq = min(b_len + length - 2, B.shape[1])
        if sq > 0:
            B[:, :sq] &= triu_full[: B.shape[0], :sq]

        cur = B[:b_len, :w_len].copy()
        # extend the matches one value at a time; `cur` can only shrink
        for k in range(1, length + 1):
            if k > 1:
                cur &= B[k - 1 : b_len + k - 1, k - 1 : w_len + k - 1]
            count = operator.index(np.count_nonzero(cur))
            if count == 0:
                break
            yield k, row_range, col_range, cur, count


def count_matches(x: FloatArray, length: int, tolerance: float, inclusive: bool = False) -> FloatArray:
    """Count matching unordered pairs of distinct templates, for each length.

    Returns
    -------
    counts : np.ndarray
        counts[k] is the number of matching pairs on the first k values, k = 1 .. length (counts[0] is 0).

    """
    counts = np.zeros(length + 1)
    _, blocks = match_blocks(x, length, tolerance, inclusive)
    # A difference that overflows to inf is rightly no match. The blocks are computed inside this loop, and setting the
    # error state here costs less than setting it for each block.
    with np.errstate(over="ignore"):
        for k, _rows, _cols, _matches, count in blocks:
            counts[k] += count
    return counts


def count_matches_per_template(x: FloatArray, length: int, tolerance: float, inclusive: bool = False) -> IntArray:
    """Count, for every template, the other templates it matches, for each length.

    Returns
    -------
    counts : np.ndarray
        Integer array of shape (length, n_templates): counts[k - 1, i] is the number of templates j != i that
        match template i on the first k values.

    """
    n_win = max(len(x) - length + 1, 0)
    counts = np.zeros((length, n_win), dtype=np.int64)
    order, blocks = match_blocks(x, length, tolerance, inclusive)
    with np.errstate(over="ignore"):  # as in `count_matches`
        for k, rows, cols, matches, _count in blocks:
            counts[k - 1, rows] += np.count_nonzero(matches, axis=1)
            counts[k - 1, cols] += np.count_nonzero(matches, axis=0)
    if order is not None:
        # positions refer to the sorted windows; put the counts back in window order
        unsorted = np.empty_like(counts)
        unsorted[:, order] = counts
        counts = unsorted
    return counts

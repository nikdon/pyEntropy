"""Patterns of the embedding vectors (windows) of a series: their codes, distribution and sequence in time.

A statistic of patterns gives each window a code and counts the codes with `pattern_distribution`. Dispersion and slope
patterns first turn samples into symbols and then code each window of symbols with `window_codes`. Ordinal patterns use
`lehmer_codes` in ``pyentrp.measures.permutation``. `PatternSequence` keeps the codes in time order.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable  # noqa: TC003 - runtime annotation
from dataclasses import dataclass
from functools import partial

import numpy as np

from pyentrp._common.signal import time_delay_embedding
from pyentrp._common.validation import FloatArray, IntArray, freeze, settle
from pyentrp.distributions.distribution import BINCOUNT_MAX_PATTERNS, Distribution, DistributionKind


def _pattern_space_fits(n_symbols: int, length: int) -> bool:
    """Return True if every base-n_symbols pattern ID fits in a signed 64-bit integer."""
    bits = length * math.log2(n_symbols)
    return bits <= 62 or (bits < 64 and n_symbols**length <= 2**63)


def window_codes(symbols: IntArray, n_symbols: int, length: int, delay: int) -> IntArray:
    """Return the pattern of every window of `length` symbols taken `delay` apart.

    The symbols are 0 .. n_symbols - 1. A pattern is an integer ID, or a row of symbols with the dtype of `symbols`
    if the IDs would overflow.

    """
    if not _pattern_space_fits(n_symbols, length):
        return time_delay_embedding(symbols, m=length, delay=delay)

    # Each outcome is represented as a base-n_symbols integer.
    n_win = len(symbols) - (length - 1) * delay
    ids = symbols[:n_win].astype(np.int64)
    for k in range(1, length):
        step = k * delay
        ids *= n_symbols
        ids += symbols[step : step + n_win]
    return ids


@dataclass(frozen=True, slots=True, init=False, eq=False)
class PatternSequence:
    """The pattern of every window of a series, in time order, with the weights and settings.

    Window i starts at sample i.

    Attributes
    ----------
    codes : np.ndarray
        The pattern of every window: a canonical integer ID, or a row of integer symbols when the pattern space is
        too large for integer IDs.
    weights : np.ndarray or None
        The weight of every window, or None if each window counts once.
    m : int
        Embedding dimension: the length of a window in samples, which are taken `delay` apart. For ordinal patterns it
        is their order.
    delay : int
        Number of samples between consecutive points of a window.
    total_outcomes : int
        Number of possible patterns.
    outcome_space : tuple
        The definition of the patterns. Pooling distributions with a different `outcome_space` raises ValueError.

    """

    codes: IntArray
    weights: FloatArray | None
    m: int
    delay: int
    total_outcomes: int
    outcome_space: tuple[object, ...]

    def __init__(self) -> None:
        """Raise TypeError: the encode method of a statistic makes instances."""
        raise TypeError("Obtain a PatternSequence from the encode method of a statistic of patterns.")

    @classmethod
    def _from_encoded(
        cls,
        codes: IntArray,
        weights: FloatArray | None,
        *,
        m: int,
        delay: int,
        total_outcomes: int,
        outcome_space: tuple[object, ...],
    ) -> PatternSequence:
        result = object.__new__(cls)
        # The encoders own these arrays. Overflow row codes are already a
        # read-only sliding window view over a locally allocated symbol array.
        settle(
            result,
            codes=freeze(codes),
            weights=None if weights is None else freeze(weights),
            m=m,
            delay=delay,
            total_outcomes=total_outcomes,
            outcome_space=outcome_space,
        )
        return result

    def __reduce__(self) -> tuple[Callable[..., PatternSequence], tuple[object, ...]]:
        """Pickle the codes, weights and settings, and rebuild the sequence from them."""
        # rebuild, because unpickled arrays would be writable
        rebuild = partial(
            type(self)._from_encoded,
            m=self.m,
            delay=self.delay,
            total_outcomes=self.total_outcomes,
            outcome_space=self.outcome_space,
        )
        return rebuild, (self.codes, self.weights)

    def distribution(self) -> Distribution:
        """Count pattern occurrences or aggregate their weights by outcome."""
        return pattern_distribution(self.codes, self.weights, self.total_outcomes, self.outcome_space)


def pattern_distribution(
    codes: IntArray, weights: FloatArray | None, total_outcomes: int, outcome_space: tuple[object, ...]
) -> Distribution:
    """Return the distribution of window codes: their counts, or the sum of the weights of each code."""
    kind = DistributionKind.COUNTS if weights is None else DistributionKind.WEIGHTS
    if codes.ndim == 1 and total_outcomes <= min(BINCOUNT_MAX_PATTERNS, max(256, 4 * len(codes))):
        values = np.bincount(codes, weights=weights, minlength=total_outcomes)
        observed = operator.index(np.count_nonzero(values))
        if weights is not None and observed < total_outcomes:
            # a pattern with zero weight was still observed
            observed = operator.index(np.count_nonzero(np.bincount(codes, minlength=total_outcomes)))
        return Distribution._from_owned(values, kind, None, total_outcomes, observed, outcome_space)
    axis = 0 if codes.ndim == 2 else None
    if weights is None:
        outcomes, values = np.unique(codes, axis=axis, return_counts=True)
    else:
        outcomes, inverse = np.unique(codes, axis=axis, return_inverse=True)
        values = np.bincount(inverse.ravel(), weights=weights)
    return Distribution._from_owned(values, kind, outcomes, total_outcomes, len(outcomes), outcome_space)

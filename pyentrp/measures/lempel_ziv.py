"""Lempel-Ziv complexity, from the number of new phrases in a sequence of symbols.

`lempel_ziv_complexity` is the measure, and `lempel_ziv_phrases` counts the phrases of a list of symbols.
"""

from __future__ import annotations

import math
from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.validation import check_choice, validate_series

Symbolization = Literal["median", "mean", "none"]


def lempel_ziv_phrases(symbols: list[int]) -> int:
    """Count the phrases of the Lempel-Ziv (1976) parsing of a sequence of symbols, in O(n).

    Each new phrase is the shortest substring starting where the previous one ended that cannot be
    copied from the text before its last character (Kaspar & Schuster 1987). Whether the current phrase
    can still be copied is answered by a suffix automaton of the text read so far, extended one symbol
    at a time.

    """
    transitions: list[dict[int, int]] = [{}]
    link = [-1]
    longest = [0]
    last = 0
    state, matched = 0, 0  # automaton state of the current phrase so far, and its length
    phrases = 0
    for c in symbols:
        target = transitions[state].get(c)
        if target is None:  # the phrase cannot be copied any more: it ends here
            phrases += 1
            state, matched = 0, 0
        else:
            state, matched = target, matched + 1

        # add c to the automaton (standard online construction)
        new = len(longest)
        transitions.append({})
        longest.append(longest[last] + 1)
        link.append(0)
        p = last
        while p != -1 and c not in transitions[p]:
            transitions[p][c] = new
            p = link[p]
        if p != -1:
            q = transitions[p][c]
            if longest[p] + 1 == longest[q]:
                link[new] = q
            else:
                clone = len(longest)
                transitions.append(dict(transitions[q]))
                longest.append(longest[p] + 1)
                link.append(link[q])
                while p != -1 and transitions[p].get(c) == q:
                    transitions[p][c] = clone
                    p = link[p]
                link[q] = link[new] = clone
        last = new
        # a split may have moved the current phrase to a shorter (cloned) state
        while matched and longest[link[state]] >= matched:
            state = link[state]
    return phrases + (1 if matched else 0)


def lempel_ziv_complexity(
    time_series: ArrayLike,
    *,
    symbolize: Symbolization = "median",
    normalize: bool = True,
) -> float:
    """Calculate Lempel-Ziv complexity (LZ76) from the number of new phrases in the symbol sequence.

    The series is turned into symbols and parsed into the phrases of Lempel & Ziv (1976). Each phrase
    starts where the previous one ended and is the shortest substring that does not occur in the sequence
    before its last symbol. The number of phrases grows with the amount of new patterns, so it is higher
    for more random sequences.

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of finite values.
    symbolize : {"median", "mean", "none"}, default="median"
        Binarize at the median or the mean (values above it are 1), or use the values themselves as
        symbols (for data that are already symbolic).
    normalize : bool, default=True
        If True, return c * log_k(n) / n for n symbols from an alphabet of k, which is close to 1 for a random
        sequence. If False, return the number of phrases c.

    Returns
    -------
    lzc : float
        Normalized complexity, or the number of phrases. A single-symbol alphabet gives 0.0 when
        normalized. Its raw count is 1 for a single sample and 2 for a longer series.

    Raises
    ------
    ValueError
        If symbolize is unknown, or time_series is empty, not 1D or contains non-finite values.

    References
    ----------
    .. [1] Lempel, A., & Ziv, J. (1976). On the complexity of finite sequences. IEEE Transactions on
           Information Theory, 22(1), 75-81.
    .. [2] Kaspar, F., & Schuster, H. G. (1987). Easily calculable measure for the complexity of
           spatiotemporal patterns. Physical Review A, 36(2), 842-848.

    Examples
    --------
    >>> lempel_ziv_complexity([0, 0, 0, 1, 1, 0, 1, 0, 1, 1], symbolize="none", normalize=False)
    4.0

    """
    check_choice("symbolize", symbolize, get_args(Symbolization))
    x = validate_series(time_series, keep_integer=symbolize == "none")
    if len(x) == 0:
        raise ValueError("time_series must not be empty.")

    if symbolize == "none":
        symbols = np.unique(x, return_inverse=True)[1].ravel()
    else:
        threshold = np.median(x) if symbolize == "median" else np.mean(x)
        symbols = (x > threshold).astype(np.int64)
    # Labels are contiguous, but a rounded mean can encode every sample as 1.
    alphabet = np.ptp(symbols) + 1
    if normalize and alphabet == 1:
        return 0.0
    phrases = lempel_ziv_phrases(symbols.tolist())
    if not normalize:
        return float(phrases)
    n = len(symbols)
    return phrases * math.log(n, alphabet) / n

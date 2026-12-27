import math
import unittest
import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import pyentrp as pe
from pyentrp._common.validation import InsufficientDataError
from pyentrp.measures.sample import count_template_matches
from pyentrp.template_matching import search
from pyentrp.template_matching.search import band_blocks, banded_blocks, dense_blocks
from tests._entropy_test_data import RANDOM_TIME_SERIES, TS_SAMPLE_ENTROPY
from tests._template_match_reference import _brute_match_counts


class TestSampleEntropy(unittest.TestCase):
    def test_sample_entropy(self):
        """Calculate sample entropy for deterministic input."""
        ts = TS_SAMPLE_ENTROPY
        value = pe.sample_entropy(ts, m=3, tolerance=0.2 * np.std(ts))
        self.assertIs(type(value), float)
        np.testing.assert_allclose(value, 1.79175947)

    def test_log_ratio_of_match_counts_for_every_template_length(self):
        """Give the entropy of each template length as the log ratio of consecutive match counts."""
        ts = TS_SAMPLE_ENTROPY
        counts = count_template_matches(ts, 4, 0.2 * np.std(ts))
        np.testing.assert_allclose(
            np.log(counts[:-1] / counts[1:]), np.array([2.26881823, 2.11119024, 2.33537492, 1.79175947])
        )

    def test_default_tolerance_is_a_fifth_of_the_standard_deviation(self):
        """Resolve the default tolerance on the series."""
        x = RANDOM_TIME_SERIES
        self.assertEqual(pe.sample_entropy(x), pe.sample_entropy(x, m=2, tolerance=0.2 * np.std(x)))

    def test_constant_series_is_zero_for_any_positive_tolerance(self):
        """Match every pair of a constant series, so the default tolerance gives +0.0 without a warning."""
        constant = np.full(60, 3.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            default = pe.sample_entropy(constant, m=2)
        self.assertEqual(default, 0.0)
        self.assertEqual(math.copysign(1.0, default), 1.0)
        for tolerance in (1e-9, 0.5, 100.0):
            self.assertEqual(pe.sample_entropy(constant, m=2, tolerance=tolerance), default)

    def test_no_matching_template_warns_once(self):
        """Return inf for no match of length m + 1 and NaN for none of length m, with one warning each."""
        ascending = [1.0, 10.0, 100.0, 1000.0, 10000.0]
        for x, m, expected in ((ascending, 0, np.inf), (ascending, 1, np.nan), ([1.0, 1.0, 5.0, 9.0], 1, np.inf)):
            with self.subTest(m=m), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                value = pe.sample_entropy(x, m=m, tolerance=0.01)
            np.testing.assert_array_equal(value, expected)
            self.assertEqual([w.category for w in caught], [RuntimeWarning])
            self.assertEqual(caught[0].filename, __file__)


class TestTemplateMatches(unittest.TestCase):
    def test_count_template_matches(self):
        """Count matching templates at each template length."""
        ts = [1, 2, 1, 2, 1]
        matches = count_template_matches(ts, sample_length=2, tolerance=0.5)
        np.testing.assert_array_equal(matches, np.array([10.0, 2.0, 2.0]))

    def test_count_template_matches_unsigned_input(self):
        """Do not wrap differences around for unsigned integer input."""
        expected = np.array([10.0, 6.0, 6.0])
        as_float = count_template_matches(np.array([3, 4, 3, 4, 3], dtype=float), 2, 1.5)
        as_uint = count_template_matches(np.array([3, 4, 3, 4, 3], dtype=np.uint8), 2, 1.5)
        np.testing.assert_array_equal(as_float, expected)
        np.testing.assert_array_equal(as_uint, expected)

    def test_count_template_matches_agrees_with_brute_force(self):
        """Match a brute-force count of the matches of length m and m + 1."""
        local_rng = np.random.default_rng(7)
        series = local_rng.standard_normal(60)
        for sample_length in (1, 2, 3):
            tol = 0.5
            counts = count_template_matches(series, sample_length, tol)
            n_prefix, n_full = _brute_match_counts(series, sample_length, tol)
            self.assertEqual(counts[sample_length - 1], n_prefix)
            self.assertEqual(counts[sample_length], n_full)


def _both_strategies(x, sample_length, tolerance, inclusive=False):
    """Return the counts of the dense and of the banded strategy, forced."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    dense, banded = np.zeros(sample_length + 1), np.zeros(sample_length + 1)
    dense[0] = banded[0] = n * (n - 1) / 2
    n_win = n - sample_length + 1
    if n_win > 1:
        for k, _rows, _cols, _matches, count in dense_blocks(x, sample_length, tolerance, inclusive):
            dense[k] += count
        windows = sliding_window_view(x, sample_length)[:n_win]
        order = np.argsort(windows[:, 0], kind="stable")
        cols = [np.ascontiguousarray(windows[order, k]) for k in range(sample_length)]
        blocks = band_blocks(cols[0], tolerance)
        for k, _rows, _cols, _matches, count in banded_blocks(cols, tolerance, blocks, inclusive):
            banded[k] += count
    return dense, banded


class TestMatchingStrategies(unittest.TestCase):
    def test_banded_and_dense_give_identical_counts(self):
        """Give the same counts with both strategies, including ties, offsets and constant series."""
        rng = np.random.default_rng(11)
        for trial in range(240):
            n = int(rng.integers(0, 260))
            x = (
                rng.standard_normal(n),
                rng.integers(0, 4, n).astype(float),  # many exact ties
                np.round(rng.standard_normal(n), 1) + 1e6,  # large offset: rounding near the tolerance
                np.cumsum(rng.standard_normal(n)),
                np.full(n, 0.3),
                np.sin(np.arange(n) / 3.0),
            )[trial % 6]
            sample_length = int(rng.integers(1, 6))
            sd = float(np.std(x)) if n else 1.0
            tolerance = float(rng.choice([0.05, 0.1, 0.2, 0.5, 3.0])) * (sd if sd > 0 else 1.0)
            dense, banded = _both_strategies(x, sample_length, tolerance)
            with self.subTest(trial=trial, n=n, sample_length=sample_length, tolerance=tolerance):
                np.testing.assert_array_equal(banded, dense)
                np.testing.assert_array_equal(count_template_matches(x, sample_length, tolerance), dense)

    def test_tolerance_exactly_on_a_distance(self):
        """Keep the strict test d < tolerance when distances equal the tolerance (including after an offset)."""
        for offset in (0.0, 1e6, -1e9):
            x = offset + np.array([0.0, 0.1, 0.2, 0.3, 0.1, 0.0, 0.2, 0.3, 0.1, 0.2] * 20)
            for tolerance in (0.1, np.nextafter(0.1, 1.0), 0.2):
                dense, banded = _both_strategies(x, 3, tolerance)
                with self.subTest(offset=offset, tolerance=tolerance):
                    np.testing.assert_array_equal(banded, dense)

    def test_both_strategies_match_brute_force(self):
        """Agree with a brute-force count on the matches of length m and m + 1."""
        series = np.random.default_rng(3).standard_normal(150)
        for sample_length in (1, 2, 3, 4):
            for tolerance in (0.1, 0.3, 2.0):
                n_prefix, n_full = _brute_match_counts(series, sample_length, tolerance)
                for counts in _both_strategies(series, sample_length, tolerance):
                    self.assertEqual(counts[sample_length - 1], n_prefix)
                    self.assertEqual(counts[sample_length], n_full)

    def test_strategy_choice(self):
        """Use the banded search for typical tolerances on long series, and all pairs otherwise."""
        x = np.random.default_rng(0).standard_normal(2000)
        calls = []
        original = search.banded_blocks
        try:
            search.banded_blocks = lambda *a: calls.append("banded") or original(*a)
            count_template_matches(x, 3, 0.2 * np.std(x))
            count_template_matches(x, 3, 2.0 * np.std(x))
            count_template_matches(x[:300], 3, 0.2 * np.std(x))
        finally:
            search.banded_blocks = original
        self.assertEqual(calls, ["banded"])


class TestSampleEntropyValidation(unittest.TestCase):
    def test_no_warning_for_differences_that_overflow(self):
        """A difference of inf is no match, so very large values give the same result without a warning."""
        for n in (80, 600):
            x = np.random.default_rng(0).standard_normal(n)
            with self.subTest(n=n), np.errstate(over="raise"):
                self.assertEqual(pe.sample_entropy(x * 4e307, m=1), pe.sample_entropy(x, m=1))
                self.assertEqual(pe.approximate_entropy(x * 4e307, m=1), pe.approximate_entropy(x, m=1))
        alternating = np.tile([1.0, -1.0], 20)
        with np.errstate(over="raise"):
            self.assertEqual(
                pe.approximate_entropy(alternating * 1e308, tolerance=1.0),
                pe.approximate_entropy(alternating * 4, tolerance=1.0),
            )
            self.assertEqual(pe.slope_entropy(alternating * 1e308), pe.slope_entropy(alternating * 100))

    def test_invalid_values(self):
        """Reject bad lengths, tolerances and non-finite data with ValueError."""
        ts = TS_SAMPLE_ENTROPY
        self.assertRaises(ValueError, pe.sample_entropy, ts, m=-1)
        self.assertRaises(ValueError, pe.sample_entropy, ts, m=1, tolerance=-1.0)
        self.assertRaises(ValueError, pe.sample_entropy, ts, m=1, tolerance=0.0)
        self.assertRaises(ValueError, pe.sample_entropy, ts, m=1, tolerance=np.nan)
        self.assertRaises(ValueError, pe.sample_entropy, [*ts, np.nan], m=1)
        self.assertRaises(ValueError, pe.sample_entropy, np.ones((5, 5)), m=1)

    def test_series_shorter_than_m_plus_two_is_insufficient(self):
        """Raise InsufficientDataError, a ValueError, unless a pair of (m + 1)-templates exists."""
        for x, m in (([], 0), ([1.0], 0), ([1.0, 2.0, 3.0], 2), ([1.0, 2.0, 3.0, 4.0, 5.0], 4)):
            with self.subTest(n=len(x), m=m):
                self.assertRaises(InsufficientDataError, pe.sample_entropy, x, m=m)
        self.assertEqual(pe.sample_entropy([1.0, 2.0, 1.0, 2.0], m=2, tolerance=1.5), 0.0)

    def test_integer_parameter_must_be_an_integer(self):
        """Reject a non-integer m with TypeError."""
        self.assertRaises(TypeError, pe.sample_entropy, TS_SAMPLE_ENTROPY, m=1.0)

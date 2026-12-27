import unittest

import numpy as np

import pyentrp as pe
from pyentrp._common.validation import check_integer, validate_series
from tests._entropy_test_data import TIME_SERIES


class TestValidationHelpers(unittest.TestCase):
    def test_validate_series_returns_float_array(self):
        """Convert list and integer input to a 1D float array."""
        out = validate_series([1, 2, 3])
        self.assertEqual(out.dtype, np.float64)
        self.assertEqual(out.shape, (3,))

    def test_validate_series_rejects_bad_shape_and_values(self):
        """Reject multi-dimensional and non-finite input."""
        self.assertRaises(ValueError, validate_series, np.zeros((3, 3)))
        self.assertRaises(ValueError, validate_series, [1.0, np.nan])
        self.assertRaises(ValueError, validate_series, [1.0, np.inf])
        self.assertRaises(ValueError, validate_series, [1.0, -np.inf])

    def test_check_integer(self):
        """Accept Python and NumPy integers and return an int; reject floats by type, others by value."""
        for value in (3, np.int64(3), np.int32(3)):
            result = check_integer("x", value, 1)
            self.assertIs(type(result), int)
            self.assertEqual(result, 3)
        self.assertRaises(TypeError, check_integer, "x", 2.0, 1)
        self.assertRaises(TypeError, check_integer, "x", "2", 1)
        self.assertRaises(ValueError, check_integer, "x", 0, 1)
        self.assertRaises(ValueError, check_integer, "x", np.int64(-4), 1)
        self.assertRaises(ValueError, check_integer, "x", 5, 1, 4)
        self.assertEqual(check_integer("x", 4, 1, 4), 4)

    def test_small_numpy_integers_do_not_limit_series_length(self):
        """Use Python-size indices even when parameters come from a narrow integer array."""
        x = np.random.default_rng(42).normal(size=300)
        for func, params in (
            (pe.time_delay_embedding, {"m": 3, "delay": 65}),
            (pe.coarse_grain, {"scale": 2}),
            (pe.fuzzy_entropy, {"m": 2}),
            (pe.range_entropy, {"m": 2}),
            (pe.svd_entropy, {"m": 3}),
            (pe.slope_entropy, {"m": 3}),
        ):
            with self.subTest(func=func.__name__):
                narrow = {name: np.int8(value) for name, value in params.items()}
                np.testing.assert_allclose(func(x, **narrow), func(x, **params))
        np.testing.assert_array_equal(
            pe.multiscale(
                x, measure=pe.Measure(pe.TemplateMatching(m=np.int8(1)), pe.entropy_rate), scales=[1, 2, np.int8(3)]
            ),
            pe.multiscale(x, measure=pe.Measure(pe.TemplateMatching(m=1), pe.entropy_rate), scales=range(1, 4)),
        )
        self.assertEqual(
            pe.spectral_entropy(x, method="welch", nperseg=np.int8(64)),
            pe.spectral_entropy(x, method="welch", nperseg=64),
        )


class TestTimeDelayEmbedding(unittest.TestCase):
    def test_embedding(self):
        """Construct the expected embedded pattern space."""
        np.testing.assert_array_equal(
            pe.time_delay_embedding(TIME_SERIES, m=3, delay=2),
            np.array([[1, 1, 3], [1, 2, 4], [1, 3, 5]]),
        )

    def test_rejects_bad_parameters(self):
        """Reject zero or non-integer dimension and delay."""
        x = np.arange(5.0)
        self.assertRaises(ValueError, pe.time_delay_embedding, x, m=3, delay=0)
        self.assertRaises(ValueError, pe.time_delay_embedding, x, m=0, delay=1)
        self.assertRaises(TypeError, pe.time_delay_embedding, x, m=3, delay=1.0)

    def test_accepts_shortest_valid_series(self):
        """Accept a series with exactly delay * (m - 1) + 1 samples, and reject a shorter one."""
        np.testing.assert_array_equal(pe.time_delay_embedding([1, 2, 3], m=2, delay=2), [[1, 3]])
        self.assertRaises(ValueError, pe.time_delay_embedding, [1, 2], m=2, delay=2)
        self.assertRaises(ValueError, pe.time_delay_embedding, TIME_SERIES, m=20, delay=10)

    def test_too_short_series_gives_nan_in_a_multiscale_procedure(self):
        def windows(series):
            return pe.time_delay_embedding(series, m=3, delay=1).sum()

        self.assertRaises(pe.InsufficientDataError, pe.time_delay_embedding, [1, 2], m=3, delay=1)
        with self.assertWarns(RuntimeWarning):
            values = pe.multiscale(range(12), scales=[1, 6], func=windows)
        np.testing.assert_array_equal(values, [165.0, np.nan])

    def test_is_a_read_only_view_that_can_be_copied(self):
        """Share the memory of the series; a copy is writable."""
        x = np.arange(12.0)
        embedded = pe.time_delay_embedding(x, m=3, delay=3)
        self.assertTrue(np.shares_memory(embedded, x))
        self.assertFalse(embedded.flags.writeable)
        self.assertTrue(embedded.copy().flags.writeable)


class TestValidateSeriesKeepInteger(unittest.TestCase):
    def test_keep_integer_preserves_integer_dtype(self):
        """Return integer input unchanged with keep_integer=True, and float input as float."""
        for dtype in (np.int64, np.int32, np.uint64):
            out = validate_series(np.array([1, 2, 3], dtype=dtype), keep_integer=True)
            self.assertEqual(out.dtype, dtype)
        self.assertEqual(validate_series([2**53 + 1], keep_integer=True)[0], 2**53 + 1)
        self.assertEqual(validate_series([1.5, 2.0], keep_integer=True).dtype, np.float64)
        self.assertEqual(validate_series([True, False], keep_integer=True).dtype, np.float64)

    def test_keep_integer_still_validates(self):
        """Reject non-1D integer input and non-finite float input with keep_integer=True."""
        self.assertRaises(ValueError, validate_series, np.zeros((2, 2), dtype=np.int64), keep_integer=True)
        self.assertRaises(ValueError, validate_series, [1.0, np.nan], keep_integer=True)

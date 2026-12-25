import unittest

import numpy as np

import pyentrp as pe
from tests._entropy_test_data import SHANNON_ENTROPY, TIME_SERIES, TIME_SERIES_STRING


class TestEntropy(unittest.TestCase):
    def test_shannon_entropy_string(self):
        """Calculate Shannon entropy for a string-valued time series."""
        np.testing.assert_allclose(pe.shannon_entropy(TIME_SERIES_STRING), SHANNON_ENTROPY, rtol=1e-5)

    def test_shannon_entropy_numerical(self):
        """Calculate Shannon entropy for a numerical time series."""
        np.testing.assert_allclose(pe.shannon_entropy(TIME_SERIES), SHANNON_ENTROPY, rtol=1e-5)


class TestShannonEdgeCases(unittest.TestCase):
    def test_returns_python_float(self):
        """Return a built-in float for both numeric and string input."""
        self.assertIs(type(pe.shannon_entropy(TIME_SERIES)), float)
        self.assertIs(type(pe.shannon_entropy(TIME_SERIES_STRING)), float)

    def test_single_symbol_is_positive_zero(self):
        """Return +0.0 (not -0.0) when only one symbol occurs."""
        for data in ([5, 5, 5], "aaa"):
            value = pe.shannon_entropy(data)
            self.assertEqual(value, 0.0)
            self.assertEqual(np.copysign(1.0, value), 1.0)

    def test_empty_input_is_rejected(self):
        """Raise ValueError for empty input instead of returning -0.0."""
        self.assertRaises(ValueError, pe.shannon_entropy, [])
        self.assertRaises(ValueError, pe.shannon_entropy, "")

    def test_bytes_are_counted_like_a_string(self):
        """Count the bytes, which NumPy would take for one value."""
        for data in ("aabb", "abcabcd"):
            self.assertEqual(pe.shannon_entropy(data.encode()), pe.shannon_entropy(data))
        self.assertRaises(ValueError, pe.shannon_entropy, b"")

    def test_input_that_is_not_a_sequence_is_rejected(self):
        """Raise TypeError instead of counting the object itself as the only symbol."""
        for data in (iter([1, 1, 2]), map(int, "112"), {"a": 1, "b": 2}.values(), {1, 2, 3}, 5, None, np.array(5)):
            with self.subTest(type=type(data).__name__):
                with self.assertRaisesRegex(TypeError, "must be a sequence of values"):
                    pe.shannon_entropy(data)

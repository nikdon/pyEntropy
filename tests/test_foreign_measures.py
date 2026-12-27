"""The behavior that multiscale analysis with measures of other libraries relies on.

CI does not install those libraries, so small functions that behave the same way stand in for them.
"""

import math
import unittest
import warnings
from functools import partial

import numpy as np

import pyentrp as pe

X = np.random.default_rng(42).standard_normal(1000)
TOL = float(0.2 * np.std(X))
METHODS = (pe.multiscale, pe.composite_multiscale, pe.hierarchical)


def profile(method, series, extent, **options):
    if method is pe.hierarchical:
        return method(series, depth=extent, **options)
    return method(series, scales=range(1, extent + 1), **options)


def other_sample_entropy(x, order=2, tolerance=None, inclusive=False):
    """Sample entropy as other libraries compute it: the default tolerance comes from the series received.

    With `inclusive`, a distance equal to the tolerance is a match, as in NeuroKit2 and EntropyHub.
    """
    if tolerance is None:
        tolerance = 0.2 * np.std(x)
    count = len(x) - order
    matches = []
    for length in (order, order + 1):
        total = 0
        if count > 1:
            windows = np.lib.stride_tricks.sliding_window_view(x, length)[:count]
            for i in range(count - 1):
                distance = np.max(np.abs(windows[i + 1 :] - windows[i]), axis=1)
                total += np.sum(distance <= tolerance if inclusive else distance < tolerance)
        matches.append(total)
    if matches[0] == 0:
        return math.nan
    return math.inf if matches[1] == 0 else -math.log(matches[1] / matches[0])


class TestReturnTypes(unittest.TestCase):
    def test_one_number_of_any_kind_needs_no_wrapper(self):
        for number in (2, np.float32(2), np.int64(2), np.array(2.0)):
            for method in METHODS:
                with self.subTest(method=method.__name__, type=type(number).__name__):
                    result = profile(method, X, 2, func=lambda s, number=number: number)
                    np.testing.assert_array_equal(result, np.full(len(result), 2.0))

    def test_containers_raise_and_a_wrapper_selects_one_number(self):
        cases = (
            (lambda s: (np.std(s), {"Dimension": 2}), lambda out: out[0]),
            (lambda s: (np.array([0.0, np.std(s)]), None), lambda out: out[0][-1]),
            (lambda s: np.array([0.0, np.std(s)]), lambda out: out[1]),
            (lambda s: {"key": np.std(s)}, lambda out: out["key"]),
        )
        for method in METHODS:
            expected = profile(method, X, 3, func=np.std)
            for i, (func, select) in enumerate(cases):
                with self.subTest(method=method.__name__, case=i):
                    self.assertRaises(TypeError, profile, method, X, 3, func=func)
                    result = profile(method, X, 3, func=lambda s, func=func, select=select: select(func(s)))
                    np.testing.assert_array_equal(result, expected)

    def test_callbacks_keep_integer_symbols_until_coarse_graining(self):
        symbols = np.arange(32, dtype=np.int16) % 3
        for method in METHODS:
            with self.subTest(method=method.__name__):
                result = profile(method, symbols, 2, func=lambda s: float(s.dtype == symbols.dtype))
                np.testing.assert_array_equal(result, [1.0, *np.zeros(len(result) - 1)])


class TestParameters(unittest.TestCase):
    def test_unknown_keywords_raise_unless_the_function_takes_any(self):
        def strict(s, order=2):
            return order

        def lenient(s, order=2, **kwargs):
            return order

        for method in METHODS:
            with self.subTest(method=method.__name__):
                self.assertRaisesRegex(TypeError, "ordr", profile, method, X, 2, func=partial(strict, ordr=3))
                self.assertEqual(profile(method, X, 2, func=partial(lenient, ordr=3))[0], 2.0)

    def test_partial_passes_names_that_the_multiscale_function_uses_itself(self):
        def func(s, scale=0, depth=0, coarse_graining=0, measure=0, time_series=0):
            return scale + depth + coarse_graining + measure + time_series

        wrapped = partial(func, scale=1, depth=2, coarse_graining=3, measure=4, time_series=5)
        for method in METHODS:
            with self.subTest(method=method.__name__):
                result = profile(method, X, 2, func=wrapped)
                np.testing.assert_array_equal(result, np.full(len(result), 15.0))


class TestTolerance(unittest.TestCase):
    def test_default_of_another_function_follows_each_series_even_with_partial(self):
        expected = [other_sample_entropy(pe.coarse_grain(X, scale=k)) for k in (1, 2, 3)]
        for func in (other_sample_entropy, partial(other_sample_entropy, order=2)):
            np.testing.assert_allclose(pe.multiscale(X, func=func, scales=[1, 2, 3]), expected, rtol=1e-12)
        self.assertGreater(
            expected[2] - pe.multiscale(X, measure=pe.Measure(pe.TemplateMatching(), pe.entropy_rate), scales=[3])[0],
            0.3,
        )

    def test_fixed_tolerance_reproduces_the_curves_of_the_package(self):
        fixed = partial(other_sample_entropy, order=2, tolerance=TOL)
        for method in METHODS:
            with self.subTest(method=method.__name__):
                # without a tolerance, the package takes it from the whole series, also for the cut tree
                np.testing.assert_allclose(
                    profile(method, X, 3, func=fixed),
                    profile(method, X, 3, measure=pe.Measure(pe.TemplateMatching(), pe.entropy_rate)),
                    rtol=1e-12,
                )

    def test_inclusive_comparison_needs_the_next_smaller_tolerance_on_repeated_values(self):
        x = np.round(2 * X[:256])
        below = np.nextafter(1.0, 0)
        for method in METHODS:
            with self.subTest(method=method.__name__):
                expected = profile(
                    method, x, 3, measure=pe.Measure(pe.TemplateMatching(tolerance=1.0), pe.entropy_rate)
                )
                inclusive = partial(other_sample_entropy, inclusive=True)
                self.assertFalse(np.allclose(profile(method, x, 3, func=partial(inclusive, tolerance=1.0)), expected))
                np.testing.assert_allclose(
                    profile(method, x, 3, func=partial(inclusive, tolerance=below)), expected, rtol=1e-12
                )


class TestShortSeries(unittest.TestCase):
    def test_any_exception_ends_the_whole_call(self):
        for error in (ValueError, AssertionError, IndexError, ZeroDivisionError):

            def func(s, error=error):
                if len(s) < 100:
                    raise error("too short")
                return 0.0

            for method in METHODS:
                with self.subTest(method=method.__name__, error=error.__name__):
                    self.assertRaises(error, profile, method, X[:256], 4, func=func)

    def test_nan_and_infinite_values_stay_in_the_result_without_a_warning(self):
        for value in (math.nan, math.inf, -math.inf):
            for method in (pe.multiscale, pe.composite_multiscale):
                with self.subTest(method=method.__name__, value=value), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    result = profile(method, X[:40], 5, func=lambda s, value=value: value if len(s) < 9 else 0.0)
                    np.testing.assert_array_equal(result, [0.0, 0.0, 0.0, 0.0, value])

    def test_one_nan_among_the_offset_series_makes_the_composite_value_nan(self):
        def func(s):
            return math.nan if s[0] == 1.5 else 0.0  # only the second series of scale 2 starts at 1.5

        np.testing.assert_array_equal(pe.composite_multiscale(np.arange(20), func=func, scales=[1, 2]), [0.0, np.nan])


if __name__ == "__main__":
    unittest.main()

"""The deprecated 2.x API keeps the names, signatures and results of 2.3.0."""

import inspect
import math
import unittest
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

import pyentrp as pe
from pyentrp import entropy as ent
from tests._entropy_test_data import (
    PERM_ENTROPY_BANDT,
    RANDOM_TIME_SERIES,
    TIME_SERIES,
    TIME_SERIES_STRING,
    TS_SAMPLE_ENTROPY,
)

SINE = np.cos(np.linspace(0, 30, 100))

# the signature of 2.3.0 and the arguments of one call of every public function
FUNCTIONS = {
    "time_delay_embedding": ("(time_series, embedding_dimension, delay)", (SINE, 3, 2)),
    "util_pattern_space": ("(time_series, lag, dim)", (TIME_SERIES, 2, 3)),
    "util_granulate_time_series": ("(time_series, scale)", (SINE, 3)),
    "shannon_entropy": ("(time_series)", (TIME_SERIES,)),
    "sample_entropy": ("(time_series, sample_length, tolerance=None)", (SINE, 3)),
    "multiscale_entropy": ("(time_series, sample_length, tolerance=None, maxscale=None)", (SINE, 2, None, 3)),
    "permutation_entropy": ("(time_series, order=3, delay=1, normalize=False)", (SINE, 4, 2, True)),
    "multiscale_permutation_entropy": ("(time_series, m, delay, scale)", (SINE, 3, 2, 3)),
    "weighted_permutation_entropy": ("(time_series, order=2, delay=1, normalize=False)", (SINE, 3, 2, True)),
    "composite_multiscale_entropy": ("(time_series, sample_length, scale, tolerance=None)", (SINE, 3, 3)),
    "rcmse": ("(time_series, sample_length, scale, tolerance=None)", (SINE, 3, 3)),
    "fuzzy_entropy": ("(time_series, sample_length=2, tolerance=None, n=2)", (SINE, 3, None, 1)),
    "dispersion_entropy": (
        "(time_series, classes=3, order=3, delay=1, mapping='ncdf', normalize=False)",
        (SINE, 4, 2, 2, "linear", True),
    ),
}


def quietly(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings(action="ignore", category=DeprecationWarning):
        return function(*args, **kwargs)


class TestInterface(unittest.TestCase):
    def test_public_names(self):
        self.assertEqual(sorted(ent.__all__), sorted([*FUNCTIONS, "refined_composite_multiscale_entropy"]))
        self.assertIs(ent.refined_composite_multiscale_entropy, ent.rcmse)

    def test_signatures(self):
        for name, (expected, _) in FUNCTIONS.items():
            with self.subTest(name):
                parameters = inspect.signature(getattr(ent, name)).parameters.values()
                bare = [parameter.replace(annotation=parameter.empty) for parameter in parameters]
                self.assertEqual(str(inspect.Signature(bare)), expected)

    def test_normalize_takes_any_truthy_value(self):
        for function in (ent.permutation_entropy, ent.weighted_permutation_entropy):
            with self.subTest(function.__name__):
                self.assertEqual(quietly(function, SINE, normalize=1), quietly(function, SINE, normalize=True))

    def test_warns_once_at_the_caller_and_names_a_runnable_replacement(self):
        for name, (_, args) in FUNCTIONS.items():
            with self.subTest(name):
                function = getattr(ent, name)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = function(*args)
                (warning,) = caught
                self.assertIs(warning.category, DeprecationWarning)
                self.assertEqual(warning.filename, __file__)

                replacement = str(warning.message).split("``")[1]
                self.assertIn(replacement, function.__doc__)
                arguments = inspect.signature(function).bind(*args)
                arguments.apply_defaults()
                variables = dict(arguments.arguments)
                x = variables.pop("time_series")
                variables["r"] = 0.1 * np.std(x)  # the 2.x default tolerance of sample entropy
                new = eval(replacement, {"pe": pe, "np": np, "x": x, **variables})
                np.testing.assert_allclose(new, result[-1] if name == "sample_entropy" else result, rtol=1e-12)


class TestResults(unittest.TestCase):
    def assert_close(self, actual: Any, expected: Any, rtol: float = 1e-6) -> None:
        np.testing.assert_allclose(actual, expected, rtol=rtol)

    def test_series_utilities(self):
        pattern_space = quietly(ent.util_pattern_space, TIME_SERIES, 2, 3)
        np.testing.assert_array_equal(pattern_space, [[1, 1, 3], [1, 2, 4], [1, 3, 5]])
        self.assertEqual(pattern_space.dtype, np.float64)
        self.assertTrue(pattern_space.flags.writeable)
        self.assertRaises(ValueError, quietly, ent.util_pattern_space, TIME_SERIES, 0, 2)
        self.assertRaises(ValueError, quietly, ent.util_pattern_space, TIME_SERIES, 10, 20)
        np.testing.assert_array_equal(quietly(ent.time_delay_embedding, [1, 2, 3, 4], 2, 2), [[1, 3], [2, 4]])
        np.testing.assert_array_equal(quietly(ent.util_granulate_time_series, [1, 3, 5, 7, 9], 2), [2.0, 6.0])

    def test_shannon_entropy(self):
        for series in (TIME_SERIES, TIME_SERIES_STRING):
            entropy = quietly(ent.shannon_entropy, series)
            self.assertIsInstance(entropy, np.float64)
            self.assert_close(entropy, 2.12809, rtol=1e-5)

    def test_sample_entropy(self):
        entropies = quietly(ent.sample_entropy, TS_SAMPLE_ENTROPY, 4, 0.2 * np.std(TS_SAMPLE_ENTROPY))
        self.assert_close(entropies, [2.26881823, 2.11119024, 2.33537492, 1.79175947])

    def test_sample_entropy_without_matches(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            np.testing.assert_array_equal(quietly(ent.sample_entropy, np.ones(10), 2), [np.inf, np.nan])
            np.testing.assert_array_equal(quietly(ent.sample_entropy, [1.0], 1), [np.nan])

    def test_multiscale_entropy(self):
        entropies = quietly(ent.multiscale_entropy, RANDOM_TIME_SERIES, 4, maxscale=4)
        self.assert_close(entropies, [3.178054, 3.178054, 2.890372, 3.401197])

    def test_composite_multiscale_entropy(self):
        entropies = quietly(ent.composite_multiscale_entropy, SINE, sample_length=3, scale=3)
        self.assert_close(entropies, [0.33085424, 0.19283124, 0.94056984])

    def test_float32_multiscale_keeps_legacy_rounding(self):
        x = np.array([1, 1, 1, 1 + 2**-23, 1, 1], dtype=np.float32)
        blocks = quietly(ent.util_granulate_time_series, x, 2)
        self.assertEqual(blocks.dtype, x.dtype)
        np.testing.assert_array_equal(blocks, [1, 1, 1])
        self.assertEqual(quietly(ent.multiscale_permutation_entropy, x, 2, 1, 2)[1], 0.0)
        self.assertEqual(quietly(ent.multiscale_entropy, x, 1, 2**-24, 2)[1], 0.0)
        self.assertEqual(quietly(ent.composite_multiscale_entropy, x, 1, 2, 2**-24)[1], 0.0)

    def test_block_means_leave_out_masked_values(self):
        x = np.ma.array([1, 2, 99, 4, 5, 6], mask=[0, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(quietly(ent.util_granulate_time_series, x, 2), [1.5, 4.0, 5.5])
        np.testing.assert_array_equal(
            quietly(ent.util_granulate_time_series, np.ma.masked_invalid([1, np.nan, 3, 5]), 2), [1.0, 4.0]
        )

    def test_complex_block_means(self):
        x = np.array([1 + 1j, 3 + 3j, 5 + 0j, 7 + 2j])
        np.testing.assert_array_equal(quietly(ent.util_granulate_time_series, x, 2), [2 + 2j, 6 + 1j])

    def test_default_tolerance_leaves_out_masked_values(self):
        """As in 2.3.0, the standard deviation leaves out masked values, and the template matches do not."""
        x = np.ma.array(SINE, mask=False, copy=True)
        x[10] = 40.0
        x[10] = np.ma.masked
        radius = 0.1 * np.std(x)
        np.testing.assert_array_equal(
            quietly(ent.sample_entropy, x, 3), quietly(ent.sample_entropy, x.data, 3, tolerance=radius)
        )

    def test_functions_that_read_the_values_under_a_mask(self):
        x = np.ma.array(SINE, mask=np.arange(len(SINE)) % 9 == 0)
        for name in (
            "time_delay_embedding",
            "util_pattern_space",
            "permutation_entropy",
            "weighted_permutation_entropy",
            "rcmse",
            "fuzzy_entropy",
            "dispersion_entropy",
        ):
            arguments = FUNCTIONS[name][1][1:]
            with self.subTest(function=name):
                function = getattr(ent, name)
                np.testing.assert_array_equal(quietly(function, x, *arguments), quietly(function, x.data, *arguments))

    def test_shannon_entropy_counts_a_masked_value_as_a_symbol(self):
        x = np.ma.array([1, 2, 2, 1, 9], mask=[0, 0, 0, 0, 1])
        self.assert_close(quietly(ent.shannon_entropy, x), -(0.8 * math.log2(0.4) + 0.2 * math.log2(0.2)))

    def test_text_of_numbers(self):
        """The functions that converted to float in 2.3.0 still do."""
        numbers = [float(i % 7) for i in range(60)]
        text = [str(value) for value in numbers]
        for name in ("weighted_permutation_entropy", "rcmse", "fuzzy_entropy", "dispersion_entropy"):
            arguments = FUNCTIONS[name][1][1:]
            with self.subTest(function=name):
                function = getattr(ent, name)
                np.testing.assert_array_equal(
                    quietly(function, text, *arguments), quietly(function, numbers, *arguments)
                )

    def test_coarse_graining_functions_take_a_column(self):
        """Read an (n, 1) column as one series, as 2.3.0 did."""
        calls = (
            lambda x: quietly(ent.util_granulate_time_series, x, 3),
            lambda x: quietly(ent.multiscale_entropy, x, 2, maxscale=3),
            lambda x: quietly(ent.composite_multiscale_entropy, x, 2, 3),
            lambda x: quietly(ent.multiscale_permutation_entropy, x, 3, 1, 3),
        )
        noise = np.random.default_rng(7).standard_normal(120)
        integers = np.random.default_rng(7).integers(0, 6, 120)
        for series in (noise, noise.astype(np.float32), integers):
            column = series[:, None]
            for call in calls:
                for given, same in ((column, series), (column.tolist(), series.tolist()), (column[:, None], series)):
                    np.testing.assert_array_equal(call(given), call(same), strict=True)
        for call in calls:
            self.assertRaises(ValueError, call, noise.reshape(60, 2))
            self.assertRaises(ValueError, call, noise[None, :])

    def test_rcmse(self):
        entropies = quietly(ent.rcmse, SINE, sample_length=3, scale=3)
        self.assert_close(entropies, [0.33085424, 0.19237189, 0.90078655])
        short = np.random.default_rng(42).random(40)
        with warnings.catch_warnings(action="ignore", category=RuntimeWarning):  # no matches at small scales
            entropies = quietly(ent.rcmse, short, sample_length=3, scale=4, tolerance=0.2 * np.std(short))
        self.assert_close(entropies[2:], [1.60943791, 1.38629436])

    def test_rcmse_without_matches(self):
        with self.assertWarns(RuntimeWarning) as caught:
            entropies = quietly(ent.rcmse, [1.0, 10.0, 100.0, 1000.0, 10000.0], 2, 1, tolerance=0.01)
        self.assertEqual(caught.filename, __file__)
        self.assertTrue(np.isnan(entropies).all())

    def test_permutation_entropies(self):
        x = PERM_ENTROPY_BANDT
        self.assert_close(quietly(ent.permutation_entropy, x, order=2), 0.918, rtol=1e-3)
        self.assert_close(quietly(ent.permutation_entropy, x), 1.522, rtol=1e-3)
        self.assert_close(quietly(ent.permutation_entropy, RANDOM_TIME_SERIES, normalize=True), 0.999, rtol=1e-3)
        self.assert_close(quietly(ent.weighted_permutation_entropy, x), 0.913, rtol=1e-3)
        self.assert_close(quietly(ent.weighted_permutation_entropy, x, order=3), 1.414, rtol=1e-3)
        entropies = quietly(ent.multiscale_permutation_entropy, TS_SAMPLE_ENTROPY, 3, 5, 2)
        np.testing.assert_array_equal(np.round(entropies, 4), [2.4699, 2.5649])

    def test_fuzzy_entropy(self):
        self.assert_close(quietly(ent.fuzzy_entropy, SINE), 0.60045352, rtol=1e-5)
        self.assertEqual(quietly(ent.fuzzy_entropy, np.ones(50)), 0.0)

    def test_dispersion_entropy(self):
        x = list(range(1, 11))
        self.assert_close(quietly(ent.dispersion_entropy, x, 3, 2), 4 / 3 * math.log2(3))
        self.assert_close(quietly(ent.dispersion_entropy, x, 3, 2, normalize=True), 2 / 3)
        self.assertEqual(quietly(ent.dispersion_entropy, [4] * 20), 0.0)

    def test_invalid_arguments(self):
        cases: list[tuple[type[Exception], Callable[..., Any], tuple[Any, ...], dict[str, Any]]] = [
            (ValueError, ent.rcmse, (TIME_SERIES, 2, 0), {}),
            (ValueError, ent.rcmse, ([1, 2], 3, 1), {}),
            (ValueError, ent.rcmse, (TIME_SERIES, 2, 1), {"tolerance": 0}),
            (TypeError, ent.rcmse, (TIME_SERIES, 2, True), {}),
            (ValueError, ent.fuzzy_entropy, (TIME_SERIES,), {"n": 0}),
            (TypeError, ent.fuzzy_entropy, (TIME_SERIES,), {"sample_length": True}),
            (TypeError, ent.dispersion_entropy, (TIME_SERIES,), {"order": False}),
            (TypeError, ent.dispersion_entropy, (TIME_SERIES,), {"mapping": 1}),
            (TypeError, ent.dispersion_entropy, (TIME_SERIES,), {"normalize": 1}),
            (ValueError, ent.dispersion_entropy, (TIME_SERIES,), {"mapping": "NCDF"}),
            (ValueError, ent.sample_entropy, (TIME_SERIES, 0), {}),
            (ValueError, ent.sample_entropy, (np.zeros((3, 3)), 2), {}),
            (ValueError, ent.multiscale_permutation_entropy, (TIME_SERIES, 3, 1, 4), {}),
        ]
        for error, function, args, kwargs in cases:
            with self.subTest(function=function.__name__, args=args, kwargs=kwargs):
                self.assertRaises(error, quietly, function, *args, **kwargs)


if __name__ == "__main__":
    unittest.main()

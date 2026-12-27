"""Measure and statistic, with statistics and functions that a user writes with the public names only."""

import pickle
import unittest
from collections import Counter
from dataclasses import dataclass
from functools import partial

import numpy as np

import pyentrp as pe


def signs(series):
    return pe.Distribution.from_counts(np.bincount((series >= 0).astype(np.intp), minlength=2))


def gini(distribution):
    p = distribution.probabilities
    return float(1 - p @ p)


@dataclass(frozen=True)
class NodeLengths:
    """A statistic with `fit` that records what it is given."""

    originals: list
    received: list

    def fit(self, original):
        self.originals.append(original.copy())

        def compute(derived):
            self.received.append(derived)
            return len(derived.series)

        return pe.FittedStatistic(compute, pool=sum)


class TestMeasure(unittest.TestCase):
    def test_measures_compare_by_their_parts(self):
        """Compare a partial by its function and arguments, and any other function by identity."""
        patterns = pe.OrdinalPatterns(order=3)

        def measure(functional):
            return pe.Measure(patterns, functional)

        self.assertEqual(measure(partial(pe.renyi, q=2)), measure(partial(pe.renyi, q=2)))
        self.assertEqual(hash(measure(partial(pe.renyi, q=2))), hash(measure(partial(pe.renyi, q=2))))
        self.assertNotEqual(measure(partial(pe.renyi, q=2)), measure(partial(pe.renyi, q=3)))
        self.assertNotEqual(measure(partial(pe.renyi, q=2)), measure(partial(pe.tsallis, q=2)))
        self.assertEqual(pe.Measure(partial(np.quantile, q=0.5), float), pe.Measure(partial(np.quantile, q=0.5), float))
        self.assertNotEqual(measure(lambda d: 0.0), measure(lambda d: 0.0))
        self.assertNotEqual(measure(pe.shannon), pe.shannon)

        named = {"H": pe.shannon, "C": pe.jensen_shannon_complexity}
        self.assertEqual(measure(named), measure(dict(reversed(named.items()))))
        self.assertEqual(hash(measure(named)), hash(measure(dict(reversed(named.items())))))
        self.assertNotEqual(measure(named), measure({"G": pe.shannon, "C": pe.jensen_shannon_complexity}))

    def test_parts_that_cannot_be_hashed(self):
        """Stay comparable, as a function or as a partial that holds an array."""

        class Unhashable:
            __hash__ = None

            def __call__(self, value):
                return 0.0

        function = Unhashable()
        for functional in (function, {"a": function}):
            first, second = (pe.Measure(np.asarray, functional) for _ in range(2))
            self.assertEqual(first, second)
            self.assertRaises(TypeError, hash, first)
        functional = partial(np.dot, np.ones(3))
        first, second = (pe.Measure(np.asarray, functional) for _ in range(2))
        self.assertEqual(first, second)
        self.assertNotEqual(first, pe.Measure(np.asarray, partial(np.dot, np.ones(3))))
        self.assertEqual(hash(first), hash(second))

    def test_a_statistic_class_is_rejected(self):
        """Say that a statistic is needed, not report a missing argument of `fit`."""
        message = "statistic must be a function"
        self.assertRaisesRegex(TypeError, message, pe.compute_statistic, [1, 2, 3], pe.OrdinalPatterns)
        self.assertRaisesRegex(TypeError, message, pe.Measure, pe.OrdinalPatterns, pe.shannon)

    def test_a_class_without_fit_is_a_function_of_a_series(self):
        self.assertEqual(pe.Measure(Counter, len)([1, 2, 2, 5]), 3.0)

    def test_a_statistic_and_a_function_are_independent(self):
        x = [-1, -1, -1, 1]
        self.assertEqual(pe.Measure(signs, gini)(x), 3 / 8)
        self.assertEqual(pe.Measure(signs, pe.shannon)(x), pe.shannon(pe.compute_statistic(x, signs)))
        self.assertEqual(pe.Measure(pe.OrdinalPatterns(order=2), gini)(x), 0)
        np.testing.assert_array_equal(pe.multiscale(x, scales=[1, 2], measure=pe.Measure(signs, gini)), [3 / 8, 0.5])

    def test_each_series_is_computed_once_for_all_functions(self):
        lengths = []

        def extract(series):
            lengths.append(len(series))
            return pe.compute_statistic(series, pe.OrdinalPatterns(order=2))

        measure = pe.Measure(extract, {"H": pe.shannon, "G": gini})
        x = np.random.default_rng(1).standard_normal(12)
        self.assertEqual(list(measure(x)), ["H", "G"])
        self.assertEqual(lengths, [12])
        for procedure, options, expected in (
            (pe.multiscale, {}, [6, 12]),
            (pe.composite_multiscale, {}, [6, 5, 12]),
            (pe.refined_composite_multiscale, {"pool": pe.mean_distribution}, [6, 5, 12]),
        ):
            with self.subTest(procedure=procedure.__name__):
                lengths.clear()
                result = procedure(x, scales=[2, 1], measure=measure, **options)
                self.assertEqual(lengths, expected)
                self.assertEqual(list(result), ["H", "G"])
                self.assertEqual(result["H"].shape, (2,))
        lengths.clear()
        pe.hierarchical(x, depth=2, measure=measure)
        self.assertEqual(lengths, [8, 4, 4])

    def test_named_results_equal_single_results(self):
        x = np.random.default_rng(2).standard_normal(50)
        statistic = pe.OrdinalPatterns(order=3)
        measure = pe.Measure(statistic, {"H": pe.shannon, "G": gini})
        result = pe.refined_composite_multiscale(x, scales=[1, 3], measure=measure)
        for name, function in (("H", pe.shannon), ("G", gini)):
            expected = pe.refined_composite_multiscale(x, scales=[1, 3], measure=pe.Measure(statistic, function))
            np.testing.assert_array_equal(result[name], expected)

    def test_changing_the_dict_afterwards_has_no_effect(self):
        functions = {"H": pe.shannon}
        measure = pe.Measure(pe.OrdinalPatterns(order=2), functions)
        functions["G"] = gini
        functions["H"] = gini
        self.assertEqual(measure.names, ("H",))
        self.assertEqual(measure([1, 2, 1, 2]), {"H": pe.permutation_entropy([1, 2, 1, 2], order=2)})

    def test_names(self):
        self.assertIsNone(pe.Measure(signs, gini).names)
        self.assertEqual(pe.Measure(signs, {"G": gini}).names, ("G",))

    def test_reject_invalid_parts(self):
        for statistic in (1, None, "shannon", pe.OrdinalPatterns):
            with self.subTest(statistic=statistic), self.assertRaisesRegex(TypeError, "statistic"):
                pe.Measure(statistic, pe.shannon)
        for functions in (None, 1, {}, {"bad": None}, {42: gini}):
            with self.subTest(functions=functions), self.assertRaisesRegex(TypeError, "functional"):
                pe.Measure(signs, functions)

    def test_the_result_is_one_real_number(self):
        array = pe.Measure(signs, lambda d: d.probabilities)
        self.assertRaises(TypeError, array, [1, 2, 3])
        self.assertRaises(TypeError, pe.multiscale, [1, 2, 3], scales=[1], measure=array)

    def test_a_fitted_statistic_states_the_shortest_series(self):
        @dataclass(frozen=True)
        class AtLeastTwo:
            def fit(self, original):
                return pe.FittedStatistic(lambda derived: len(derived.series), min_length=2)

        self.assertRaises(pe.InsufficientDataError, pe.Measure(AtLeastTwo(), float), [1])
        self.assertRaises(pe.InsufficientDataError, pe.compute_statistic, [1], AtLeastTwo())

    def test_fit_takes_precedence_for_a_callable_statistic(self):
        class Center:
            def __call__(self, series):
                return 42.0

            def fit(self, original):
                baseline = float(np.mean(original))
                return pe.FittedStatistic(lambda derived: float(np.mean(derived.series)) - baseline, pool=sum)

        series = [1, 3, 7, 13]
        center = Center()
        measure = pe.Measure(center, float)
        self.assertEqual(pe.compute_statistic(series, center), 0.0)
        self.assertEqual(measure(series), 0.0)
        np.testing.assert_array_equal(pe.hierarchical(series, measure=measure, depth=2), [0, 0, -8])
        np.testing.assert_array_equal(pe.refined_composite_multiscale(series, measure=measure, scales=[1, 2]), [0, -1])
        np.testing.assert_array_equal(pe.multiscale(series, func=center, scales=[1, 2]), [42, 42])

    def test_a_measure_of_module_functions_pickles(self):
        measure = pe.Measure(np.ptp, float)
        copy = pickle.loads(pickle.dumps(measure))
        self.assertEqual(copy, measure)
        self.assertEqual(copy([1, 5, 2]), 4.0)


class TestWhatAStatisticReceives(unittest.TestCase):
    def test_a_function_gets_its_own_copy_in_the_validated_dtype(self):
        received = []

        def mutate(series):
            received.append(series.dtype)
            total = float(series.sum())
            series.fill(50)
            return total

        for dtype in (np.float64, np.uint64):
            x = np.arange(4, dtype=dtype)
            with self.subTest(dtype=dtype.__name__):
                self.assertEqual(pe.compute_statistic(x, mutate), 6)
                self.assertEqual(pe.Measure(mutate, float)(x), 6)
                np.testing.assert_array_equal(pe.multiscale(x, scales=[1], measure=pe.Measure(mutate, float)), [6])
                self.assertEqual(received[-3:], [np.dtype(dtype)] * 3)
                np.testing.assert_array_equal(x, [0, 1, 2, 3])

    def test_a_callback_at_scale_one_keeps_integer_order(self):
        x = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64) + 2**62

        def ordinal(series):
            return pe.permutation_entropy(series, order=2)

        np.testing.assert_array_equal(pe.multiscale(x, scales=[1], func=ordinal), [ordinal(x)])

    def test_fit_and_compute_get_exact_integers_that_they_cannot_change(self):
        statistic = NodeLengths([], [])
        x = np.arange(8, dtype=np.uint64) + 2**63
        original = x.copy()
        self.assertEqual(pe.Measure(statistic, float)(x), 8)
        pe.multiscale(x, scales=[1], measure=pe.Measure(statistic, float))
        for series in [derived.series for derived in statistic.received]:
            self.assertFalse(series.flags.writeable)
            self.assertEqual(series.dtype, np.uint64)
            np.testing.assert_array_equal(series, original)
        self.assertTrue(x.flags.writeable)
        np.testing.assert_array_equal(x, original)

    def test_calibrate_once_per_series_on_the_original(self):
        x = np.arange(32).reshape(2, 16)
        statistic = NodeLengths([], [])
        measure = pe.Measure(statistic, float)
        for procedure, grid in (
            (pe.multiscale, {"scales": [1, 2, 4]}),
            (pe.composite_multiscale, {"scales": [1, 2, 4]}),
            (pe.refined_composite_multiscale, {"scales": [1, 2, 4]}),
            (pe.hierarchical, {"depth": 3}),
        ):
            with self.subTest(procedure=procedure.__name__):
                statistic.originals.clear()
                procedure(x, measure=measure, axis=1, **grid)
                np.testing.assert_array_equal(statistic.originals, x)

    def test_derived_series_carry_their_coordinates(self):
        statistic = NodeLengths([], [])
        measure = pe.Measure(statistic, float)

        def seen():
            result = [(derived.kind, derived.scale, derived.offset, derived.position) for derived in statistic.received]
            statistic.received.clear()
            return result

        x = np.arange(12)
        pe.composite_multiscale(x, scales=[3, 1], measure=measure)
        self.assertEqual(seen(), [("mean", 3, offset, 0) for offset in range(3)] + [("mean", 1, 0, 0)])
        pe.multiscale(x, scales=[2], coarse_graining="variance", measure=measure)
        self.assertEqual(seen(), [("variance", 2, 0, 0)])
        pe.hierarchical(x, depth=3, measure=measure)
        self.assertEqual(
            seen(),
            [
                ("mean", 1, 0, 0),
                ("mean", 2, 0, 1),
                ("difference", 2, 0, 2),
                ("mean", 4, 0, 3),
                ("difference", 4, 0, 4),
                ("difference", 4, 0, 5),
                ("difference", 4, 0, 6),
            ],
        )


if __name__ == "__main__":
    unittest.main()

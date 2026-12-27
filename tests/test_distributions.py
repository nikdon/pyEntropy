"""Distributions and patterns, tested apart from the multiscale procedures."""

import math
import pickle
import unittest
from typing import get_type_hints

import numpy as np

from pyentrp import (
    AmplitudeWeights,
    DispersionPatterns,
    Distribution,
    Measure,
    OrdinalPatterns,
    PatternSequence,
    VarianceWeights,
    amplitude_aware_permutation_entropy,
    coarse_grain,
    compute_statistic,
    disequilibrium,
    dispersion_entropy,
    jensen_shannon_complexity,
    mean_distribution,
    permutation_entropy,
    refined_composite_multiscale,
    renyi,
    reverse_dispersion_entropy,
    shannon,
    shannon_entropy,
    statistical_complexity,
    tsallis,
    weighted_permutation_entropy,
)


class DistributionTests(unittest.TestCase):
    def test_counts_and_probabilities_are_different_inputs(self) -> None:
        self.assertEqual(shannon_entropy([0.8, 0.2]), 1)
        self.assertAlmostEqual(shannon(Distribution.from_probabilities([0.8, 0.2])), 0.7219280948873623)
        d = Distribution.from_counts([8, 2, 0])
        self.assertEqual(d.total_outcomes, 3)
        self.assertEqual((d.observed_outcomes, d.support_size), (2, 2))
        self.assertEqual(d.kind, "counts")
        np.testing.assert_array_equal(d.counts, [8, 2, 0])

    def test_total_outcomes_counts_all_and_support_size_the_positive_ones(self) -> None:
        d = Distribution.from_counts([3, 0, 1])
        self.assertEqual((d.total_outcomes, d.support_size), (3, 2))

    def test_owns_inputs_and_counts_keep_integer_precision(self) -> None:
        counts = np.array([2**64 - 1, 2**64 - 2], dtype=np.uint64)
        labels = np.array([103, 99])
        d = Distribution.from_counts(counts, outcomes=labels)
        self.assertIsNotNone(d.counts)
        self.assertIsNotNone(d.outcomes)
        self.assertTrue(counts.flags.writeable)
        self.assertTrue(labels.flags.writeable)
        counts[0] = 0
        labels[0] = 0
        self.assertEqual(int(d.counts[0]), 2**64 - 1)
        self.assertEqual(d.outcomes[0], 103)
        for array in (d.counts, d.outcomes, d.probabilities):
            with self.assertRaises(ValueError):
                array[0] = 0
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        self.assertEqual(shannon(d), 1)

    def test_pickled_distributions_stay_read_only(self) -> None:
        for d in (
            Distribution.from_counts([3, 1], outcomes=["a", "b"], outcome_space="test"),
            Distribution.from_weights([0, 0]),
            Distribution.from_probabilities([0.25, 0.75]),
        ):
            restored = pickle.loads(pickle.dumps(d))
            self.assertEqual(
                (restored.kind, restored.status, restored.outcome_space), (d.kind, d.status, d.outcome_space)
            )
            np.testing.assert_array_equal(restored._probabilities, d._probabilities)
            for array in (restored._probabilities, restored.counts, restored.weights, restored.outcomes):
                self.assertFalse(array is not None and array.flags.writeable)

    def test_unknown_total_outcomes_disables_uniform_reference(self) -> None:
        d = Distribution.from_counts([3, 3], outcomes=["a", "b"])
        self.assertIsNone(d.total_outcomes)
        self.assertEqual(shannon(d), 1)
        for functional in (jensen_shannon_complexity, disequilibrium):
            with self.assertRaisesRegex(ValueError, "total_outcomes"):
                functional(d)
        with self.assertRaisesRegex(ValueError, "total_outcomes"):
            shannon(d, normalize=True)

    def test_zero_weight_and_empty_are_distinct_from_point_mass(self) -> None:
        items = (
            (Distribution.from_counts([]), "empty", 0),
            (Distribution.from_weights([0, 0]), "zero_weight", 2),
            (Distribution.from_counts([1]), "ok", 1),
        )
        for d, status, observed in items:
            with self.subTest(status=status):
                self.assertEqual((d.status, d.observed_outcomes), (status, observed))
                self.assertEqual(shannon(d), 0)
                if status != "ok":
                    with self.assertRaises(ValueError):
                        _ = d.probabilities

    def test_q_is_validated(self) -> None:
        d = Distribution.from_counts([3, 1])
        for functional in (renyi, tsallis):
            for q in (0, 1, -2, math.inf, math.nan):
                with self.subTest(functional=functional, q=q), self.assertRaisesRegex(ValueError, "q must"):
                    functional(d, q=q)

    def test_invalid_distributions(self) -> None:
        bad = (
            lambda: Distribution.from_counts([1.0, 2.0]),
            lambda: Distribution.from_counts([1, -1]),
            lambda: Distribution.from_weights([1, np.nan]),
            lambda: Distribution.from_weights([1, np.inf]),
            lambda: Distribution.from_weights([[1, 2]]),
            lambda: Distribution.from_weights([1, 2], outcomes=["a", "a"]),
            lambda: Distribution.from_weights([1, 2], outcomes=[2]),
            lambda: Distribution.from_weights([1, 2], total_outcomes=4),
            lambda: Distribution.from_weights([1, 2], outcomes=[2, 3], total_outcomes=1),
            lambda: Distribution.from_probabilities([0.2, 0.4]),
        )
        for invalid in bad:
            with self.assertRaises((ValueError, TypeError)):
                invalid()

    def test_external_weights_and_generalized_entropy(self) -> None:
        d = Distribution.from_weights([np.finfo(float).max] * 2 + [0])
        self.assertIsNone(d.counts)
        self.assertEqual(d.kind, "weights")
        self.assertEqual(d.observed_outcomes, 3)
        self.assertEqual(d.support_size, 2)
        np.testing.assert_array_equal(d.probabilities, [0.5, 0.5, 0])
        self.assertEqual(renyi(d), 1)
        self.assertEqual(tsallis(d), 0.5)
        for q in (1 - 1e-12, 1 + 1e-12):
            self.assertAlmostEqual(renyi(d, q=q), 1, places=12)
            self.assertAlmostEqual(tsallis(d, q=q), math.log(2), places=12)
        self.assertAlmostEqual(shannon(d, normalize=True), 1 / math.log2(3))
        self.assertAlmostEqual(disequilibrium(d), 0.5 - 1 / 3)

    def test_public_annotations_resolve(self) -> None:
        for method in (
            Distribution,
            Distribution.from_counts,
            Distribution.from_weights,
            Distribution.from_probabilities,
            Distribution.probabilities.fget,
            PatternSequence,
            OrdinalPatterns.__init__,
            OrdinalPatterns.fit,
            OrdinalPatterns.encode,
            VarianceWeights.__call__,
            AmplitudeWeights.__init__,
            AmplitudeWeights.__call__,
            DispersionPatterns.__init__,
            DispersionPatterns.fit,
            DispersionPatterns.encode,
            shannon,
            renyi,
            tsallis,
            jensen_shannon_complexity,
            disequilibrium,
        ):
            self.assertIsNotNone(method)
            self.assertTrue(get_type_hints(method))


class PatternStatisticTests(unittest.TestCase):
    def test_time_order_and_total_outcomes(self) -> None:
        ordinal = OrdinalPatterns(order=2)
        alternating = ordinal.encode([0, 1, 0, 1, 0])
        grouped = ordinal.encode([0, 1, 2, 1, 0])
        np.testing.assert_array_equal(alternating.codes, [0, 1, 0, 1])
        np.testing.assert_array_equal(grouped.codes, [0, 0, 1, 1])
        for encoded in (alternating, grouped):
            self.assertEqual((encoded.m, encoded.delay), (2, 1))
            self.assertFalse(encoded.codes.flags.writeable)
            self.assertEqual(shannon(encoded.distribution()), 1)

    def test_large_integer_ordering_ties_and_delays(self) -> None:
        code = OrdinalPatterns(order=2, delay=2).encode([2**63 + 3, 2**63, 2**63 + 2, 2**63])
        np.testing.assert_array_equal(code.codes, [1, 0])
        self.assertEqual((code.m, code.delay), (2, 2))
        self.assertEqual(shannon(compute_statistic([1], OrdinalPatterns(order=1)), normalize=True), 0)

    def test_sparse_ordinal_and_dispersion_codes(self) -> None:
        x = np.random.default_rng(42).standard_normal(100)
        ordinal = compute_statistic(x, OrdinalPatterns(order=20))
        self.assertEqual(ordinal.total_outcomes, math.factorial(20))
        self.assertIsNotNone(ordinal.outcomes)
        self.assertLessEqual(len(ordinal.outcomes), 81)
        self.assertAlmostEqual(jensen_shannon_complexity(ordinal), statistical_complexity(x, order=20))
        dispersion = DispersionPatterns(m=60, mapping="linear").encode(x)
        self.assertEqual(dispersion.codes.shape, (41, 60))
        d = dispersion.distribution()
        self.assertEqual(d.total_outcomes, 3**60)
        self.assertIsNotNone(d.outcomes)
        self.assertEqual(d.outcomes.shape[1], 60)
        self.assertAlmostEqual(disequilibrium(d), reverse_dispersion_entropy(x, m=60, mapping="linear"))

    def test_weighted_statistics_match_scalar_kernels(self) -> None:
        x = [0.0, 0.0, 2.0, -3.0, -3.0, 6.0, 0.0]
        weighted = OrdinalPatterns(order=3, weights=VarianceWeights())
        aware = OrdinalPatterns(order=3, weights=AmplitudeWeights(amplitude=0.25))
        for d, expected in (
            (compute_statistic(x, weighted), weighted_permutation_entropy(x, order=3)),
            (compute_statistic(x, aware), amplitude_aware_permutation_entropy(x, order=3, amplitude=0.25)),
            (compute_statistic(x, OrdinalPatterns()), permutation_entropy(x)),
            (compute_statistic(x, DispersionPatterns()), dispersion_entropy(x)),
        ):
            self.assertAlmostEqual(shannon(d), expected)
        zero = compute_statistic([4, 4, 4], weighted)
        self.assertEqual(zero.status, "zero_weight")
        self.assertEqual((zero.observed_outcomes, zero.support_size), (1, 0))
        usual = compute_statistic(x, weighted)
        np.testing.assert_array_equal(mean_distribution([zero, usual]).probabilities, usual.probabilities)
        self.assertEqual(mean_distribution([zero, zero]).status, "zero_weight")

    def test_both_layouts_count_the_same_outcomes(self) -> None:
        x = np.random.default_rng(3).standard_normal(2000)
        for statistic in (
            OrdinalPatterns(order=6),
            OrdinalPatterns(order=6, weights=VarianceWeights()),
        ):
            dense, sparse = compute_statistic(x, statistic), compute_statistic(x[:100], statistic)
            self.assertIsNone(dense.outcomes)
            self.assertIsNotNone(sparse.outcomes)
            encoded = statistic.encode(x[:100]).distribution()
            np.testing.assert_array_equal(encoded.outcomes, sparse.outcomes)
            np.testing.assert_array_equal(encoded.probabilities, sparse.probabilities)

    def test_statistics_validate_compare_print_and_pickle(self) -> None:
        for statistic, text in (
            (OrdinalPatterns(), "OrdinalPatterns(order=3, delay=1, weights=None)"),
            (
                OrdinalPatterns(order=2, delay=2, weights=VarianceWeights()),
                "OrdinalPatterns(order=2, delay=2, weights=VarianceWeights())",
            ),
            (
                OrdinalPatterns(weights=AmplitudeWeights()),
                "OrdinalPatterns(order=3, delay=1, weights=AmplitudeWeights(amplitude=0.5))",
            ),
        ):
            self.assertEqual(repr(statistic), text)
            self.assertEqual(pickle.loads(pickle.dumps(statistic)), statistic)
        self.assertNotEqual(OrdinalPatterns(order=2), OrdinalPatterns(order=2, weights=VarianceWeights()))
        self.assertIs(type(OrdinalPatterns(order=np.int64(4)).order), int)
        for invalid in (
            lambda: OrdinalPatterns(order=0),
            lambda: OrdinalPatterns(order=21),
            lambda: OrdinalPatterns(delay=0, weights=VarianceWeights()),
            lambda: AmplitudeWeights(amplitude=1.5),
        ):
            with self.assertRaises(ValueError):
                invalid()
        with self.assertRaises(TypeError):
            OrdinalPatterns(order=2.5)

    def test_refined_ordinal_weights_the_offsets_equally(self) -> None:
        x = np.random.default_rng(140).normal(size=128)
        measure = Measure(OrdinalPatterns(), shannon)
        actual = refined_composite_multiscale(x, measure=measure, scales=[4, 1])
        means = [coarse_grain(x[shift:], scale=4) for shift in range(4)]
        pooled = np.mean([compute_statistic(y, OrdinalPatterns()).probabilities for y in means], axis=0)
        self.assertAlmostEqual(actual[0], shannon(Distribution.from_probabilities(pooled)), places=12)
        self.assertEqual(actual[1], permutation_entropy(x))


class TestMaskedInput(unittest.TestCase):
    def test_rejects_masked_values(self) -> None:
        values = np.ma.array([1, 2, 30], mask=[0, 0, 1])
        for constructor in (Distribution.from_counts, Distribution.from_weights, Distribution.from_probabilities):
            with self.subTest(constructor=constructor.__name__):
                self.assertRaisesRegex(ValueError, "masked", constructor, values)


class TestProbabilitiesInSinglePrecision(unittest.TestCase):
    def test_accepts_the_rounding_of_the_type(self) -> None:
        rng = np.random.default_rng(0)
        for dtype in (np.float16, np.float32):
            for size in (2, 4, 100, 10_000):
                weights = rng.random(size).astype(dtype)
                with self.subTest(dtype=dtype.__name__, size=size):
                    distribution = Distribution.from_probabilities(weights / weights.sum())
                    self.assertAlmostEqual(float(distribution.probabilities.sum()), 1.0, places=12)

    def test_rejects_a_sum_that_rounding_does_not_explain(self) -> None:
        for values in (np.array([0.5, 0.499], dtype=np.float32), np.array([0.5, 0.5 - 1e-9])):
            with self.subTest(dtype=values.dtype.name):
                self.assertRaisesRegex(ValueError, "sum to one", Distribution.from_probabilities, values)

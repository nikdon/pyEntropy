"""Pooling the values of a statistic for the offsets: the pooling functions and the pool argument."""

import itertools
import unittest
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

import pyentrp as pe

X = np.random.default_rng(42).normal(size=256)
POOLS = (pe.mean_distribution, pe.pooled_counts)


def counted(counts: Any, **options: Any) -> pe.Distribution:
    return pe.Distribution.from_counts(counts, outcome_space="test", **options)


def masses(d: pe.Distribution) -> dict[Any, float]:
    """Return the positive probabilities by outcome, whatever the layout."""
    keys = range(len(d.probabilities)) if d.outcomes is None else d.outcomes.tolist()
    keys = [tuple(key) if isinstance(key, list) else key for key in keys]
    return {key: p for key, p in zip(keys, d.probabilities.tolist(), strict=True) if p > 0}


@dataclass(frozen=True)
class Lengths:
    """A statistic of the length of each series, whose default pool is the one given."""

    pool: Any = sum
    min_length: int = 1

    def fit(self, original):
        return pe.FittedStatistic(lambda derived: len(derived.series), self.min_length, self.pool)


class TestPoolingFunctions(unittest.TestCase):
    def test_the_order_does_not_matter_beyond_rounding(self):
        rng = np.random.default_rng(237)
        parts = [counted(rng.integers(0, 50, size=7)) for _ in range(5)]
        for pool in POOLS:
            expected = pool(parts).probabilities
            for order in itertools.permutations(parts):
                with self.subTest(pool=pool.__name__):
                    np.testing.assert_allclose(pool(list(order)).probabilities, expected, rtol=1e-14)

    def test_mean_uses_the_number_of_parts_with_probabilities(self):
        parts = [counted(row) for row in ([1, 0], [0, 8], [0, 2], [0, 0])]
        for order in itertools.permutations(parts):
            result = pe.mean_distribution(list(order))
            self.assertEqual(result.kind, "probabilities")
            np.testing.assert_allclose(result.probabilities, [1 / 3, 2 / 3], rtol=1e-15)
        np.testing.assert_array_equal(parts[1].counts, [0, 8])

    def test_one_distribution(self):
        d = counted([3, 3, 1])
        pooled = pe.mean_distribution([d])
        self.assertEqual(pooled.kind, "probabilities")
        np.testing.assert_array_equal(pooled.probabilities, d.probabilities)
        self.assertRaisesRegex(ValueError, "counts", pe.miller_madow, pooled)
        total = pe.pooled_counts([d])
        self.assertEqual(total.kind, "counts")
        np.testing.assert_array_equal(total.counts, d.counts)

    def test_a_total_of_zero_keeps_the_outcomes(self):
        empty = counted([0, 0], outcomes=[3, 5])
        zero = pe.Distribution.from_weights([0], outcomes=[7], outcome_space="test")
        for parts, status, keys in (([empty, empty], "empty", [3, 5]), ([empty, zero], "zero_weight", [3, 5, 7])):
            d = pe.mean_distribution(parts)
            self.assertEqual(d.status, status)
            np.testing.assert_array_equal(d.outcomes, keys)

    def test_disjoint_and_permuted_rows_are_aligned(self):
        parts = [
            counted([1, 2], outcomes=[[1, 2], [2, 1]], total_outcomes=3),
            counted([4, 1], outcomes=[[2, 1], [1, 2]], total_outcomes=3),
            counted([9], outcomes=[[1, 1]], total_outcomes=3),
        ]
        result = masses(pe.mean_distribution(parts))
        self.assertEqual(result.keys(), {(1, 2), (2, 1), (1, 1)})
        self.assertAlmostEqual(result[1, 2], (1 / 3 + 1 / 5) / 3)
        self.assertAlmostEqual(result[2, 1], (2 / 3 + 4 / 5) / 3)
        self.assertAlmostEqual(result[1, 1], 1 / 3)
        np.testing.assert_array_equal(pe.pooled_counts(parts).counts, [9, 2, 6])

    def test_dense_and_labelled_parts_meet_in_one_pool(self):
        dense = counted([9, 1, 0])
        keyed = counted([1, 3], outcomes=[2, 0], total_outcomes=3)
        for parts in ([dense, keyed], [keyed, dense]):
            d = pe.mean_distribution(parts)
            self.assertIsNone(d.outcomes)
            np.testing.assert_allclose(d.probabilities, [(0.9 + 0.75) / 2, 0.05, 0.125])
            np.testing.assert_array_equal(pe.pooled_counts(parts).counts, [12, 1, 1])
        for outside in (counted([1], outcomes=[3], total_outcomes=3), counted([1], outcomes=["a"], total_outcomes=3)):
            self.assertRaisesRegex(ValueError, "compatible|dense", pe.mean_distribution, [dense, outside])

    def test_large_counts_and_integer_outcomes_stay_exact(self):
        big = 2**63 + 1
        a = counted([2**62 + 1, 1], outcomes=np.array([big, big + 1], dtype=np.uint64))
        b = counted([2**62, 1], outcomes=np.array([big, 5], dtype=np.uint64))
        c = counted([2], outcomes=np.array([5], dtype=np.int64))
        total = pe.pooled_counts([a, b, c])
        self.assertIsNotNone(total.outcomes)
        self.assertIsNotNone(total.counts)
        self.assertEqual(
            dict(zip(total.outcomes.tolist(), total.counts.tolist(), strict=True)),
            {5: 3, big: 2**63 + 1, big + 1: 1},
        )
        self.assertRaisesRegex(ValueError, "64-bit", pe.pooled_counts, [counted([2**63]), counted([2**63])])

    def test_incompatible_outcomes_cannot_be_pooled(self):
        base = counted([1, 1])
        for other in (
            pe.Distribution.from_counts([1, 1], outcome_space="different calibration"),
            counted([1, 1, 1]),
            counted([1, 1], outcomes=[[1], [2]], total_outcomes=2),
            counted([1, 1], outcomes=["a", "b"], total_outcomes=2),
        ):
            for pool in POOLS:
                self.assertRaisesRegex(ValueError, "incompatible", pool, [base, other])
        anonymous = pe.Distribution.from_counts([1, 1])
        for pool in POOLS:
            for parts in ([anonymous], [anonymous, anonymous], [base, anonymous]):
                self.assertRaisesRegex(ValueError, "outcome_space=", pool, parts)
        self.assertRaisesRegex(
            ValueError,
            "total_outcomes",
            pe.mean_distribution,
            [counted([1], outcomes=["a"], total_outcomes=1), counted([1], outcomes=["b"], total_outcomes=1)],
        )

    def test_pooled_counts_needs_counts(self):
        weights = pe.Distribution.from_weights([1, 2], outcome_space="test")
        for parts in ([weights], [counted([1, 1]), weights]):
            self.assertRaisesRegex(ValueError, "observation counts", pe.pooled_counts, parts)

    def test_an_empty_list_is_rejected(self):
        for pool in POOLS:
            with self.subTest(pool=pool.__name__):
                self.assertRaisesRegex(ValueError, "at least one", pool, [])


class TestDefaultPools(unittest.TestCase):
    def pool(self, statistic: Any, *series: Any) -> Any:
        pool = statistic.fit(X).pool
        self.assertIsNotNone(pool)
        return pool([pe.compute_statistic(x, statistic) for x in series])

    def test_which_statistics_have_one(self):
        for statistic in (pe.OrdinalPatterns(), pe.DispersionPatterns(), pe.SlopePatterns()):
            with self.subTest(statistic=statistic):
                self.assertIs(statistic.fit(X).pool, pe.mean_distribution)
        for statistic in (pe.TemplateMatching(), pe.FuzzyTemplateMatching()):
            with self.subTest(statistic=statistic):
                self.assertIsNotNone(statistic.fit(X).pool)
        for statistic in (
            pe.TemplatewiseMatching(),
            pe.PowerSpectrum(),
            pe.SingularSpectrum(),
            pe.WaveletEnergy(),
            pe.DistanceHistogram(),
        ):
            with self.subTest(statistic=statistic):
                self.assertIsNone(statistic.fit(X).pool)

    def test_sample_counts_are_summed(self):
        statistic = pe.TemplateMatching(m=1, tolerance=0.5)
        a, b = pe.compute_statistic(X, statistic), pe.compute_statistic(X[:100], statistic)
        pooled = self.pool(statistic, X, X[:100])
        for name in ("n_samples", "n_templates", "matches_m", "matches_m1"):
            self.assertEqual(getattr(pooled, name), getattr(a, name) + getattr(b, name))
        self.assertEqual((pooled.m, pooled.tolerance), (1, 0.5))

    def test_different_tolerances_are_not_reported(self):
        for statistic in (pe.TemplateMatching(), pe.FuzzyTemplateMatching()):
            with self.subTest(statistic=statistic):
                self.assertTrue(np.isnan(self.pool(statistic, X, 2 * X).tolerance))

    def test_fuzzy_similarities_are_summed(self):
        statistic = pe.FuzzyTemplateMatching(tolerance=0.5)
        a, b = pe.compute_statistic(X, statistic), pe.compute_statistic(X[:100], statistic)
        pooled = self.pool(statistic, X, X[:100])
        self.assertEqual(pooled.similarity_m, a.similarity_m + b.similarity_m)
        self.assertEqual(pooled.similarity_m1, a.similarity_m1 + b.similarity_m1)

    def test_different_dimensions_cannot_be_pooled(self):
        for statistic in (pe.TemplateMatching, pe.FuzzyTemplateMatching):
            with self.subTest(statistic=statistic):
                pool = statistic().fit(X).pool
                self.assertIsNotNone(pool)
                parts = [pe.compute_statistic(X, statistic(m=1)), pe.compute_statistic(X, statistic(m=2))]
                self.assertRaisesRegex(ValueError, "different m", pool, parts)


class TestPoolArgument(unittest.TestCase):
    def test_the_default_pool_preserves_counts_for_one_usable_offset(self):
        x = np.array([1, 3, 2, 4, 1, 3])
        measure = pe.Measure(pe.OrdinalPatterns(order=2), pe.miller_madow)
        actual = pe.refined_composite_multiscale(x, measure=measure, scales=[1, 3], diagnostics=True)
        np.testing.assert_array_equal(actual.values, [measure(x), measure(pe.coarse_grain(x, scale=3))])
        self.assertEqual([distribution.kind for distribution in actual.statistics], ["counts", "counts"])

    def test_replaces_the_default(self):
        measure = pe.Measure(Lengths(), float)
        x = np.arange(9)
        np.testing.assert_array_equal(pe.refined_composite_multiscale(x, measure=measure, scales=[1, 2]), [9, 8])
        np.testing.assert_array_equal(
            pe.refined_composite_multiscale(x, measure=measure, pool=len, scales=[1, 2]), [1, 2]
        )

    def test_a_statistic_without_a_default_takes_one(self):
        result = pe.refined_composite_multiscale(range(9), measure=pe.Measure(len, float), pool=sum, scales=[1, 2])
        np.testing.assert_array_equal(result, [9, 8])

    def test_a_missing_pool_is_reported_before_any_series_is_computed(self):
        def fail(_):
            self.fail("must reject the configuration before reading")

        for statistic in (fail, Lengths(pool=None)):
            with self.subTest(statistic=statistic), self.assertRaisesRegex(TypeError, "pool="):
                pe.refined_composite_multiscale([1, 2], measure=pe.Measure(statistic, float), scales=[1])

    def test_a_missing_pool_is_reported_whatever_the_length(self):
        """The mistake is in the call, so a series without any value to pool must not hide it."""
        with self.assertRaisesRegex(TypeError, "pool="):
            pe.refined_composite_multiscale([], measure=pe.Measure(np.mean, float), scales=[1])

    def test_no_usable_offset_does_not_call_the_pool(self):
        calls = []

        def pool(parts):
            calls.append(parts)
            return sum(parts)

        measure = pe.Measure(Lengths(min_length=2), float)
        with self.assertWarns(RuntimeWarning):
            actual = pe.refined_composite_multiscale(np.arange(5), measure=measure, pool=pool, scales=[3, 2])
        np.testing.assert_array_equal(actual, [np.nan, 4])
        self.assertEqual(calls, [[2, 2]])

    def test_refined_uses_the_usable_offsets_and_composite_needs_all(self):
        def even(series):
            if series[0] % 2:
                raise pe.InsufficientDataError("odd start")
            return 1

        measure = pe.Measure(even, float)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pe.refined_composite_multiscale(np.arange(24) * 3, measure=measure, pool=sum, scales=[1, 3])
        np.testing.assert_array_equal(result, [1, 1])
        with self.assertWarnsRegex(RuntimeWarning, "at scale 1: odd start"):
            result = pe.refined_composite_multiscale([1, 3, 5], measure=measure, pool=sum, scales=[1])
        np.testing.assert_array_equal(result, [np.nan])
        with self.assertWarnsRegex(RuntimeWarning, "at scale 3: odd start"):
            result = pe.composite_multiscale(np.arange(24) * 3, measure=measure, scales=[3])
        np.testing.assert_array_equal(result, [np.nan])


@dataclass
class Ones:
    """Weights that compare by value and therefore have no hash."""

    def __call__(self, x, order, delay):
        return np.ones(len(x) - (order - 1) * delay)


class TestPoolingUnhashableSettings(unittest.TestCase):
    def test_weights_without_a_hash(self):
        x = np.random.default_rng(0).standard_normal(100)
        measure = pe.Measure(pe.OrdinalPatterns(weights=Ones()), pe.shannon)
        expected = pe.refined_composite_multiscale(x, measure=pe.Measure(pe.OrdinalPatterns(), pe.shannon), scales=[2])
        np.testing.assert_allclose(pe.refined_composite_multiscale(x, measure=measure, scales=[2]), expected)


if __name__ == "__main__":
    unittest.main()

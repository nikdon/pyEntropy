"""Estimators for few observations, checked against hand calculations."""

import math
import unittest
from typing import Any

import numpy as np

import pyentrp as pe


def counted(counts: Any, **options: Any) -> pe.Distribution:
    return pe.Distribution.from_counts(counts, **options)


def chao_shen_by_definition(counts: list[int]) -> float:
    n = sum(counts)
    f1 = sum(c == 1 for c in counts)
    coverage = 1 - (n - 1 if f1 == n else f1) / n
    q = [coverage * c / n for c in counts if c]
    return -sum(p * math.log2(p) / (1 - (1 - p) ** n) for p in q)


class TestAdditiveSmoothing(unittest.TestCase):
    def test_adds_to_every_outcome(self):
        d = counted([3, 1, 0], outcome_space="test")
        for pseudocount, expected in ((1, [4 / 7, 2 / 7, 1 / 7]), (0.5, [7 / 11, 3 / 11, 1 / 11])):
            result = pe.additive_smoothing(d, pseudocount=pseudocount)
            np.testing.assert_allclose(result.probabilities, expected)
        self.assertEqual((result.kind, result.total_outcomes, result.outcome_space), ("probabilities", 3, "test"))

    def test_keeps_outcomes_or_fills_integer_ids(self):
        complete = pe.additive_smoothing(counted([3, 1], outcomes=["a", "b"], total_outcomes=2))
        np.testing.assert_array_equal(complete.outcomes, ["a", "b"])
        np.testing.assert_allclose(complete.probabilities, [4 / 6, 2 / 6])
        sparse = pe.additive_smoothing(counted([1, 3], outcomes=[2, 0], total_outcomes=3))
        self.assertIsNone(sparse.outcomes)
        np.testing.assert_allclose(sparse.probabilities, [4 / 7, 1 / 7, 2 / 7])

    def test_needs_labels_and_a_small_known_total_outcomes(self):
        for d, message in (
            (counted([1], outcomes=["a"], total_outcomes=2), "labels"),
            (counted([1], outcomes=[5], total_outcomes=2), "labels"),
            (counted([1], outcomes=[[1, 2]], total_outcomes=2), "labels"),
            (counted([1], outcomes=[1]), "total_outcomes"),
            (counted([1], outcomes=[1], total_outcomes=10**7), "total_outcomes"),
        ):
            for estimate in (pe.additive_smoothing, pe.james_stein):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    estimate(d)
        for pseudocount in (0, -1, math.inf, math.nan):
            with self.assertRaisesRegex(ValueError, "pseudocount"):
                pe.additive_smoothing(counted([1]), pseudocount=pseudocount)


class TestJamesStein(unittest.TestCase):
    def test_intensity(self):
        # sum f**2 = 5/8 and sum (1/3 - f)**2 = 7/24 give the intensity 3/7
        np.testing.assert_allclose(pe.james_stein(counted([3, 1, 0])).probabilities, [4 / 7, 2 / 7, 1 / 7])
        # the estimate 6 is clipped to 1
        np.testing.assert_allclose(pe.james_stein(counted([2, 2, 1])).probabilities, [1 / 3] * 3)
        # the estimate 0 leaves a certain outcome alone
        np.testing.assert_array_equal(pe.james_stein(counted([5, 0])).probabilities, [1, 0])
        for counts in ([1, 0, 0], [2, 2]):
            np.testing.assert_allclose(pe.james_stein(counted(counts)).probabilities, 1 / len(counts))


class TestEntropyEstimators(unittest.TestCase):
    def test_miller_madow(self):
        plug_in = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
        self.assertAlmostEqual(pe.miller_madow(counted([3, 1, 0])), plug_in + 1 / (8 * math.log(2)), places=14)
        self.assertEqual(pe.miller_madow(counted([4], outcomes=["a"])), 0)

    def test_chao_shen(self):
        for counts in ([4, 2, 1, 1], [3, 1, 0], [1, 1, 1], [5, 5], [2, 1]):
            with self.subTest(counts=counts):
                self.assertAlmostEqual(pe.chao_shen(counted(counts)), chao_shen_by_definition(counts), places=12)
        # all singletons: coverage 1/3 and q = 1/9
        self.assertAlmostEqual(pe.chao_shen(counted([1, 1, 1])), -math.log2(1 / 9) / 3 / (1 - (8 / 9) ** 3), places=12)
        for counts in ([1], [7]):
            self.assertEqual(math.copysign(1, pe.chao_shen(counted(counts))), 1)
            self.assertEqual(pe.chao_shen(counted(counts)), 0)

    def test_all_need_observations(self):
        estimators = (pe.additive_smoothing, pe.james_stein, pe.miller_madow, pe.chao_shen)
        for estimate in estimators:
            for d, message in (
                (pe.Distribution.from_weights([1, 2]), "not weights"),
                (pe.Distribution.from_probabilities([0.5, 0.5]), "not probabilities"),
                (counted([0, 0]), "at least one observation"),
                (counted([]), "at least one observation"),
            ):
                with self.subTest(estimate=estimate, message=message):
                    self.assertRaisesRegex(ValueError, message, estimate, d)


class TestComposition(unittest.TestCase):
    def test_estimators_compose_with_statistics_and_pooled_counts(self):
        x = np.random.default_rng(5).standard_normal(64)
        patterns = pe.OrdinalPatterns(order=3)

        def corrected(distribution):
            return pe.renyi(pe.additive_smoothing(distribution, pseudocount=0.5), q=2)

        smoothed = pe.Measure(patterns, corrected)
        counts = np.bincount(patterns.encode(x).codes, minlength=6)
        self.assertAlmostEqual(smoothed(x), -math.log2(np.sum(((counts + 0.5) / (62 + 3)) ** 2)), places=12)

        measure = pe.Measure(patterns, pe.miller_madow)
        shifts = [pe.coarse_grain(x[shift:], scale=2) for shift in range(2)]
        total = sum(np.bincount(patterns.encode(y).codes, minlength=6) for y in shifts)
        [actual] = pe.refined_composite_multiscale(x, measure=measure, pool=pe.pooled_counts, scales=[2])
        self.assertAlmostEqual(actual, pe.miller_madow(counted(total)), places=12)

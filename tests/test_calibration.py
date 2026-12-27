"""Calibration and match count contracts of the statistics of template matches."""

import operator
import pickle
import unittest
import warnings
from dataclasses import FrozenInstanceError

import numpy as np

import pyentrp as pe
from tests._template_match_reference import _brute_match_counts

X = np.random.default_rng(42).normal(size=256)

# each statistic of matches and the named function that is its composition with entropy_rate
FAMILY = (
    (pe.TemplateMatching, pe.sample_entropy),
    (pe.TemplatewiseMatching, pe.approximate_entropy),
    (pe.FuzzyTemplateMatching, pe.fuzzy_entropy),
)


class TestMatchingStatistics(unittest.TestCase):
    def test_named_functions_are_compositions(self):
        for statistic, named in FAMILY:
            with self.subTest(statistic=statistic):
                self.assertEqual(pe.Measure(statistic(), pe.entropy_rate)(X), named(X))
                self.assertEqual(
                    pe.Measure(statistic(m=1, tolerance=0.4), pe.entropy_rate)(X), named(X, m=1, tolerance=0.4)
                )

    def test_distribution_entropy_is_the_entropy_of_the_distance_histogram(self):
        histogram = pe.compute_statistic(X, pe.DistanceHistogram(bins=16))
        self.assertEqual(histogram.total_outcomes, 16)
        self.assertIsNotNone(histogram.counts)
        self.assertEqual(histogram.counts.sum(), 255 * 254 // 2)
        self.assertEqual(pe.shannon(histogram, normalize=True), pe.distribution_entropy(X, bins=16))

    def test_equal_distances_share_one_bin(self):
        histogram = pe.compute_statistic(np.ones(8), pe.DistanceHistogram(bins=16))
        self.assertIsNotNone(histogram.counts)
        self.assertEqual((histogram.total_outcomes, np.count_nonzero(histogram.counts)), (16, 1))
        self.assertEqual(pe.distribution_entropy(np.ones(8), bins=16), 0.0)

    def test_statistics_are_values(self):
        statistic = pe.TemplateMatching(m=1)
        with self.assertRaises(FrozenInstanceError):
            setattr(statistic, "m", 2)  # noqa: B010 - exercise the runtime frozen contract
        self.assertEqual(pickle.loads(pickle.dumps(statistic)), statistic)
        a, b = pe.compute_statistic(X, statistic), pe.compute_statistic(X * 4, statistic)
        self.assertEqual(a.tolerance * 4, b.tolerance)
        self.assertEqual((a.matches_m, a.matches_m1), (b.matches_m, b.matches_m1))

    def test_batch_calibrates_each_series(self):
        measure = pe.Measure(pe.TemplateMatching(m=1), pe.entropy_rate)
        y = np.stack([X, (X * 5)[::-1]], axis=1)
        np.testing.assert_array_equal(measure(y, axis=0), [measure(y[:, 0]), measure(y[:, 1])])

    def test_tolerance_settings_are_checked_on_construction(self):
        for invalid in (0.0, -0.5, np.inf, np.nan):
            with self.subTest(factor=invalid), self.assertRaisesRegex(ValueError, "factor"):
                pe.StandardDeviationTolerance(invalid)
        for statistic, _ in FAMILY:
            for invalid in (0.0, -0.5, np.nan):
                with (
                    self.subTest(statistic=statistic, tolerance=invalid),
                    self.assertRaisesRegex(ValueError, "tolerance"),
                ):
                    statistic(tolerance=invalid)
        self.assertEqual(
            pe.compute_statistic(
                np.full(20, 0.1), pe.TemplateMatching(tolerance=pe.StandardDeviationTolerance(0.5))
            ).tolerance,
            1.0,
        )


class TestCalibrationAcrossScales(unittest.TestCase):
    def test_mean_scaling_original_and_derived_reference(self):
        coarse = X.reshape(-1, 4).mean(axis=1)
        for statistic, named in FAMILY:
            for reference in ("original", "derived"):
                with self.subTest(statistic=statistic, reference=reference):
                    measure = pe.Measure(
                        statistic(m=1, tolerance=pe.StandardDeviationTolerance(0.5, reference=reference)),
                        pe.entropy_rate,
                    )
                    actual = pe.multiscale(X, measure=measure, scales=[4])
                    radius = 0.5 * np.std(X if reference == "original" else coarse)
                    np.testing.assert_array_equal(actual, [named(coarse, m=1, tolerance=radius)])

    def test_variance_scaling_requires_matching_units(self):
        coarse = X.reshape(-1, 4).var(axis=1, ddof=1)
        for statistic, named in FAMILY:
            with self.subTest(statistic=statistic):
                measure = pe.Measure(statistic(m=1), pe.entropy_rate)
                for procedure in (pe.multiscale, pe.composite_multiscale, pe.refined_composite_multiscale):
                    kwargs = {"pool": operator.itemgetter(0)} if procedure is pe.refined_composite_multiscale else {}
                    for series in (X, X[:3]):
                        with self.subTest(procedure=procedure.__name__, length=len(series)):
                            with self.assertRaisesRegex(ValueError, "Variance scaling requires"):
                                procedure(series, measure=measure, scales=[4], coarse_graining="variance", **kwargs)
                for tolerance, radius in (
                    (0.4, 0.4),
                    (pe.StandardDeviationTolerance(0.5, reference="derived"), 0.5 * np.std(coarse)),
                ):
                    measure = pe.Measure(statistic(m=1, tolerance=tolerance), pe.entropy_rate)
                    actual = pe.multiscale(X, measure=measure, scales=[4], coarse_graining="variance")
                    np.testing.assert_allclose(actual, [named(coarse, m=1, tolerance=radius)], atol=1e-12, rtol=0)

    def test_derived_reference_refits_each_offset_before_pooling(self):
        scale = 4
        counts = []
        for shift in range(scale):
            size = (len(X) - shift) // scale * scale
            coarse = X[shift : shift + size].reshape(-1, scale).mean(axis=1)
            counts.append(_brute_match_counts(coarse, 2, 0.5 * np.std(coarse)))
        prefix, extended = np.sum(counts, axis=0)
        measure = pe.Measure(
            pe.TemplateMatching(m=1, tolerance=pe.StandardDeviationTolerance(0.5, reference="derived")), pe.entropy_rate
        )
        actual = pe.refined_composite_multiscale(X, measure=measure, scales=[scale])
        np.testing.assert_allclose(actual, [np.log(prefix / extended)], atol=1e-12, rtol=0)

    def test_derived_reference_refits_truncated_hierarchical_root(self):
        x = np.r_[X, 100.0]
        measure = pe.Measure(
            pe.TemplateMatching(m=1, tolerance=pe.StandardDeviationTolerance(0.5, reference="derived")), pe.entropy_rate
        )
        expected = [measure(X), measure((X[::2] + X[1::2]) / 2), measure((X[::2] - X[1::2]) / 2)]
        np.testing.assert_allclose(pe.hierarchical(x, measure=measure, depth=2), expected, atol=1e-12, rtol=0)


class TestSampleMatches(unittest.TestCase):
    def test_counts_match_brute_force_with_strict_threshold(self):
        x = np.array([0, 1, 0, 2, 0, 2, 0, 3], dtype=float)
        matches = pe.compute_statistic(x, pe.TemplateMatching(m=1, tolerance=1.0))
        self.assertEqual(matches.status, "ok")
        self.assertEqual(matches.n_templates, len(x) - 1)
        self.assertEqual(matches.n_samples, len(x))
        self.assertEqual((matches.matches_m, matches.matches_m1), _brute_match_counts(x, 2, 1.0))
        self.assertEqual(pe.entropy_rate(matches), pe.sample_entropy(x, m=1, tolerance=1.0))

    def test_undefined_matches_warn_only_on_evaluation(self):
        for x, status, expected in (([0, 0, 1], "no_matches_m1", np.inf), ([0, 1, 2], "no_matches_m", np.nan)):
            with self.subTest(x=x):
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    matches = pe.compute_statistic(x, pe.TemplateMatching(m=1, tolerance=0.5))
                    self.assertEqual((matches.status, matches.matches_m1), (status, 0))
                with self.assertWarns(RuntimeWarning):
                    actual = pe.entropy_rate(matches)
                np.testing.assert_equal(actual, expected)

    def test_m_zero_uses_all_sample_positions(self):
        matches = pe.compute_statistic([0, 1, 0, 1], pe.TemplateMatching(m=0, tolerance=0.5))
        self.assertEqual((matches.matches_m, matches.matches_m1), (6, 2))

    def test_one_template_is_too_short(self):
        with self.assertRaisesRegex(pe.InsufficientDataError, "at least 3"):
            pe.compute_statistic([0, 0], pe.TemplateMatching(m=1))


class TestToleranceRange(unittest.TestCase):
    def test_finite_tolerance_when_squaring_would_overflow_or_underflow(self):
        x = np.array([0, 0.5, 0, 1, 0, 0.5, 0, 1])
        for scale in (1e-200, 1e200):
            with self.subTest(scale=scale), np.errstate(all="raise"):
                matches = pe.compute_statistic(x * scale, pe.TemplateMatching(m=1))
                self.assertEqual((matches.matches_m, matches.matches_m1), (7, 3))
                self.assertAlmostEqual(matches.tolerance / scale, 0.2 * np.std(x))
                self.assertAlmostEqual(pe.sample_entropy(x * scale, m=1), np.log(7 / 3))

"""The distribution statistics of dispersion, spectral and slope entropy, and their named functions."""

import pickle
import unittest
from functools import partial
from typing import Any, get_type_hints

import numpy as np

import pyentrp as pe

X = np.random.default_rng(7).standard_normal(300)

# statistic, function of the statistic, the named function with the same settings, total outcomes
COMPOSITIONS: tuple[tuple[pe.Statistic[pe.Distribution], Any, Any, dict[str, Any], int], ...] = (
    (pe.DispersionPatterns(), pe.shannon, pe.dispersion_entropy, {}, 27),
    (
        pe.DispersionPatterns(classes=4, m=3, delay=2, mapping="linear", fluctuation=True),
        partial(pe.shannon, normalize=True),
        pe.dispersion_entropy,
        {"classes": 4, "m": 3, "delay": 2, "mapping": "linear", "fluctuation": True, "normalize": True},
        49,
    ),
    (
        pe.DispersionPatterns(classes=4, m=2),
        partial(pe.disequilibrium, normalize=True),
        pe.reverse_dispersion_entropy,
        {"classes": 4, "m": 2, "normalize": True},
        16,
    ),
    (pe.PowerSpectrum(), pe.shannon, pe.spectral_entropy, {}, 151),
    (
        pe.PowerSpectrum(fs=100, method="welch", nperseg=100, band=(5, 20)),
        partial(pe.shannon, normalize=True),
        pe.spectral_entropy,
        {"fs": 100, "method": "welch", "nperseg": 100, "band": (5, 20), "normalize": True},
        16,
    ),
    (pe.SingularSpectrum(), pe.shannon, pe.svd_entropy, {}, 3),
    (
        pe.SingularSpectrum(m=5, delay=4),
        partial(pe.shannon, normalize=True),
        pe.svd_entropy,
        {"m": 5, "delay": 4, "normalize": True},
        5,
    ),
    (pe.WaveletEnergy(), pe.shannon, pe.wavelet_entropy, {}, 5),
    (
        pe.WaveletEnergy(wavelet="db1", levels=3),
        partial(pe.shannon, normalize=True),
        pe.wavelet_entropy,
        {"wavelet": "db1", "levels": 3, "normalize": True},
        3,
    ),
    (pe.SlopePatterns(), pe.shannon, pe.slope_entropy, {}, 25),
    (
        pe.SlopePatterns(m=4, gamma=0.5, delta=0.1),
        pe.shannon,
        pe.slope_entropy,
        {"m": 4, "gamma": 0.5, "delta": 0.1},
        125,
    ),
)


class TestCompositions(unittest.TestCase):
    def test_named_function_is_the_composition(self):
        for statistic, functional, function, options, total_outcomes in COMPOSITIONS:
            with self.subTest(statistic=statistic):
                measure = pe.Measure(statistic, functional)
                self.assertEqual(measure(X), function(X, **options))
                self.assertEqual(pe.compute_statistic(X, statistic).total_outcomes, total_outcomes)

    def test_statistics_and_measures_are_values(self):
        for statistic, functional, *_ in COMPOSITIONS:
            with self.subTest(statistic=statistic):
                copy = pickle.loads(pickle.dumps(statistic))
                self.assertEqual(copy, statistic)
                self.assertEqual(hash(copy), hash(statistic))
                self.assertEqual(eval(repr(statistic), vars(pe)), statistic)
                self.assertEqual(
                    pickle.loads(pickle.dumps(pe.Measure(statistic, functional)))(X),
                    (pe.Measure(statistic, functional))(X),
                )
                get_type_hints(type(statistic))
                get_type_hints(type(statistic).fit)

    def test_rejected_settings(self):
        cases = (
            (pe.DispersionPatterns, {"classes": 1}, ValueError),
            (pe.DispersionPatterns, {"m": 0}, ValueError),
            (pe.DispersionPatterns, {"delay": 1.5}, TypeError),
            (pe.DispersionPatterns, {"mapping": "NCDF"}, ValueError),
            (pe.DispersionPatterns, {"m": 1, "fluctuation": True}, ValueError),
            (pe.PowerSpectrum, {"fs": 0}, ValueError),
            (pe.PowerSpectrum, {"fs": np.inf}, ValueError),
            (pe.PowerSpectrum, {"method": "fft"}, ValueError),
            (pe.PowerSpectrum, {"method": "welch", "nperseg": 1}, ValueError),
            (pe.PowerSpectrum, {"band": (0.2, 0.6)}, ValueError),
            (pe.SingularSpectrum, {"m": 0}, ValueError),
            (pe.SingularSpectrum, {"delay": 0}, ValueError),
            (pe.WaveletEnergy, {"wavelet": "sym4"}, ValueError),
            (pe.WaveletEnergy, {"levels": 1}, ValueError),
            (pe.SlopePatterns, {"m": 1}, ValueError),
            (pe.SlopePatterns, {"delta": -0.1}, ValueError),
            (pe.SlopePatterns, {"gamma": 0.1, "delta": 0.1}, ValueError),
        )
        for statistic, settings, error in cases:
            with self.subTest(statistic=statistic.__name__, settings=settings):
                self.assertRaises(error, statistic, **settings)


class TestOutcomes(unittest.TestCase):
    def test_wide_embedding_keeps_one_outcome_per_column(self):
        d = pe.compute_statistic(X[:6], pe.SingularSpectrum(m=5))
        self.assertIsNotNone(d.weights)
        self.assertEqual((d.total_outcomes, len(d.weights)), (5, 5))
        self.assertTrue(np.all(d.weights[2:] == 0))

    def test_constant_series_has_no_wavelet_energy(self):
        d = pe.compute_statistic(np.full(64, 0.1), pe.WaveletEnergy())
        self.assertEqual(d.status, "zero_weight")
        self.assertEqual(pe.shannon(d, normalize=True), 0.0)

    def test_series_too_short_for_the_levels(self):
        self.assertRaises(pe.InsufficientDataError, pe.compute_statistic, X[:20], pe.WaveletEnergy())
        self.assertRaises(pe.InsufficientDataError, pe.compute_statistic, X, pe.WaveletEnergy(levels=9))

    def test_long_slope_patterns_pool_across_series(self):
        """Patterns too long for an integer id keep outcomes that different series share."""
        statistic = pe.SlopePatterns(m=40)
        a, b = pe.compute_statistic(X, statistic), pe.compute_statistic(X[::-1], statistic)
        self.assertIsNotNone(a.outcomes)
        self.assertEqual(a.outcomes.shape[1], 39)
        pool = statistic.fit(X).pool
        self.assertIsNotNone(pool)
        self.assertAlmostEqual(pe.shannon(pool([a, a])), pe.shannon(a), places=12)
        self.assertEqual(pool([a, b]).total_outcomes, 5**39)

    def test_encoded_dispersion_patterns_give_the_distribution(self):
        statistic = pe.DispersionPatterns(classes=4, m=3, delay=2)
        encoded = statistic.encode(X)
        self.assertEqual((len(encoded.codes), encoded.m, encoded.delay), (len(X) - 4, 3, 2))
        self.assertEqual(pe.shannon(encoded.distribution()), pe.shannon(pe.compute_statistic(X, statistic)))
        self.assertEqual(encoded.outcome_space, pe.compute_statistic(X, statistic).outcome_space)


class TestDerivedSeries(unittest.TestCase):
    def test_dispersion_calibration(self):
        """Means keep the mapping of the original series, half differences center it, variances have their own."""
        statistic = pe.DispersionPatterns()
        bound = statistic.fit(X)
        original = pe.compute_statistic(X, statistic).outcome_space
        mean = bound.compute(pe.DerivedSeries(X[::2], 2, "mean"))
        difference = bound.compute(pe.DerivedSeries(X[::2], 2, "difference"))
        variances = [bound.compute(pe.DerivedSeries(X[j::2] ** 2, 2, "variance", j)) for j in range(2)]
        self.assertIsInstance(original, tuple)
        self.assertIsInstance(difference.outcome_space, tuple)
        self.assertEqual(mean.outcome_space, original)
        self.assertEqual(difference.outcome_space[-2:], (0.0, original[-1]))
        self.assertEqual(variances[0].outcome_space, variances[1].outcome_space)
        self.assertNotEqual(variances[0].outcome_space, original)

    def test_uint8_differences_do_not_wrap(self):
        x = np.array([200, 100, 200, 100, 200], dtype=np.uint8)
        for statistic in (pe.SlopePatterns(), pe.DispersionPatterns()):
            with self.subTest(statistic=statistic):
                self.assertEqual(
                    pe.shannon(pe.compute_statistic(x, statistic)),
                    pe.shannon(pe.compute_statistic(x.astype(float), statistic)),
                )

    def test_band_follows_the_sampling_frequency(self):
        bound = pe.PowerSpectrum(fs=100, band=(5, 20)).fit(X)
        self.assertEqual(bound.compute(pe.DerivedSeries(X[:200], 2)).total_outcomes, 61)
        self.assertRaises(pe.InsufficientDataError, bound.compute, pe.DerivedSeries(X[:100], 3))
        self.assertRaisesRegex(
            ValueError, "half differences", bound.compute, pe.DerivedSeries(X[:200], 2, "difference")
        )
        pe.PowerSpectrum().fit(X).compute(pe.DerivedSeries(X[:200], 2, "difference"))


if __name__ == "__main__":
    unittest.main()

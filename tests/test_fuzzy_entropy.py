import math
import unittest

import numpy as np

import pyentrp as pe
from tests._entropy_test_data import TIME_SERIES, TS_SAMPLE_ENTROPY


def _brute_fuzzy(series, m, tolerance, n):
    """Calculate reference FuzzyEn with centred templates and exp(-(d / r) ** n) similarity."""
    series = np.asarray(series, dtype=float)
    count = len(series) - m

    def phi(length):
        vectors = [series[i : i + length] - np.mean(series[i : i + length]) for i in range(count)]
        total = 0.0
        pairs = 0
        for i in range(count):
            for j in range(i + 1, count):
                d = np.max(np.abs(vectors[i] - vectors[j]))
                total += math.exp(-((d / tolerance) ** n))
                pairs += 1
        return total / pairs

    return -math.log(phi(m + 1) / phi(m))


class TestFuzzyEntropy(unittest.TestCase):
    def test_fuzzy_entropy_basic(self):
        """Return finite fuzzy entropy with explicit and default tolerance."""
        signal = np.cos(np.linspace(start=0, stop=30, num=100))
        fe = pe.fuzzy_entropy(signal, m=2, tolerance=0.2 * np.std(signal), exponent=2)
        self.assertIsInstance(fe, float)
        self.assertTrue(np.isfinite(fe))
        self.assertGreater(fe, 0.0)

        fe_default = pe.fuzzy_entropy(signal, m=2)
        np.testing.assert_allclose(fe, fe_default)

    def test_fuzzy_entropy_deterministic_and_sinusoidal(self):
        """Return expected fuzzy entropy for deterministic signals."""
        signal = np.cos(np.linspace(start=0, stop=30, num=100))
        fe = pe.fuzzy_entropy(signal, m=2)
        np.testing.assert_allclose(fe, 0.60045352, rtol=1e-5)

        fe_ts = pe.fuzzy_entropy(TS_SAMPLE_ENTROPY, m=2)
        self.assertTrue(np.isfinite(fe_ts))
        self.assertGreater(fe_ts, 0.0)

    def test_fuzzy_entropy_matches_brute_force(self):
        """Agree with an independent brute-force FuzzyEn for several parameter sets."""
        local_rng = np.random.default_rng(5)
        series = local_rng.standard_normal(70)
        for m, exponent in ((1, 2), (2, 2), (3, 1), (2, 4)):
            with self.subTest(m=m, exponent=exponent):
                tol = 0.25 * np.std(series)
                expected = _brute_fuzzy(series, m, tol, exponent)
                got = pe.fuzzy_entropy(series, m=m, tolerance=tol, exponent=exponent)
                np.testing.assert_allclose(got, expected, rtol=1e-10)

    def test_fuzzy_entropy_baseline_and_scale_invariance(self):
        """Ignore additive offsets and positive rescaling with the default tolerance."""
        local_rng = np.random.default_rng(21)
        series = local_rng.standard_normal(150)
        base = pe.fuzzy_entropy(series)
        np.testing.assert_allclose(pe.fuzzy_entropy(series + 5.0), base, rtol=1e-9)
        np.testing.assert_allclose(pe.fuzzy_entropy(series * 3.0), base, rtol=1e-9)

    def test_fuzzy_entropy_constant_signal(self):
        """Return zero fuzzy entropy for constant signals."""
        constant_ts = np.ones(50)
        self.assertEqual(pe.fuzzy_entropy(constant_ts), 0.0)
        self.assertEqual(pe.fuzzy_entropy(constant_ts, tolerance=0.2), 0.0)
        self.assertEqual(pe.fuzzy_entropy([5] * 20), 0.0)

    def test_fuzzy_entropy_smoothness_vs_tolerance(self):
        """Decrease fuzzy entropy as tolerance increases."""
        signal = np.cos(np.linspace(start=0, stop=30, num=100))
        tolerances = [0.1, 0.2, 0.3, 0.4, 0.5]
        fe_values = [pe.fuzzy_entropy(signal, m=2, tolerance=tol) for tol in tolerances]
        for i in range(len(fe_values) - 1):
            self.assertGreater(fe_values[i], fe_values[i + 1])

    def test_fuzzy_entropy_varying_n(self):
        """Return finite fuzzy entropy across boundary weights."""
        signal = np.cos(np.linspace(start=0, stop=30, num=100))
        fe_n1 = pe.fuzzy_entropy(signal, m=2, exponent=1)
        fe_n2 = pe.fuzzy_entropy(signal, m=2, exponent=2)
        fe_n4 = pe.fuzzy_entropy(signal, m=2, exponent=4)
        for val in (fe_n1, fe_n2, fe_n4):
            self.assertTrue(np.isfinite(val))
            self.assertGreater(val, 0.0)

    def test_fuzzy_entropy_long_series(self):
        """Handle fuzzy entropy calculations for a long time series."""
        rng_local = np.random.default_rng(999)
        long_ts = rng_local.standard_normal(1200)
        fe = pe.fuzzy_entropy(long_ts, m=2)
        self.assertTrue(np.isfinite(fe))
        self.assertGreater(fe, 1.5)

    def test_fuzzy_entropy_vanished_similarity_warning(self):
        """Warn and return NaN when fuzzy similarities vanish."""
        extreme_ts = [1.0, 1000.0, 100000.0, 10000000.0, 1000000000.0]
        with self.assertWarns(RuntimeWarning):
            fe = pe.fuzzy_entropy(extreme_ts, m=1, tolerance=1e-12, exponent=2)
        self.assertTrue(np.isnan(fe))

    def test_fuzzy_entropy_subnormal_similarity(self):
        """Keep the logarithm finite when the ratio of similarities would overflow."""
        with np.errstate(over="raise"):
            value = pe.fuzzy_entropy([0, 0, 54], m=1, tolerance=1)
        self.assertAlmostEqual(value, 729.0, places=6)

    def test_fuzzy_entropy_input_types(self):
        """Return equivalent fuzzy entropy for supported input and parameter types."""
        list_data = [1, 3, 2, 5, 4, 7, 6, 8, 2, 4]
        np_float = np.array(list_data, dtype=float)
        np_int = np.array(list_data, dtype=int)
        res_list = pe.fuzzy_entropy(list_data, m=2)
        res_float = pe.fuzzy_entropy(np_float, m=2)
        res_int = pe.fuzzy_entropy(np_int, m=2)
        self.assertAlmostEqual(res_list, res_float)
        self.assertAlmostEqual(res_list, res_int)
        self.assertAlmostEqual(res_list, pe.fuzzy_entropy(list_data, m=np.int64(2)))

    def test_fuzzy_entropy_invalid_values(self):
        """Reject out-of-range parameters, bad shapes and non-finite data with ValueError."""
        self.assertRaises(ValueError, pe.fuzzy_entropy, TIME_SERIES, m=0)
        self.assertRaises(ValueError, pe.fuzzy_entropy, TIME_SERIES, m=-1)
        self.assertRaises(ValueError, pe.fuzzy_entropy, TIME_SERIES, exponent=0)
        self.assertRaises(ValueError, pe.fuzzy_entropy, TIME_SERIES, exponent=-2)
        self.assertRaises(ValueError, pe.fuzzy_entropy, TIME_SERIES, tolerance=0)
        self.assertRaises(ValueError, pe.fuzzy_entropy, TIME_SERIES, tolerance=-0.1)
        self.assertRaises(ValueError, pe.fuzzy_entropy, TIME_SERIES, tolerance=float("nan"))
        self.assertRaises(ValueError, pe.fuzzy_entropy, np.zeros((3, 3)))
        self.assertRaises(ValueError, pe.fuzzy_entropy, [1, 2, 3], m=2)
        self.assertRaises(ValueError, pe.fuzzy_entropy, [1.0, np.nan, 3.0, 4.0, 5.0])
        self.assertRaises(ValueError, pe.fuzzy_entropy, [1.0, np.inf, 3.0, 4.0, 5.0])

    def test_fuzzy_entropy_invalid_types(self):
        """Reject a non-integer m with TypeError."""
        self.assertRaises(TypeError, pe.fuzzy_entropy, TIME_SERIES, m=2.5)
        self.assertRaises(TypeError, pe.fuzzy_entropy, TIME_SERIES, m=2.0)


class TestFuzzyExtremeAmplitudes(unittest.TestCase):
    def test_amplitude_does_not_change_the_value(self):
        """Keep the sums of templates and 1 / tolerance finite at both ends of the float range."""
        x = np.random.default_rng(0).standard_normal(300)
        scales = (1.7e308 / np.abs(x).max(), 1e-310)
        for m in (1, 2, 3):
            expected = pe.fuzzy_entropy(x, m=m)
            for scale in scales:
                with self.subTest(m=m, scale=scale), np.errstate(over="raise", invalid="raise"):
                    self.assertAlmostEqual(pe.fuzzy_entropy(x * scale, m=m), expected, places=9)

    def test_smallest_tolerance_on_large_values_gives_nan(self):
        x = np.random.default_rng(0).standard_normal(100) * 4e307
        with np.errstate(all="ignore"), self.assertWarnsRegex(RuntimeWarning, "vanished"):
            self.assertTrue(math.isnan(pe.fuzzy_entropy(x, tolerance=math.ulp(0.0))))

    def test_no_warning_for_distances_that_overflow(self):
        """A distance of inf has a similarity of 0, so it needs no warning."""
        x = np.random.default_rng(0).standard_normal(100)
        for exponent in (1, 2, 3):
            with self.subTest(exponent=exponent), np.errstate(over="raise"):
                self.assertAlmostEqual(
                    pe.fuzzy_entropy(x * 1e200, tolerance=1e200, exponent=exponent),
                    pe.fuzzy_entropy(x, tolerance=1.0, exponent=exponent),
                    places=9,
                )
                with self.assertWarnsRegex(RuntimeWarning, "vanished"):
                    pe.fuzzy_entropy(x * 1e200, tolerance=1.0, exponent=exponent)

    def test_nan_similarity_is_not_ok(self):
        matches = pe.FuzzyTemplateMatches(
            m=2, tolerance=1.0, exponent=2.0, n_samples=10, similarity_m=float("nan"), similarity_m1=0.5
        )
        self.assertEqual(matches.status, pe.FuzzyStatus.ZERO_SIMILARITY)


class TestFuzzySign(unittest.TestCase):
    def test_constant_series_explicit_tolerance_is_positive_zero(self):
        """Return +0.0 (not -0.0) for a constant series with an explicit tolerance."""
        value = pe.fuzzy_entropy(np.ones(50), tolerance=0.2)
        self.assertEqual(np.copysign(1.0, value), 1.0)


class TestFuzzyConstantSeries(unittest.TestCase):
    def test_constant_float_series_is_zero(self):
        """Return +0.0 for constant series whose std is a tiny nonzero number, e.g. np.full(61, 0.1)."""
        for value in (0.1, 0.3, 1 / 3, 7.0):
            series = np.full(61, value)
            res = pe.fuzzy_entropy(series, m=2)
            self.assertEqual(res, 0.0)
            self.assertEqual(math.copysign(1.0, res), 1.0)
            # same as any explicit tolerance
            self.assertEqual(pe.fuzzy_entropy(series, m=2, tolerance=0.5), res)

    def test_refined_composite_with_tiny_tolerance(self):
        """Pool perfect similarities for constant series even with a subnormal tolerance."""
        x = np.full(61, 0.1)
        tolerance = float(np.nextafter(0.0, 1.0))
        with np.errstate(invalid="raise", over="raise"):
            values = pe.refined_composite_multiscale(
                x,
                measure=pe.Measure(pe.FuzzyTemplateMatching(tolerance=tolerance), pe.entropy_rate),
                scales=range(1, 4),
            )
        np.testing.assert_array_equal(values, np.zeros(3))

import math
import unittest
import warnings

import numpy as np

import pyentrp as pe
from tests._entropy_test_data import RANDOM_TIME_SERIES, TS_SAMPLE_ENTROPY
from tests._template_match_reference import _brute_match_counts

METHODS = (pe.multiscale, pe.composite_multiscale, pe.refined_composite_multiscale)
SIGNAL = np.cos(np.linspace(start=0, stop=30, num=100))


def _brute_rcmse(series, sample_length, scale, tolerance):
    """Pool counts over the coarse-grained series of all offsets at each scale for reference RCMSE."""
    out = []
    for k in range(1, scale + 1):
        n_prefix = n_full = 0
        for j in range(k):
            coarse = pe.coarse_grain(series[j:], scale=k)
            a, b = _brute_match_counts(coarse, sample_length, tolerance)
            n_prefix += a
            n_full += b
        out.append(-math.log(n_full / n_prefix))
    return np.array(out)


class TestReferenceValues(unittest.TestCase):
    def test_multiscale(self):
        """Calculate multiscale sample entropy across the requested scales."""
        tolerance = 0.1 * np.std(RANDOM_TIME_SERIES)
        res = pe.multiscale(
            RANDOM_TIME_SERIES,
            measure=pe.Measure(pe.TemplateMatching(m=3, tolerance=tolerance), pe.entropy_rate),
            scales=range(1, 5),
        )
        np.testing.assert_allclose(res, np.array([3.178054, 3.178054, 2.890372, 3.401197]), rtol=1e-6)

    def test_composite_multiscale(self):
        """Calculate composite multiscale sample entropy across scales."""
        res = pe.composite_multiscale(
            SIGNAL,
            measure=pe.Measure(pe.TemplateMatching(m=2, tolerance=0.1 * np.std(SIGNAL)), pe.entropy_rate),
            scales=range(1, 4),
        )
        np.testing.assert_allclose(res, np.array([0.33085424, 0.19283124, 0.94056984]))

    def test_refined_composite_multiscale(self):
        """Return expected refined composite values for a sinusoidal signal."""
        res = pe.refined_composite_multiscale(
            SIGNAL,
            measure=pe.Measure(pe.TemplateMatching(m=2, tolerance=0.1 * np.std(SIGNAL)), pe.entropy_rate),
            scales=range(1, 4),
        )
        np.testing.assert_allclose(res, np.array([0.33085424, 0.19237189, 0.90078655]))


class TestRCMSE(unittest.TestCase):
    def test_random_input_is_finite_and_positive(self):
        """Return finite positive values for random input."""
        res = pe.refined_composite_multiscale(
            RANDOM_TIME_SERIES, measure=pe.Measure(pe.TemplateMatching(m=2), pe.entropy_rate), scales=range(1, 5)
        )
        self.assertEqual(res.shape, (4,))
        self.assertTrue(np.all(np.isfinite(res)))
        self.assertTrue(np.all(res > 0))

    def test_matches_brute_force(self):
        """Agree with an independent brute-force RCMSE at several scales."""
        series = np.random.default_rng(3).standard_normal(150)
        tolerance = 0.4 * np.std(series)  # wide enough that every pooled count is positive
        for sample_length in (1, 2, 3):
            expected = _brute_rcmse(series, sample_length, 3, tolerance)
            res = pe.refined_composite_multiscale(
                series,
                measure=pe.Measure(pe.TemplateMatching(m=sample_length - 1, tolerance=tolerance), pe.entropy_rate),
                scales=range(1, 4),
            )
            np.testing.assert_allclose(res, expected, rtol=1e-10)

    def test_short_series_resilience(self):
        """Pool matches across offsets for a short time series."""
        ts = np.random.default_rng(42).random(40)
        tolerance = 0.2 * np.std(ts)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cmse_res = pe.composite_multiscale(
                ts,
                measure=pe.Measure(pe.TemplateMatching(m=2, tolerance=tolerance), pe.entropy_rate),
                scales=range(1, 5),
            )
            rcmse_res = pe.refined_composite_multiscale(
                ts,
                measure=pe.Measure(pe.TemplateMatching(m=2, tolerance=tolerance), pe.entropy_rate),
                scales=range(1, 5),
            )

        # Standard CMSE gives NaN or Inf on this short series at scale 3 and 4
        self.assertFalse(np.isfinite(cmse_res[2]))
        self.assertTrue(np.isnan(cmse_res[3]))
        # RCMSE pools template matches across offsets and yields finite values
        self.assertTrue(np.all(np.isfinite(rcmse_res[2:])))
        np.testing.assert_allclose(rcmse_res[2:], np.array([1.60943791, 1.38629436]))


class TestUndefinedValues(unittest.TestCase):
    def test_zero_matches_warn_and_give_nan(self):
        """Warn once and return NaN for a scale without any matching template."""
        for method in METHODS:
            with self.subTest(method=method.__name__):
                with self.assertWarns(RuntimeWarning):
                    res = method(
                        [1.0, 10.0, 100.0, 1000.0, 10000.0],
                        measure=pe.Measure(pe.TemplateMatching(m=1, tolerance=0.01), pe.entropy_rate),
                        scales=[1],
                    )
                self.assertEqual(res.shape, (1,))
                self.assertTrue(np.isnan(res[0]))


class TestInputs(unittest.TestCase):
    def test_input_types(self):
        """Accept lists and integer arrays."""
        for method in METHODS:
            with self.subTest(method=method.__name__):
                expected = method(
                    np.array(TS_SAMPLE_ENTROPY, dtype=float),
                    measure=pe.Measure(pe.TemplateMatching(m=1), pe.entropy_rate),
                    scales=range(1, 3),
                )
                np.testing.assert_allclose(
                    method(
                        TS_SAMPLE_ENTROPY,
                        measure=pe.Measure(pe.TemplateMatching(m=1), pe.entropy_rate),
                        scales=range(1, 3),
                    ),
                    expected,
                )
                np.testing.assert_allclose(
                    method(
                        np.array(TS_SAMPLE_ENTROPY),
                        measure=pe.Measure(pe.TemplateMatching(m=1), pe.entropy_rate),
                        scales=range(1, 3),
                    ),
                    expected,
                )

    def test_default_tolerance_uses_original_series(self):
        """Keep the default tolerance fixed at 0.2 * std of the original series."""
        series = np.random.default_rng(11).standard_normal(200)
        for method in METHODS:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(series, measure=pe.Measure(pe.TemplateMatching(m=1), pe.entropy_rate), scales=range(1, 4)),
                    method(
                        series,
                        measure=pe.Measure(pe.TemplateMatching(m=1, tolerance=0.2 * np.std(series)), pe.entropy_rate),
                        scales=range(1, 4),
                    ),
                )

    def test_explicit_twenty_scale_grid(self):
        """Request all twenty scales explicitly and recover the first five."""
        x = RANDOM_TIME_SERIES[:600]
        self.assertRaises(TypeError, pe.multiscale, x, measure=pe.Measure(pe.TemplateMatching(m=1), pe.entropy_rate))
        default = pe.multiscale(x, measure=pe.Measure(pe.TemplateMatching(m=1), pe.entropy_rate), scales=range(1, 21))
        self.assertEqual(default.shape, (20,))
        np.testing.assert_array_equal(
            default[:5],
            pe.multiscale(x, measure=pe.Measure(pe.TemplateMatching(m=1), pe.entropy_rate), scales=range(1, 6)),
        )


class TestValidation(unittest.TestCase):
    def test_invalid_series(self):
        """Reject bad shapes and non-finite data with ValueError."""
        measure = pe.Measure(pe.TemplateMatching(m=1), pe.entropy_rate)
        for method in METHODS:
            for series in (np.zeros((3, 3)), [*TS_SAMPLE_ENTROPY, np.nan], [*TS_SAMPLE_ENTROPY, np.inf]):
                with self.subTest(method=method.__name__, series=np.shape(series)):
                    self.assertRaises(ValueError, method, series, measure=measure, scales=range(1, 3))

    def test_invalid_settings(self):
        """Reject an out-of-range or non-integer m and a tolerance that is not positive, before any series."""
        self.assertRaises(ValueError, pe.TemplateMatching, m=-1)
        self.assertRaises(TypeError, pe.TemplateMatching, m=1.5)
        for tolerance in (0, -1.0, float("nan")):
            with self.subTest(tolerance=tolerance):
                self.assertRaises(ValueError, pe.TemplateMatching, m=1, tolerance=tolerance)


class TestConstantSeries(unittest.TestCase):
    """A constant series has std 0. The default tolerance must not turn that into NaN, inf or an error."""

    def _assert_positive_zeros(self, values):
        np.testing.assert_array_equal(values, 0.0)
        self.assertTrue(np.all(np.copysign(1.0, values) == 1.0), values)

    def test_every_method_returns_zero_at_every_scale(self):
        """Return +0.0 at every scale, without warnings."""
        for series in (np.full(60, 3.0), np.full(60, 0.1)):
            for method in METHODS:
                with self.subTest(method=method.__name__, value=series[0]), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    self._assert_positive_zeros(
                        method(
                            series, measure=pe.Measure(pe.TemplateMatching(m=2), pe.entropy_rate), scales=range(1, 4)
                        )
                    )

"""Scales, batches, warnings and diagnostics of the multiscale procedures."""

import pickle
import typing
import unittest
import warnings
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from types import SimpleNamespace

import numpy as np

import pyentrp as pe

PROCEDURES = (pe.multiscale, pe.composite_multiscale, pe.refined_composite_multiscale)


@dataclass(frozen=True)
class Length:
    """The length of each series."""

    min_length: int = 1

    def fit(self, original):
        return pe.FittedStatistic(lambda derived: len(derived.series), self.min_length, sum)


@dataclass(frozen=True)
class Exceedances:
    """How many samples lie below a threshold, and how many do not."""

    below: int
    above: int

    @property
    def status(self):
        return "ok" if self.above else "none_above"


def count_from(threshold, series):
    above = int(np.count_nonzero(series >= threshold))
    return Exceedances(len(series) - above, above)


def add_exceedances(parts):
    return Exceedances(sum(part.below for part in parts), sum(part.above for part in parts))


@dataclass(frozen=True)
class AboveMean:
    """Count the samples that reach the mean of the original series."""

    def fit(self, original):
        threshold = float(np.mean(original))
        return pe.FittedStatistic(lambda derived: count_from(threshold, derived.series), pool=add_exceedances)


def exceedance_entropy(counts):
    return pe.shannon(pe.Distribution.from_counts([counts.below, counts.above]))


class TestScaleGrids(unittest.TestCase):
    def test_preserve_requested_order_after_a_short_scale(self):
        calls = []

        def first(series):
            calls.append(series.copy())
            return series[0]

        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            result = pe.multiscale(np.arange(12), func=first, scales=[3, 20, 1, 40, 2])
        np.testing.assert_array_equal(result, [1, np.nan, 0, np.nan, 0.5])
        self.assertEqual([len(series) for series in calls], [4, 12, 6])
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].filename, __file__)

    def test_scale_grid_validation(self):
        for invalid in ([], [1, 1], [0], [-1]):
            with self.subTest(scales=invalid), self.assertRaises(ValueError):
                pe.multiscale([1, 2], func=np.mean, scales=invalid)
        for invalid in ([2.5], {1, 2}):
            with self.subTest(scales=invalid), self.assertRaises(TypeError):
                pe.multiscale([1, 2], func=np.mean, scales=invalid)
        self.assertEqual(pe.multiscale([1, 2], func=np.mean, scales=[np.int64(1)])[0], 1.5)

    def test_validate_modes(self):
        for procedure in (pe.multiscale, pe.composite_multiscale):
            with self.assertRaisesRegex(TypeError, "takes a Measure.*func="):
                procedure([1, 2], measure=np.mean, scales=[1])
            with self.assertRaisesRegex(TypeError, "exactly one"):
                procedure([1, 2], func=np.mean, measure=pe.Measure(Length(), float), scales=[1])
            with self.assertRaisesRegex(TypeError, "exactly one"):
                procedure([1, 2], scales=[1])
        with self.assertRaisesRegex(TypeError, "takes a Measure"):
            pe.refined_composite_multiscale([1, 2], measure=np.mean, scales=[1])
        with self.assertRaisesRegex(TypeError, "function of a series"):
            pe.hierarchical([1, 2], func="mean")
        with self.assertRaises(ValueError):
            pe.multiscale([1, 2], measure=pe.Measure(Length(), float), scales=[1], coarse_graining="median")

    def test_a_kind_that_the_settings_cannot_describe_is_rejected_when_computed(self):
        measure = pe.Measure(pe.TemplateMatching(tolerance=1.0), pe.entropy_rate)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            pe.hierarchical([1], measure=measure)
        relative = pe.Measure(pe.TemplateMatching(), pe.entropy_rate)
        for procedure in PROCEDURES:
            with self.subTest(procedure=procedure.__name__), self.assertRaisesRegex(ValueError, "Variance"):
                procedure(np.arange(16), measure=relative, scales=[2], coarse_graining="variance")

    def test_func_errors_propagate(self):
        def custom(series):
            raise ValueError("custom failure")

        for procedure, grid in ((pe.multiscale, {"scales": [1]}), (pe.hierarchical, {"depth": 2})):
            with self.assertRaisesRegex(ValueError, "custom failure"):
                procedure([1, 2, 3, 4], func=custom, **grid)

    def test_variance_at_scale_one_is_nan_without_a_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pe.multiscale([1, 3, 2, 6], scales=[1, 2], func=np.sum, coarse_graining="variance")
        np.testing.assert_array_equal(result, [np.nan, 10])

    def test_one_warning_per_call_at_the_caller(self):
        x = np.arange(10).reshape(2, 5)
        for procedure, grid in (*((p, {"scales": [3, 4, 5]}) for p in PROCEDURES), (pe.hierarchical, {"depth": 4})):
            with self.subTest(procedure=procedure.__name__), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                procedure(x, measure=pe.Measure(Length(2), float), axis=1, **grid)
                self.assertEqual([(w.category, w.filename) for w in seen], [(RuntimeWarning, __file__)])

    def test_annotations_resolve_at_runtime(self):
        for function in (
            *PROCEDURES,
            pe.hierarchical,
            pe.coarse_grain,
            pe.MultiscaleResult,
            pe.MultiscaleResult.attribute,
        ):
            with self.subTest(function=function.__name__):
                self.assertTrue(typing.get_type_hints(function))


class TestCoarseGrain(unittest.TestCase):
    def test_blocks(self):
        x = np.array([1.0, 3, 5, 7, 9])
        np.testing.assert_array_equal(pe.coarse_grain(x, scale=2), [2, 6])
        np.testing.assert_array_equal(pe.coarse_grain(x, scale=2, method="variance"), [2, 2])
        same = pe.coarse_grain(x, scale=1)
        np.testing.assert_array_equal(same, x)
        self.assertFalse(np.shares_memory(same, x))
        self.assertEqual(pe.coarse_grain([1, 2], scale=1).dtype, np.float64)

    def test_constant_blocks_and_large_values_stay_exact(self):
        np.testing.assert_array_equal(pe.coarse_grain(np.full(21, 0.1), scale=7, method="variance"), 0)
        np.testing.assert_array_equal(pe.coarse_grain(np.full(4, 1e308), scale=2), 1e308)

    def test_validation(self):
        for kwargs in ({"scale": 0}, {"scale": 1, "method": "variance"}, {"scale": 2, "method": "median"}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                pe.coarse_grain([1, 2], **kwargs)
        self.assertRaises(TypeError, pe.coarse_grain, [1, 2], scale=2.0)
        self.assertRaises(ValueError, pe.coarse_grain, [[1, 2]], scale=1)
        self.assertRaises(ValueError, pe.coarse_grain, [1, np.nan], scale=1)


class TestBatches(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(48).reshape(2, 8, 3)

    def test_batches_require_explicit_axis_and_preserve_remaining_order(self):
        with self.assertRaises(ValueError):
            pe.multiscale(self.x, func=np.mean, scales=[1])
        result = pe.multiscale(self.x, func=np.mean, scales=[2, 1], axis=1)
        expected = np.repeat(self.x.mean(axis=1)[..., None], 2, axis=-1)
        np.testing.assert_array_equal(result, expected)
        self.assertRaises(ValueError, pe.multiscale, np.ones((0, 4)), func=np.mean, scales=[1], axis=1)

    def test_the_tree_truncates_after_calibration(self):
        originals = []

        @dataclass(frozen=True)
        class Mean:
            def fit(self, original):
                originals.append(original.copy())
                return pe.FittedStatistic(lambda derived: np.mean(derived.series))

        x = self.x[:, :7]
        actual = pe.hierarchical(x, measure=pe.Measure(Mean(), float), axis=1, depth=2)
        self.assertEqual(actual.shape, (2, 3, 3))
        np.testing.assert_array_equal(actual[..., 0], x[:, :4].mean(axis=1))
        np.testing.assert_array_equal(actual[..., 1], actual[..., 0])
        np.testing.assert_array_equal(actual[..., 2], -1.5)
        np.testing.assert_array_equal(originals, np.moveaxis(x, 1, -1).reshape(6, 7))

    def test_named_results(self):
        measure = pe.Measure(np.asarray, {"mean": np.mean, "max": np.max})
        actual = pe.composite_multiscale(self.x, measure=measure, axis=1, scales=[2, 1])
        np.testing.assert_array_equal(actual["mean"][..., 1], self.x.mean(axis=1))
        np.testing.assert_array_equal(actual["max"][..., 1], self.x.max(axis=1))
        np.testing.assert_array_equal(actual["mean"][..., 0], self.x.mean(axis=1))
        np.testing.assert_array_equal(actual["max"][..., 0], self.x.max(axis=1) - 3)


class TestSampleEntropyResults(unittest.TestCase):
    def test_status_and_match_counts_follow_value_outcome_space_in_a_batch(self):
        x = [[0, 1, 2], [0, 0, 1], [0, 0, 0]]
        measure = pe.Measure(pe.TemplateMatching(m=1, tolerance=0.5), pe.entropy_rate)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = pe.multiscale(x, measure=measure, scales=[2, 1], axis=1, diagnostics=True)
            expected = pe.multiscale(x, measure=measure, scales=[2, 1], axis=1)
        self.assertEqual(result.coordinates, (2, 1))
        np.testing.assert_array_equal(result.values, expected)
        np.testing.assert_array_equal(result.values[:, 1], [np.nan, np.inf, 0.0])
        np.testing.assert_array_equal(result.status[:, 0], "too_short")
        np.testing.assert_array_equal(result.status[:, 1], ["no_matches_m", "no_matches_m1", "ok"])
        np.testing.assert_array_equal(result.n_samples, [[1, 3]] * 3)
        np.testing.assert_array_equal(result.attribute("matches_m"), [[np.nan, 0], [np.nan, 1], [np.nan, 1]])
        np.testing.assert_array_equal(result.attribute("matches_m1"), [[np.nan, 0], [np.nan, 0], [np.nan, 1]])
        np.testing.assert_array_equal(result.attribute("tolerance")[:, 1], 0.5)

    def test_tolerance_from_each_derived_series(self):
        signal = np.random.default_rng(0).normal(size=400)
        statistic = pe.TemplateMatching(m=1, tolerance=pe.StandardDeviationTolerance(0.3, reference="derived"))
        measure = pe.Measure(statistic, pe.entropy_rate)
        result = pe.multiscale(signal, measure=measure, scales=[4, 1, 2], diagnostics=True)
        expected = [0.3 * pe.coarse_grain(signal, scale=scale).std() for scale in result.coordinates]
        np.testing.assert_allclose(result.attribute("tolerance"), expected, rtol=1e-12)


class TestResultOfAUserStatistic(unittest.TestCase):
    def setUp(self):
        self.x = [0, 0, 0, 2, 2, 11]
        self.measure = pe.Measure(AboveMean(), exceedance_entropy)

    def test_keeps_the_statistic_behind_each_value(self):
        result = pe.multiscale(self.x, scales=[2, 1], measure=self.measure, diagnostics=True)
        self.assertIsInstance(result, pe.MultiscaleResult)
        self.assertEqual(result.coordinates, (2, 1))
        np.testing.assert_array_equal(result.values, pe.multiscale(self.x, scales=[2, 1], measure=self.measure))
        self.assertEqual(result.statistics.tolist(), [Exceedances(2, 1), Exceedances(5, 1)])
        np.testing.assert_array_equal(result.status, ["ok", "ok"])
        np.testing.assert_array_equal(result.n_samples, [3, 6])
        np.testing.assert_array_equal(result.attribute("above"), [1, 1])
        for array in (
            result.values,
            result.statistics,
            result.status,
            result.n_samples,
            result.attribute("below"),
        ):
            self.assertFalse(array.flags.writeable)

    def test_refined_keeps_the_pooled_statistic(self):
        result = pe.refined_composite_multiscale(self.x, scales=[2], measure=self.measure, diagnostics=True)
        self.assertEqual(result.statistics.tolist(), [Exceedances(4, 1)])
        np.testing.assert_array_equal(result.n_samples, [3])
        np.testing.assert_allclose(result.values, [0.7219280948873623], rtol=0, atol=1e-12)

    def test_composite_keeps_the_statistic_of_every_offset(self):
        result = pe.composite_multiscale(self.x, scales=[1, 2], measure=self.measure, diagnostics=True)
        self.assertEqual(result.statistics[1], (Exceedances(2, 1), Exceedances(2, 0)))
        self.assertEqual(result.attribute("above")[1], (1, 0))
        np.testing.assert_array_equal(result.status, ["ok", "none_above"])
        np.testing.assert_array_equal(
            result.values, pe.composite_multiscale(self.x, scales=[1, 2], measure=self.measure)
        )

    def test_only_a_string_is_a_status(self):
        class Fit(StrEnum):
            OK = "ok"
            FAILED = "failed"

        for given, expected in ((0, "ok"), (None, "ok"), ("failed", "failed"), (Fit.FAILED, "failed"), (Fit.OK, "ok")):
            with self.subTest(status=given):
                measure = pe.Measure(
                    partial(lambda status, series: SimpleNamespace(status=status), given), lambda value: 1.0
                )
                result = pe.multiscale([1, 2, 3], measure=measure, scales=[1], diagnostics=True)
                self.assertEqual(result.status.tolist(), [expected])

    def test_hierarchical_reports_node_positions(self):
        result = pe.hierarchical(self.x, depth=2, measure=self.measure, diagnostics=True)
        self.assertEqual(result.coordinates, (0, 1, 2))
        np.testing.assert_array_equal(result.n_samples, [4, 2, 2])
        np.testing.assert_array_equal(result.status, ["none_above", "none_above", "none_above"])

    def test_status_says_why_there_is_no_statistic(self):
        def compute(derived):
            if len(derived.series) == 3:
                raise pe.InsufficientDataError("three are too few")
            return count_from(1, derived.series)

        @dataclass(frozen=True)
        class Picky:
            def fit(self, original):
                return pe.FittedStatistic(compute, min_length=2)

        measure = pe.Measure(Picky(), {"H": exceedance_entropy})
        with self.assertWarnsRegex(RuntimeWarning, "at scale 2: three are too few"):
            result = pe.multiscale(
                self.x, scales=[1, 2, 6], coarse_graining="variance", measure=measure, diagnostics=True
            )
        np.testing.assert_array_equal(result.status, ["undefined_variance", "insufficient_data", "too_short"])
        np.testing.assert_array_equal(result.n_samples, [0, 3, 1])
        self.assertEqual(result.statistics.tolist(), [None, None, None])
        np.testing.assert_array_equal(result.attribute("above"), [np.nan] * 3)
        np.testing.assert_array_equal(result.values["H"], [np.nan] * 3)
        self.assertFalse(result.values["H"].flags.writeable)


class TestPickledArrays(unittest.TestCase):
    """Arrays that are documented as read-only stay so after pickling, as when a worker process returns them."""

    def test_multiscale_result(self):
        x = np.arange(20.0) % 3
        for functional in (pe.shannon, {"H": pe.shannon}):
            with self.subTest(functional=functional):
                measure = pe.Measure(pe.OrdinalPatterns(order=2), functional)
                result = pe.multiscale(x, measure=measure, scales=[1, 2], diagnostics=True)
                restored = pickle.loads(pickle.dumps(result))
                values = restored.values["H"] if isinstance(restored.values, dict) else restored.values
                for array in (values, restored.statistics, restored.status, restored.n_samples):
                    self.assertFalse(array.flags.writeable)
                self.assertEqual(restored.coordinates, result.coordinates)

    def test_pattern_sequence(self):
        x = np.random.default_rng(0).standard_normal(100)
        for statistic in (pe.OrdinalPatterns(weights=pe.VarianceWeights()), pe.DispersionPatterns(classes=20, m=20)):
            with self.subTest(statistic=statistic):
                sequence = statistic.encode(x)
                restored = pickle.loads(pickle.dumps(sequence))
                np.testing.assert_array_equal(restored.codes, sequence.codes)
                self.assertFalse(restored.codes.flags.writeable)
                self.assertEqual(restored.weights is None, sequence.weights is None)
                self.assertTrue(restored.weights is None or not restored.weights.flags.writeable)
                self.assertEqual(restored.outcome_space, sequence.outcome_space)


if __name__ == "__main__":
    unittest.main()

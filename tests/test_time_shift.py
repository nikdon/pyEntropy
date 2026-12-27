"""Time-shift coarse-graining: at scale k, the k series hold every k-th sample (Pham 2017)."""

import unittest

import numpy as np

import pyentrp as pe

TIME_SHIFT = pe.CoarseGraining.TIME_SHIFT
PROCEDURES = (pe.multiscale, pe.composite_multiscale)


class Recording:
    """A statistic that keeps every derived series it gets."""

    def __init__(self):
        self.received = []

    def fit(self, original):
        return pe.FittedStatistic(lambda derived: self.received.append(derived) or 0.0)


class TestSeries(unittest.TestCase):
    def test_each_offset_takes_every_kth_sample(self):
        expected = ([0, 3, 6], [1, 4], [2, 5])
        for offset, samples in enumerate(expected):
            np.testing.assert_array_equal(pe.coarse_grain(range(offset, 7), scale=3, method=TIME_SHIFT), samples)

    def test_derived_series_carry_their_coordinates(self):
        statistic = Recording()
        result = pe.composite_multiscale(
            np.arange(7),
            scales=[3],
            measure=pe.Measure(statistic, float),
            coarse_graining=TIME_SHIFT,
            diagnostics=True,
        )
        self.assertEqual(
            [(d.series.tolist(), d.scale, d.kind, d.offset) for d in statistic.received],
            [([0, 3, 6], 3, "mean", 0), ([1, 4], 3, "mean", 1), ([2, 5], 3, "mean", 2)],
        )
        self.assertEqual(result.n_samples.tolist(), [3])

    def test_scale_one_is_the_series_itself(self):
        x = np.random.default_rng(0).standard_normal(200)
        for procedure in PROCEDURES:
            np.testing.assert_array_equal(
                procedure(x, scales=[1], func=np.sum, coarse_graining=TIME_SHIFT),
                procedure(x, scales=[1], func=np.sum),
            )

    def test_large_integers_stay_exact(self):
        x = 2**60 + np.arange(10)
        result = pe.composite_multiscale(x, scales=[3], func=lambda s: s[-1] - s[0], coarse_graining=TIME_SHIFT)
        np.testing.assert_array_equal(result, [(9 + 6 + 6) / 3])


class TestLengths(unittest.TestCase):
    """Offset j of n samples leaves ceil((n - j) / k) samples."""

    MEASURE = pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon)  # needs 3 samples

    def test_composite_needs_k_times_the_shortest_length(self):
        options = {"scales": [4], "measure": self.MEASURE, "coarse_graining": TIME_SHIFT, "diagnostics": True}
        enough = pe.composite_multiscale(np.arange(12), **options)
        with self.assertWarns(RuntimeWarning):
            one_short = pe.composite_multiscale(np.arange(11), **options)
        self.assertEqual(enough.status.tolist(), [pe.MultiscaleStatus.OK])
        self.assertEqual(one_short.status.tolist(), [pe.MultiscaleStatus.TOO_SHORT])

    def test_refined_composite_pools_the_long_enough_offsets(self):
        # the offsets of 10 samples at scale 4 hold 3, 3, 2 and 2 samples
        result = pe.refined_composite_multiscale(
            np.arange(10),
            scales=[4],
            measure=self.MEASURE,
            pool=pe.pooled_counts,
            coarse_graining=TIME_SHIFT,
            diagnostics=True,
        )
        self.assertEqual(result.statistics[0].counts.sum(), 2)

    def test_a_scale_beyond_the_length(self):
        x = np.arange(10.0)
        options = {"scales": [11], "func": np.sum, "coarse_graining": TIME_SHIFT, "diagnostics": True}
        single = pe.multiscale(x, **options)
        self.assertEqual((single.values.tolist(), single.n_samples.tolist()), ([0.0], [1]))
        with self.assertWarns(RuntimeWarning):  # offset 10 holds no sample
            composite = pe.composite_multiscale(x, **options)
        self.assertEqual(composite.status.tolist(), [pe.MultiscaleStatus.TOO_SHORT])


class TestDefinition(unittest.TestCase):
    SIGNAL = np.random.default_rng(42).standard_normal(101)  # 101 is prime, so no scale divides it

    def test_time_shift_multiscale_entropy(self):
        x = np.random.default_rng(1).standard_normal(2000)
        r = 0.2 * np.std(x)  # from the original series
        sampen = pe.compositions.sample_entropy()
        for k in (1, 3, 7):
            with self.subTest(scale=k):
                entropies = [pe.sample_entropy(x[j::k], tolerance=r) for j in range(k)]
                options = {"scales": [k], "measure": sampen, "coarse_graining": TIME_SHIFT}
                np.testing.assert_allclose(pe.composite_multiscale(x, **options), [np.mean(entropies)], rtol=1e-12)
                np.testing.assert_allclose(pe.multiscale(x, **options), [entropies[0]], rtol=1e-12)

    def test_the_public_parts_give_the_same_series(self):
        x = np.random.default_rng(1).standard_normal(500)
        fitted = pe.TemplateMatching().fit(x)
        parts = [fitted.compute(pe.DerivedSeries(x[j::5], scale=5, offset=j)) for j in range(5)]
        sampen = pe.compositions.sample_entropy()
        np.testing.assert_allclose(
            pe.composite_multiscale(x, scales=[5], measure=sampen, coarse_graining=TIME_SHIFT),
            [np.mean([pe.entropy_rate(part) for part in parts])],
            rtol=1e-12,
        )

    def test_pooled_pattern_counts_are_those_of_the_delay(self):
        """The patterns of x[j::k] over all j are the patterns of x with delay k."""
        for statistic in (pe.OrdinalPatterns, pe.DispersionPatterns):
            for k in (2, 3, 7):
                with self.subTest(statistic=statistic.__name__, scale=k):
                    result = pe.refined_composite_multiscale(
                        self.SIGNAL,
                        scales=[k],
                        measure=pe.Measure(statistic(), pe.shannon),
                        pool=pe.pooled_counts,
                        coarse_graining=TIME_SHIFT,
                        diagnostics=True,
                    )
                    delayed = pe.compute_statistic(self.SIGNAL, statistic(delay=k))
                    np.testing.assert_array_equal(result.statistics[0].counts, delayed.counts)


if __name__ == "__main__":
    unittest.main()

"""Integers above 2**53, such as nanosecond timestamps, give the results of the same series without their offset."""

import unittest
import warnings

import numpy as np

import pyentrp as pe

SMALL = np.random.default_rng(0).integers(0, 50, 1024)
BIG = 1_700_000_000_000_000_000 + SMALL

FUNCTIONS = {
    "weighted permutation": pe.weighted_permutation_entropy,
    "amplitude aware, steps only": lambda x: pe.amplitude_aware_permutation_entropy(x, amplitude=0),
    "dispersion": pe.dispersion_entropy,
    "dispersion, linear": lambda x: pe.dispersion_entropy(x, mapping="linear"),
    "reverse dispersion": pe.reverse_dispersion_entropy,
    "dispersion codes": lambda x: pe.DispersionPatterns().encode(x).codes,
    "slope": pe.slope_entropy,
    "range": pe.range_entropy,
    "corrected conditional": pe.corrected_conditional_entropy,
    "lempel-ziv, median": pe.lempel_ziv_complexity,
    "lempel-ziv, mean": lambda x: pe.lempel_ziv_complexity(x, symbolize="mean"),
    "wavelet": pe.wavelet_entropy,
    "cosine similarity, zero median": lambda x: pe.cosine_similarity_entropy(x, zero_median=True),
}

STATISTICS = {
    "ordinal": (pe.OrdinalPatterns(), pe.shannon),
    "weighted ordinal": (pe.OrdinalPatterns(weights=pe.VarianceWeights()), pe.shannon),
    "dispersion": (pe.DispersionPatterns(), pe.shannon),
    "dispersion, linear": (pe.DispersionPatterns(mapping="linear"), pe.shannon),
    "slope": (pe.SlopePatterns(), pe.shannon),
    "sample": (pe.TemplateMatching(), pe.entropy_rate),
    "approximate": (pe.TemplatewiseMatching(), pe.entropy_rate),
    "fuzzy": (pe.FuzzyTemplateMatching(), pe.entropy_rate),
    "spectrum": (pe.PowerSpectrum(), pe.shannon),
    "wavelet": (pe.WaveletEnergy(levels=2), pe.shannon),
    "distance": (pe.DistanceHistogram(), pe.shannon),
}


class TestLargeIntegerOffset(unittest.TestCase):
    def test_functions(self):
        for name, function in FUNCTIONS.items():
            with self.subTest(name):
                np.testing.assert_allclose(function(BIG), function(SMALL), rtol=1e-12)

    def test_multiscale_procedures(self):
        procedures = {
            "multiscale": (pe.multiscale, {"scales": [1, 2, 3]}),
            "composite": (pe.composite_multiscale, {"scales": [1, 2, 3]}),
            "hierarchical": (pe.hierarchical, {"depth": 3}),
        }
        for name, (statistic, functional) in STATISTICS.items():
            measure = pe.Measure(statistic, functional)
            for procedure, (function, options) in procedures.items():
                with self.subTest(statistic=name, procedure=procedure), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    expected = function(SMALL, measure=measure, **options)
                    np.testing.assert_allclose(function(BIG, measure=measure, **options), expected, rtol=1e-12)

    def test_hierarchical_keeps_the_level_of_the_averages(self):
        """Give a function of a series the averages at their original level, and exact half differences."""
        x = 2**60 + np.array([0, 4096, 8192, 12288])
        np.testing.assert_array_equal(pe.hierarchical(x, depth=2, func=np.max), [2**60 + 12288, 2**60 + 10240, -2048])
        odd = 2**60 + np.array([0, 2, 4, 6])
        np.testing.assert_array_equal(pe.hierarchical(odd, depth=2, func=np.max), [2**60 + 6, 2**60, -1])

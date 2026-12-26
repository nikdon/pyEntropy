"""Entropy and complexity measures of time series.

Import functions and classes from ``pyentrp``, type aliases from ``pyentrp.typing`` and the 2.x API from
``pyentrp.entropy``. The modules and packages are:

- ``measure.py``: `Measure`, which computes a statistic of a series and turns the result into a number. Read it first.
- ``measures/``: entropy and complexity measures of one series.
- ``compositions/``: the same measures as `Measure` objects, for multiscale procedures.
- ``distributions/``: distributions and functions of a distribution.
- ``template_matching/``: the search for similar windows of a series.
- ``scales/``: measures across time scales.
- ``typing.py``: types to use in type hints.
- ``entropy.py``: the deprecated 2.x API.
- ``_common/``: helpers that check input and process signals.
"""

from . import compositions as compositions
from ._common import InsufficientDataError, time_delay_embedding
from .distributions import (
    Distribution,
    PatternSequence,
    additive_smoothing,
    chao_shen,
    disequilibrium,
    james_stein,
    jensen_shannon_complexity,
    mean_distribution,
    miller_madow,
    pooled_counts,
    renyi,
    shannon,
    tsallis,
)
from .measure import DerivedSeries, FittedStatistic, Measure, Statistic, compute_statistic
from .measures import (
    AmplitudeWeights,
    DispersionPatterns,
    DistanceHistogram,
    FuzzyTemplateMatches,
    FuzzyTemplateMatching,
    OrdinalPatterns,
    PowerSpectrum,
    SingularSpectrum,
    SlopePatterns,
    TemplateMatches,
    TemplateMatching,
    TemplatewiseMatches,
    TemplatewiseMatching,
    VarianceWeights,
    WaveletEnergy,
    amplitude_aware_permutation_entropy,
    approximate_entropy,
    bubble_entropy,
    corrected_conditional_entropy,
    cosine_similarity_entropy,
    dispersion_entropy,
    distribution_entropy,
    fuzzy_entropy,
    lempel_ziv_complexity,
    permutation_entropy,
    range_entropy,
    reverse_dispersion_entropy,
    sample_entropy,
    shannon_entropy,
    slope_entropy,
    spectral_entropy,
    statistical_complexity,
    svd_entropy,
    wavelet_entropy,
    weighted_permutation_entropy,
)
from .scales import (
    MultiscaleResult,
    coarse_grain,
    composite_multiscale,
    hierarchical,
    multiscale,
    refined_composite_multiscale,
)
from .template_matching import StandardDeviationTolerance, entropy_rate

__all__ = [
    "AmplitudeWeights",
    "DerivedSeries",
    "DispersionPatterns",
    "DistanceHistogram",
    "Distribution",
    "FittedStatistic",
    "FuzzyTemplateMatches",
    "FuzzyTemplateMatching",
    "InsufficientDataError",
    "Measure",
    "MultiscaleResult",
    "OrdinalPatterns",
    "PatternSequence",
    "PowerSpectrum",
    "SingularSpectrum",
    "SlopePatterns",
    "StandardDeviationTolerance",
    "Statistic",
    "TemplateMatches",
    "TemplateMatching",
    "TemplatewiseMatches",
    "TemplatewiseMatching",
    "VarianceWeights",
    "WaveletEnergy",
    "additive_smoothing",
    "amplitude_aware_permutation_entropy",
    "approximate_entropy",
    "bubble_entropy",
    "chao_shen",
    "coarse_grain",
    "composite_multiscale",
    "compute_statistic",
    "corrected_conditional_entropy",
    "cosine_similarity_entropy",
    "disequilibrium",
    "dispersion_entropy",
    "distribution_entropy",
    "entropy_rate",
    "fuzzy_entropy",
    "hierarchical",
    "james_stein",
    "jensen_shannon_complexity",
    "lempel_ziv_complexity",
    "mean_distribution",
    "miller_madow",
    "multiscale",
    "permutation_entropy",
    "pooled_counts",
    "range_entropy",
    "refined_composite_multiscale",
    "renyi",
    "reverse_dispersion_entropy",
    "sample_entropy",
    "shannon",
    "shannon_entropy",
    "slope_entropy",
    "spectral_entropy",
    "statistical_complexity",
    "svd_entropy",
    "time_delay_embedding",
    "tsallis",
    "wavelet_entropy",
    "weighted_permutation_entropy",
]

"""Entropy and complexity measures of one series.

Each file holds one measure or a few related measures. Some files also define a statistic, such as `OrdinalPatterns` in
``permutation.py``. A statistic computes from a series what a measure then turns into a number. In the list below, a
template is a short window of a series.

- ``shannon.py``: Shannon entropy, from how often each value occurs.
- ``permutation.py``: permutation entropy, its variants and statistical complexity, from ordinal patterns. An ordinal
  pattern is the rank order of the samples in a window.
- ``bubble.py``: bubble entropy, from the swaps that sort each window.
- ``dispersion.py``: dispersion and reverse dispersion entropy, from patterns of amplitude classes.
- ``slope.py``: slope entropy, from patterns of small and large differences.
- ``lempel_ziv.py``: Lempel-Ziv complexity, from the new phrases in a sequence of symbols.
- ``conditional.py``: corrected conditional entropy, from how well the preceding values predict the next value.
- ``spectral.py``: spectral entropy, from the power at each frequency.
- ``svd.py``: SVD entropy, from the singular values of the delay-embedding matrix.
- ``wavelet.py``: wavelet entropy, from the energy at each wavelet level.
- ``sample.py``: sample entropy, from the number of matching templates.
- ``fuzzy.py``: fuzzy entropy, from how similar two templates are, on a scale from 0 to 1.
- ``approximate.py``: approximate entropy, from matching templates, where each template also matches itself.
- ``range.py``: range entropy, from a distance between templates that does not depend on the amplitude.
- ``cosine_similarity.py``: cosine similarity entropy, from the angles between templates.
- ``distance.py``: distribution entropy, from the distances between templates.

Read ``permutation.py`` first. To add a measure, add a file and export the new names here and in ``pyentrp``. The files
do not import each other. Shared code is in `pyentrp.measure`, `pyentrp.distributions`, `pyentrp.template_matching` and
`pyentrp._common`.
"""

from .approximate import TemplatewiseMatches, TemplatewiseMatching, approximate_entropy
from .bubble import bubble_entropy
from .conditional import corrected_conditional_entropy
from .cosine_similarity import cosine_similarity_entropy
from .dispersion import DispersionMapping, DispersionPatterns, dispersion_entropy, reverse_dispersion_entropy
from .distance import BinRule, DistanceHistogram, distribution_entropy
from .fuzzy import FuzzyStatus, FuzzyTemplateMatches, FuzzyTemplateMatching, fuzzy_entropy
from .lempel_ziv import Symbolization, lempel_ziv_complexity
from .permutation import (
    AmplitudeWeights,
    OrdinalPatterns,
    VarianceWeights,
    amplitude_aware_permutation_entropy,
    permutation_entropy,
    statistical_complexity,
    weighted_permutation_entropy,
)
from .range import RangeMethod, range_entropy
from .sample import SampleStatus, TemplateMatches, TemplateMatching, sample_entropy
from .shannon import shannon_entropy
from .slope import SlopeFrequency, SlopePatterns, slope_entropy
from .spectral import PowerSpectrum, SpectrumMethod, spectral_entropy
from .svd import SingularSpectrum, svd_entropy
from .wavelet import Wavelet, WaveletEnergy, wavelet_entropy

__all__ = [
    "AmplitudeWeights",
    "BinRule",
    "DispersionMapping",
    "DispersionPatterns",
    "DistanceHistogram",
    "FuzzyStatus",
    "FuzzyTemplateMatches",
    "FuzzyTemplateMatching",
    "OrdinalPatterns",
    "PowerSpectrum",
    "RangeMethod",
    "SampleStatus",
    "SingularSpectrum",
    "SlopeFrequency",
    "SlopePatterns",
    "SpectrumMethod",
    "Symbolization",
    "TemplateMatches",
    "TemplateMatching",
    "TemplatewiseMatches",
    "TemplatewiseMatching",
    "VarianceWeights",
    "Wavelet",
    "WaveletEnergy",
    "amplitude_aware_permutation_entropy",
    "approximate_entropy",
    "bubble_entropy",
    "corrected_conditional_entropy",
    "cosine_similarity_entropy",
    "dispersion_entropy",
    "distribution_entropy",
    "fuzzy_entropy",
    "lempel_ziv_complexity",
    "permutation_entropy",
    "range_entropy",
    "reverse_dispersion_entropy",
    "sample_entropy",
    "shannon_entropy",
    "slope_entropy",
    "spectral_entropy",
    "statistical_complexity",
    "svd_entropy",
    "wavelet_entropy",
    "weighted_permutation_entropy",
]

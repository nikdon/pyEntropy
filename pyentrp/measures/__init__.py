"""Entropy and complexity measures of one series.

Each file defines the functions of one measure or of a close group. Some also define its statistic (see
`pyentrp.measure`). ``sample.py``, ``fuzzy.py`` and ``approximate.py`` also define the class of its value.

- ``shannon.py``: Shannon entropy, from values regardless of their order.
- ``permutation.py``: permutation entropy, its variants and statistical complexity, from ordinal patterns.
- ``bubble.py``: bubble entropy, from the swaps that sort each window.
- ``dispersion.py``: dispersion and reverse dispersion entropy, from patterns of amplitude classes.
- ``slope.py``: slope entropy, from patterns of small and large differences.
- ``lempel_ziv.py``: Lempel-Ziv complexity, from the new phrases in a sequence of symbols.
- ``conditional.py``: corrected conditional entropy, from each quantized level given the preceding ones.
- ``spectral.py``: spectral entropy, from the power at each frequency.
- ``svd.py``: SVD entropy, from the singular values of the delay-embedding matrix.
- ``wavelet.py``: wavelet entropy, from the energy at each wavelet level.
- ``sample.py``: sample entropy, from the number of matching templates.
- ``fuzzy.py``: fuzzy entropy, from degrees of similarity of templates.
- ``approximate.py``: approximate entropy, from template-wise matching with self-matches.
- ``range.py``: range entropy, from an amplitude-independent distance.
- ``cosine_similarity.py``: cosine similarity entropy, from the angles between templates.
- ``distance.py``: distribution entropy, from the distances between templates.

Read ``permutation.py`` first. To add a measure, add a file and export its names here and in ``pyentrp``. The files do
not import each other. Shared code is in `pyentrp.measure`, `pyentrp.distributions`, `pyentrp.template_matching` and
`pyentrp._common`.
"""

from .approximate import TemplatewiseMatches, TemplatewiseMatching, approximate_entropy
from .bubble import bubble_entropy
from .conditional import corrected_conditional_entropy
from .cosine_similarity import cosine_similarity_entropy
from .dispersion import DispersionPatterns, dispersion_entropy, reverse_dispersion_entropy
from .distance import DistanceHistogram, distribution_entropy
from .fuzzy import FuzzyTemplateMatches, FuzzyTemplateMatching, fuzzy_entropy
from .lempel_ziv import lempel_ziv_complexity
from .permutation import (
    AmplitudeWeights,
    OrdinalPatterns,
    VarianceWeights,
    amplitude_aware_permutation_entropy,
    permutation_entropy,
    statistical_complexity,
    weighted_permutation_entropy,
)
from .range import range_entropy
from .sample import TemplateMatches, TemplateMatching, sample_entropy
from .shannon import shannon_entropy
from .slope import SlopePatterns, slope_entropy
from .spectral import PowerSpectrum, spectral_entropy
from .svd import SingularSpectrum, svd_entropy
from .wavelet import WaveletEnergy, wavelet_entropy

__all__ = [
    "AmplitudeWeights",
    "DispersionPatterns",
    "DistanceHistogram",
    "FuzzyTemplateMatches",
    "FuzzyTemplateMatching",
    "OrdinalPatterns",
    "PowerSpectrum",
    "SingularSpectrum",
    "SlopePatterns",
    "TemplateMatches",
    "TemplateMatching",
    "TemplatewiseMatches",
    "TemplatewiseMatching",
    "VarianceWeights",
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

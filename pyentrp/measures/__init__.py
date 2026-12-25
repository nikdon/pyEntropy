"""What does each measure compute from one series?

Each file holds one measure or a close group: the named function, and where there is one, the statistic that is
computed from a series and the class of its value.

- ``shannon.py``: the values of a series, regardless of their order.
- ``permutation.py``: ordinal patterns, also weighted and amplitude-aware, and statistical complexity.
- ``bubble.py``: the swaps that sort each window.
- ``dispersion.py``: patterns of amplitude classes, and reverse dispersion entropy.
- ``slope.py``: patterns of small and large differences.
- ``lempel_ziv.py``: the phrases of a sequence of symbols.
- ``conditional.py``: corrected conditional entropy.
- ``spectral.py``: the power at each frequency.
- ``svd.py``: the singular values of the delay-embedding matrix.
- ``wavelet.py``: the energy at each wavelet level.
- ``sample.py``: template matches, sample entropy.
- ``fuzzy.py``: degrees of similarity of templates, fuzzy entropy.
- ``approximate.py``: template-wise matching with self-matches, approximate entropy.
- ``range.py``: matches with a distance that is independent of the amplitude.
- ``cosine_similarity.py``: the angles between templates.
- ``distance.py``: the distribution of the distances between templates.

Start with ``permutation.py``. To add a measure, add a file. The files here do not import each other: what they share
is in `pyentrp.distributions` and `pyentrp.template_matching`.
"""  # noqa: D400 - the question that the package answers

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

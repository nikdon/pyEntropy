"""Types that appear in the signatures of pyentrp, for annotations in code that uses or extends it."""

from pyentrp._common.validation import Series
from pyentrp.measure import Kind
from pyentrp.measures.dispersion import DispersionMapping
from pyentrp.measures.distance import BinRule
from pyentrp.measures.lempel_ziv import Symbolization
from pyentrp.measures.permutation import WindowWeights
from pyentrp.measures.range import RangeMethod
from pyentrp.measures.slope import SlopeFrequency
from pyentrp.measures.spectral import SpectrumMethod
from pyentrp.measures.wavelet import Wavelet
from pyentrp.scales.decomposition import CoarseGraining
from pyentrp.template_matching.tolerance import Tolerance, ToleranceReference

__all__ = [
    "BinRule",
    "CoarseGraining",
    "DispersionMapping",
    "Kind",
    "RangeMethod",
    "Series",
    "SlopeFrequency",
    "SpectrumMethod",
    "Symbolization",
    "Tolerance",
    "ToleranceReference",
    "Wavelet",
    "WindowWeights",
]

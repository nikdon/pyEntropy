"""Compositions of the measures that compare templates: short windows of a series."""

from __future__ import annotations

from functools import partial
from typing import SupportsFloat, SupportsIndex

from pyentrp._common.validation import check_boolean
from pyentrp.distributions import Distribution, shannon
from pyentrp.measure import Measure
from pyentrp.measures import (
    DistanceHistogram,
    FuzzyTemplateMatches,
    FuzzyTemplateMatching,
    TemplateMatches,
    TemplateMatching,
    TemplatewiseMatches,
    TemplatewiseMatching,
)
from pyentrp.measures.distance import BinRule  # noqa: TC001 - runtime annotation
from pyentrp.template_matching import entropy_rate
from pyentrp.template_matching.tolerance import Tolerance, default_tolerance


def sample_entropy(*, m: SupportsIndex = 2, tolerance: Tolerance | None = None) -> Measure[TemplateMatches, float]:
    """Compose sample entropy: -ln of the fraction of template matches that still match one sample later.

    Parameters
    ----------
    m : int, default=2
        Embedding dimension: templates of length m are compared with templates of length m + 1 (m >= 0).
    tolerance : float or StandardDeviationTolerance, optional
        The tolerance r: strict upper bound on the Chebyshev distance between templates. A number is in the units of the
        series. The default is 0.2 * std of the series (population std), or 1.0 for a constant series. A multiscale
        procedure takes this std from the original series.

    Returns
    -------
    Measure
        A measure whose result is in nats. It is inf when no template of length m + 1 matches, and NaN when none of
        length m matches either.

    References
    ----------
    .. [1] Richman, J. S., & Moorman, J. R. (2000). Physiological time-series analysis using
           approximate entropy and sample entropy. American Journal of Physiology-Heart and
           Circulatory Physiology, 278(6), H2039-H2049.
    .. [2] Sample Entropy Estimation (sampen) software, PhysioNet.
           https://physionet.org/content/sampen/1.0.0/

    """
    return Measure(TemplateMatching(m=m, tolerance=default_tolerance(tolerance)), entropy_rate)


def approximate_entropy(
    *, m: SupportsIndex = 2, tolerance: Tolerance | None = None
) -> Measure[TemplatewiseMatches, float]:
    """Compose approximate entropy: like sample entropy, but each template also counts as a match of itself.

    Parameters
    ----------
    m : int, default=2
        Embedding dimension: templates of m samples are compared with templates of m + 1 samples (m >= 1).
    tolerance : float or StandardDeviationTolerance, optional
        The tolerance r. A number is in the units of the series. The default is 0.2 * std of the series (population
        std), or 1.0 for a constant series. A multiscale procedure takes this std from the original series.

    Returns
    -------
    Measure
        A measure whose result is in nats.

    References
    ----------
    .. [1] Pincus, S. M. (1991). Approximate entropy as a measure of system complexity. Proceedings of
           the National Academy of Sciences, 88(6), 2297-2301.

    """
    return Measure(TemplatewiseMatching(m=m, tolerance=default_tolerance(tolerance)), entropy_rate)


def fuzzy_entropy(
    *, m: SupportsIndex = 2, tolerance: Tolerance | None = None, exponent: SupportsFloat = 2
) -> Measure[FuzzyTemplateMatches, float]:
    """Compose fuzzy entropy: sample entropy with a degree of similarity instead of a binary match.

    Parameters
    ----------
    m : int, default=2
        Embedding dimension: templates of length m are compared with templates of
        length m + 1.
    tolerance : float or StandardDeviationTolerance, optional
        The tolerance r in ``exp(-(d / r)**exponent)``, where d is the Chebyshev distance between centered templates. A
        number is in the units of the series. Chen et al. (2007) use ``exp(-d**n / r)``, which depends on the unit of
        the series. To reproduce it, pass ``tolerance=r ** (1 / n)`` and ``exponent=n``. The default is 0.2 * std of the
        series (population std). A multiscale procedure takes this std from the original series.
    exponent : float, default=2
        Power n of the scaled distance in the membership function. Larger values make the boundary sharper.

    Returns
    -------
    Measure
        A measure whose result is in nats. It is 0.0 for a constant series, and NaN if a mean similarity is zero.

    References
    ----------
    .. [1] Chen, W., et al. "Characterization of surface EMG signal based on fuzzy entropy."
           IEEE Transactions on Neural Systems and Rehabilitation Engineering 15.2 (2007): 266-272.

    """
    matching = FuzzyTemplateMatching(m=m, tolerance=default_tolerance(tolerance), exponent=exponent)
    return Measure(matching, entropy_rate)


def distribution_entropy(
    *, m: SupportsIndex = 2, delay: SupportsIndex = 1, bins: SupportsIndex | BinRule = 512, normalize: bool = True
) -> Measure[Distribution, float]:
    """Compose distribution entropy: the entropy of the distances between all pairs of templates.

    Parameters
    ----------
    m : int, default=2
        Embedding dimension (m >= 1).
    delay : int, default=1
        Time delay between the samples of a template.
    bins : int or BinRule, default=512
        Number of bins (>= 2), or a rule applied to the number n of distances: STURGES (log2(n) + 1), RICE
        (2 * n ** (1 / 3)) or SQRT (sqrt(n)). 512 is the choice
        of the original paper.
    normalize : bool, default=True
        Divide by log2 of the number of bins, as in the original paper, so the result is between 0 and 1.

    Returns
    -------
    Measure
        A measure whose result is between 0 and 1, or in bits with ``normalize=False``.

    References
    ----------
    .. [1] Li, P., Liu, C., Li, K., Zheng, D., Liu, C., & Hou, Y. (2015). Assessing the complexity of
           short-term heartbeat interval series by distribution entropy. Medical & Biological
           Engineering & Computing, 53(1), 77-87.

    """
    normalize = check_boolean("normalize", normalize)
    return Measure(DistanceHistogram(m=m, delay=delay, bins=bins), partial(shannon, normalize=normalize))

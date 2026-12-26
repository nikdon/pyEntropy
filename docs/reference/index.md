# Measures

Each named measure takes a series and keyword parameters and returns one number. It is the shortcut for one series. For
a profile over scales, a batch or your own pooling, use the measure in the table with `measure=`, or pass the
function with `func=`. {mod}`pyentrp.compositions` holds these measures under the names of their functions. [Composition](../explanation/composition.md) explains the parts, and
[Conventions](conventions.md) lists the common rules. In these measures, `pe` is `pyentrp` and
`partial` is `functools.partial`.

## Template matching

The principle is explained in [Template matching](../explanation/template-matching.md).

| Measure | Function | Unit | `measure=` | Paper |
|---|---|---|---|---|
| Sample entropy | {func}`~pyentrp.sample_entropy` | nats | `Measure(TemplateMatching(), entropy_rate)` (all) | [Richman & Moorman (2000)](https://doi.org/10.1152/ajpheart.2000.278.6.H2039) |
| Approximate entropy | {func}`~pyentrp.approximate_entropy` | nats | `Measure(TemplatewiseMatching(), entropy_rate)` (not refined) | [Pincus (1991)](https://doi.org/10.1073/pnas.88.6.2297) |
| Fuzzy entropy | {func}`~pyentrp.fuzzy_entropy` | nats | `Measure(FuzzyTemplateMatching(), entropy_rate)` (all) | [Chen et al. (2007)](https://doi.org/10.1109/TNSRE.2007.897025) |
| Range entropy | {func}`~pyentrp.range_entropy` | nats | as a function | [Omidvarnia et al. (2018)](https://doi.org/10.3390/e20120962) |
| Cosine similarity entropy | {func}`~pyentrp.cosine_similarity_entropy` | bits | as a function | [Chanwimalueang & Mandic (2017)](https://doi.org/10.3390/e19120652) |
| Distribution entropy | {func}`~pyentrp.distribution_entropy` | 0-1 (bits with `normalize=False`) | `Measure(DistanceHistogram(), partial(shannon, normalize=True))` (not refined) | [Li et al. (2015)](https://doi.org/10.1007/s11517-014-1216-0) |

## Ordinal patterns

The principle is explained in [Ordinal patterns](../explanation/ordinal-patterns.md).

| Measure | Function | Unit | `measure=` | Paper |
|---|---|---|---|---|
| Permutation entropy | {func}`~pyentrp.permutation_entropy` | bits, or 0-1 with `normalize=True` | `Measure(OrdinalPatterns(), shannon)` (all) | [Bandt & Pompe (2002)](https://doi.org/10.1103/PhysRevLett.88.174102) |
| Weighted permutation entropy | {func}`~pyentrp.weighted_permutation_entropy` | bits, or 0-1 | `Measure(OrdinalPatterns(order=2, weights=VarianceWeights()), shannon)` (all) | [Fadlallah et al. (2013)](https://doi.org/10.1103/PhysRevE.87.022911) |
| Amplitude-aware permutation entropy | {func}`~pyentrp.amplitude_aware_permutation_entropy` | bits, or 0-1 | `Measure(OrdinalPatterns(weights=AmplitudeWeights()), shannon)` (all) | [Azami & Escudero (2016)](https://doi.org/10.1016/j.cmpb.2016.02.008) |
| Statistical complexity | {func}`~pyentrp.statistical_complexity` | 0-1 | `Measure(OrdinalPatterns(), jensen_shannon_complexity)` (all) | [Rosso et al. (2007)](https://doi.org/10.1103/PhysRevLett.99.154102) |
| Bubble entropy | {func}`~pyentrp.bubble_entropy` | no unit | as a function | [Manis et al. (2017)](https://doi.org/10.1109/TBME.2017.2664105) |

## Symbol sequences

The principle is explained in [Symbol sequences](../explanation/symbols.md).

| Measure | Function | Unit | `measure=` | Paper |
|---|---|---|---|---|
| Dispersion entropy | {func}`~pyentrp.dispersion_entropy` | bits, or 0-1 | `Measure(DispersionPatterns(), shannon)` (all) | [Rostaghi & Azami (2016)](https://doi.org/10.1109/LSP.2016.2542881), [Azami & Escudero (2018)](https://doi.org/10.3390/e20030210) |
| Reverse dispersion entropy | {func}`~pyentrp.reverse_dispersion_entropy` | no unit, or 0-1 | `Measure(DispersionPatterns(), disequilibrium)` (all) | [Li et al. (2019)](https://doi.org/10.3390/s19235203) |
| Slope entropy | {func}`~pyentrp.slope_entropy` | bits | `Measure(SlopePatterns(), shannon)` (all) | [Cuesta-Frau (2019)](https://doi.org/10.3390/e21121167) |
| Corrected conditional entropy | {func}`~pyentrp.corrected_conditional_entropy` | nats, or 0-1 | as a function | [Porta et al. (1998)](https://doi.org/10.1007/s004220050414) |
| Lempel-Ziv complexity | {func}`~pyentrp.lempel_ziv_complexity` | normalized, or phrases | as a function | [Lempel & Ziv (1976)](https://doi.org/10.1109/TIT.1976.1055501) |

## Frequencies and components

The principle is explained in [Frequencies and components](../explanation/frequencies.md).

| Measure | Function | Unit | `measure=` | Paper |
|---|---|---|---|---|
| Spectral entropy | {func}`~pyentrp.spectral_entropy` | bits, or 0-1 | `Measure(PowerSpectrum(), shannon)` (not refined) | [Inouye et al. (1991)](https://doi.org/10.1016/0013-4694(91)90138-T) |
| SVD entropy | {func}`~pyentrp.svd_entropy` | bits, or 0-1 | `Measure(SingularSpectrum(), shannon)` (not refined) | [Roberts et al. (1999)](https://doi.org/10.1007/BF02513272) |
| Wavelet entropy | {func}`~pyentrp.wavelet_entropy` | bits, or 0-1 | `Measure(WaveletEnergy(), shannon)` (not refined) | [Rosso et al. (2001)](https://doi.org/10.1016/S0165-0270(00)00356-3) |

## Compositions without a named function

These measures exist in {mod}`pyentrp.compositions` only. Call one with a series, or pass it with `measure=`.

| Measure | Composition | Unit | `measure=` | Paper |
|---|---|---|---|---|
| Rényi permutation entropy | {func}`~pyentrp.compositions.renyi_permutation_entropy` | bits, or 0-1 | `Measure(OrdinalPatterns(), renyi)` (all) | [Liang et al. (2015)](https://doi.org/10.3389/fncom.2015.00016) |
| Tsallis permutation entropy | {func}`~pyentrp.compositions.tsallis_permutation_entropy` | no unit, or 0-1 | `Measure(OrdinalPatterns(), tsallis)` (all) | [Zunino et al. (2008)](https://doi.org/10.1016/j.physa.2008.07.004) |
| Rényi wavelet entropy | {func}`~pyentrp.compositions.renyi_wavelet_entropy` | bits, or 0-1 | `Measure(WaveletEnergy(), renyi)` (not refined) | [Rosso et al. (2006)](https://doi.org/10.1016/j.jneumeth.2005.10.009) |
| Tsallis wavelet entropy | {func}`~pyentrp.compositions.tsallis_wavelet_entropy` | no unit, or 0-1 | `Measure(WaveletEnergy(), tsallis)` (not refined) | [Rosso et al. (2003)](https://doi.org/10.1016/S0378-4371(02)01529-7) |
| Complexity-entropy causality plane | {func}`~pyentrp.compositions.complexity_entropy_causality_plane` | two numbers, 0-1 | `Measure(OrdinalPatterns(), {...})` (all) | [Rosso et al. (2007)](https://doi.org/10.1103/PhysRevLett.99.154102) |

## Values

The principle is explained in [What entropy measures quantify](../explanation/index.md).

| Measure | Function | Unit | `measure=` | Paper |
|---|---|---|---|---|
| Shannon entropy | {func}`~pyentrp.shannon_entropy` | bits | none | [Shannon (1948)](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x) |

## The `measure=` column

Each measure in the table gives the value of its named function with default parameters. Statistics take the same
parameters as the function, for example `pe.OrdinalPatterns(order=4, delay=2)`. Options of the functional, such as
`normalize=True`, are bound to it, for example `partial(pe.shannon, normalize=True)`.

- **all:** works with {func}`~pyentrp.multiscale`, {func}`~pyentrp.composite_multiscale`,
  {func}`~pyentrp.refined_composite_multiscale` and {func}`~pyentrp.hierarchical`
- **not refined:** works with all of them except {func}`~pyentrp.refined_composite_multiscale`, because the statistic
  has no usual function that pools its values
- **as a function:** pass the named function with `func=`. It works like *not refined*, but defaults that depend on the
  data are computed again for each coarse-grained series
- **none:** does not apply, because averages of symbols have no meaning

[Multiscale functions](multiscale.md) describes the four functions.

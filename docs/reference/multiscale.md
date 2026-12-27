# Multiscale functions

Four functions compute a measure at several scales. [Multiscale analysis](../explanation/multiscale.md) explains the
purpose.

| Function | Value at scale k | Paper |
|---|---|---|
| {func}`~pyentrp.multiscale` | the measure of the series averaged over blocks of k samples | [Costa et al. (2002)](https://doi.org/10.1103/PhysRevLett.89.068102) |
| {func}`~pyentrp.composite_multiscale` | the mean of the measure over the k coarse-grained series that start at samples 1 to k | [Wu et al. (2013)](https://doi.org/10.3390/e15031069) |
| {func}`~pyentrp.refined_composite_multiscale` | one result from the pooled values of the statistic on the k coarse-grained series, such as match counts or pattern probabilities | [Wu et al. (2014)](https://doi.org/10.1016/j.physleta.2014.03.034), [Humeau-Heurtier et al. (2015)](https://doi.org/10.1109/LSP.2015.2482603), [Azami & Escudero (2017)](https://doi.org/10.1016/j.physa.2016.07.077), [Azami et al. (2017)](https://doi.org/10.1109/TBME.2017.2679136) |
| {func}`~pyentrp.hierarchical` | the measure of every node of a tree of averages and half differences | [Jiang et al. (2011)](https://doi.org/10.1016/j.cam.2011.06.007) |

## Calls and result shapes

Pass a nonempty, ordered sequence of distinct positive integers with `scales=`. The output follows that order. For
example, `scales=[1, 2, 4, 8]` evaluates four scales. {func}`~pyentrp.hierarchical` uses `depth` and returns
`2 ** depth - 1` values in breadth-first order.

Specify either `measure=` with a measure, such as `pe.compositions.sample_entropy()`, or `func=`
with a function of a series. {func}`~pyentrp.refined_composite_multiscale` takes only `measure=`. It pools the values of
the statistic with its usual function, or with `pool=`, a function that takes a list of values and returns one. A
statistic without a usual function raises `TypeError` if `pool=` is missing. The [measure catalogue](index.md)
identifies the built-in statistics that have one. See [Use your own function](../how-to/use-your-own-function.md) for
your own measures and pooling functions.

For a batch, pass the time axis explicitly with `axis=`. The results append the scale or node dimension after the other
dimensions in their original order. A measure with named results, `pe.Measure(statistic, {"name": function})`, yields a
dict of arrays of the same shape.

A scale with too few samples yields NaN and one `RuntimeWarning` per call. The refined composite method uses those of
the k coarse-grained series that have enough samples. It applies the functional to the pooled value once.

## Parameters at higher scales

| Measure | Averages | Half differences (`hierarchical`) | `coarse_graining=pe.CoarseGraining.VARIANCE` |
|---|---|---|---|
| Sample, approximate and fuzzy entropy | Tolerance from the original series by default | Tolerance from the original series by default | Explicit tolerance in squared units or `StandardDeviationTolerance(reference=ToleranceReference.DERIVED)` |
| Dispersion and reverse dispersion entropy | Original class boundaries | Original spread centered on zero | Class boundaries from the variances |
| Spectral entropy | Original `fs` divided by the scale | Frequency bands raise `ValueError` because differences mirror the frequency axis | Original `fs` divided by the scale |

A tolerance relative to the standard deviation of each derived series uses the population standard deviation. Both
relative tolerances are 1.0 for a constant reference series. A numeric tolerance r is used directly. Sample entropy
matches distances strictly below r, and approximate entropy also matches distances equal to it.

A scale whose highest frequency is below the upper edge of the requested
`band` yields NaN and a warning.

## Variance instead of mean

`coarse_graining=pe.CoarseGraining.VARIANCE` replaces each block with its unbiased variance to
analyze volatility across scales. The variance of one sample is undefined, so
scale 1 yields NaN. A tolerance relative to the standard deviation of the original signal is
in a different unit from variance and raises `ValueError`.
[Costa & Goldberger (2015)](https://doi.org/10.3390/e17031197)

## Time shift instead of the mean

`coarse_graining=pe.CoarseGraining.TIME_SHIFT` replaces each block with its first sample. The series at scale k then
holds every k-th sample of the signal. With {func}`~pyentrp.composite_multiscale` it is time-shift multiscale entropy,
the mean of the measure over the k series that start at samples 1 to k
([Pham (2017)](https://doi.org/10.3390/e19060257)). With {func}`~pyentrp.multiscale` it is plain downsampling.

```{testcode}
import numpy as np
import pyentrp as pe

x = np.arange(7)
for offset in range(3):
    print(pe.coarse_grain(x[offset:], scale=3, method=pe.CoarseGraining.TIME_SHIFT))
```

```{testoutput}
[0. 3. 6.]
[1. 4.]
[2. 5.]
```

For a signal of n samples, each series has `n // k` samples or one more, because an incomplete last block also gives a
sample. The parameters of a measure behave as in the column Averages of the table above.

No filter removes the fast fluctuations before the samples are selected. Frequencies above half the new sampling rate
therefore appear as lower frequencies, which is called aliasing.

## Diagnostics

Every procedure takes `diagnostics=True` and then returns a {class}`~pyentrp.MultiscaleResult`, for any measure:

| Field | Content |
|---|---|
| `values` | what the call returns without diagnostics |
| `statistics` | object array of the same shape: the value of the statistic behind each result. A tuple of them for `composite_multiscale`, the pooled one for `refined_composite_multiscale`, None if there is none |
| `status` | see the next table |
| `n_samples` | length of the derived series, of the first one if there are several, 0 if there is none |
| `coordinates` | the scales, or the node positions of `hierarchical` |
| `attribute(name)` | method: the attribute `name` of every value of the statistic as an array, NaN where there is none |

The arrays are read-only. The status is one of these values:

| Status | Meaning |
|---|---|
| `MultiscaleStatus.OK` | the value of the statistic is usable |
| `MultiscaleStatus.TOO_SHORT` | the derived series is shorter than the statistic accepts |
| `MultiscaleStatus.INSUFFICIENT_DATA` | the statistic or the functional raised `InsufficientDataError` |
| `MultiscaleStatus.UNDEFINED_VARIANCE` | the variance at scale 1 |
| `SampleStatus.NO_MATCHES_M`, `SampleStatus.NO_MATCHES_M1` | sample entropy: no templates of m samples match (NaN), or none of m + 1 samples (inf) |
| `FuzzyStatus.ZERO_SIMILARITY` | fuzzy entropy: a mean similarity is 0 (NaN) |
| `DistributionStatus.EMPTY`, `DistributionStatus.ZERO_WEIGHT` | a distribution without observations, or with observations that all have weight 0 |

`status` holds strings, which compare equal to these members, as in `result.status == pe.MultiscaleStatus.TOO_SHORT`.
The last three rows come from the `status` of the value of the statistic. A value of your own is OK,
unless its `status` attribute is a string, such as a member of a `StrEnum`. For `composite_multiscale`, the status is OK if it is for every offset, else the first other
status.

```{testcode}
import numpy as np
import pyentrp as pe

x = np.random.default_rng(42).standard_normal(1000)
statistic = pe.TemplateMatching(m=2)
result = pe.multiscale(x, measure=pe.Measure(statistic, pe.entropy_rate), scales=[1, 4, 8], diagnostics=True)
print(result.coordinates, result.status.tolist())
print(result.n_samples.tolist())
print(result.attribute("matches_m1").tolist())
print(pe.compute_statistic(x, statistic).matches_m1 == result.statistics[0].matches_m1)
```

```{testoutput}
(1, 4, 8) ['ok', 'ok', 'ok']
[1000, 250, 125]
[712, 242, 163]
True
```

`attribute` collects one attribute of every value. {func}`~pyentrp.compute_statistic` computes the statistic of one
series.

Take care when you pool dispersion distributions from `statistics` yourself and the series hold integers above 2**53.
The multiscale functions subtract an offset from each series before they calibrate the mapping to classes. The
`outcome_space` of the distributions does not record the offset. The `values` are not affected.

- {func}`~pyentrp.pooled_counts` and {func}`~pyentrp.mean_distribution` may combine series at different levels without
  an error.
- They may raise `ValueError` for two distributions of the same series, one from a multiscale function and one from
  {func}`~pyentrp.compute_statistic`.

To avoid both problems, subtract one integer from all series before the calls. Use the same integer for every series,
and choose it so that all results are at most 2**53 in magnitude. No such integer exists if
the values of all series together span more than 2**54. Do not subtract the minimum of each series, because
that removes the difference between their levels.

## Data with a fixed number of decimals

Averages of decimal numbers are subject to rounding: 0.1 + 0.2 and 0.3 + 0.0 give two different floating-point numbers.
Block means that are equal in exact arithmetic then differ slightly, and measures that rank the samples treat them as
different. For 80 realizations of the series below, rounding changed the permutation entropy at scales 2 to 5 by up to
0.06 bits. To avoid the effect, convert the data to whole numbers, whose sums are exact:

```{testcode}
import numpy as np
import pyentrp as pe

x = np.round(0.1 * np.random.default_rng(0).standard_normal(1000), 1)
permen = pe.compositions.permutation_entropy(order=3)
print(pe.multiscale(x, measure=permen, scales=range(1, 6)).round(3))
print(pe.multiscale(np.round(10 * x), measure=permen, scales=range(1, 6)).round(3))
```

```{testoutput}
[2.427 2.505 2.534 2.567 2.529]
[2.427 2.505 2.526 2.562 2.512]
```

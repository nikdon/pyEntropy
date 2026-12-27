# What entropy measures quantify

Entropy quantifies the uncertainty of an outcome. It is low if one outcome is much more probable than the others, and it
reaches its maximum if all outcomes are equally probable.

Shannon (1948) defined the entropy of outcomes with probabilities p₁, p₂ and so on. In bits, it is

$$H = -\sum_i p_i \log_2 p_i$$

A fair coin has an entropy of 1 bit. A coin that lands on heads with probability 0.9 has an entropy of 0.47 bits,
because heads is much more probable. Some measures use the natural logarithm and give **nats** instead of bits. One nat
is about 1.44 bits.

## From a series to a distribution

The formula requires a probability distribution, but a series is a sequence of measured values. The simplest
distribution is the relative frequency of each value. It ignores the temporal order of the samples.

```{eval-rst}
.. plot:: same_values.py
   :alt: Two line charts of the first 150 of 1,000 samples. The left chart shows a smooth sine wave. The right chart shows the same samples in random order, which look like noise.
```

Both series contain the same values, so the entropy of the values is the same. The entropy of the ordinal patterns,
which are the rank orders of neighboring samples, distinguishes the two:

```{testcode}
import numpy as np
import pyentrp as pe

sine = np.sin(2 * np.pi * np.arange(1000) / 50)
shuffled = np.random.default_rng(42).permutation(sine)

for name, x in [("sine", sine), ("shuffled", shuffled)]:
    values = pe.shannon_entropy(np.round(x, 1))  # one decimal, so that values repeat
    patterns = pe.permutation_entropy(x, order=3, normalize=True)
    print(f"{name:9s} values: {values:.2f}   patterns: {patterns:.2f}")
```

```{testoutput}
sine      values: 4.10   patterns: 0.49
shuffled  values: 4.10   patterns: 1.00
```

Every other measure in pyentrp has two steps. The first step derives a quantity that depends on the temporal order, such
as the distribution of ordinal patterns. The second step summarizes this quantity in one number, usually an entropy.
**The measures differ mainly in the first step.**

## Four families of measures

| Family | First step | Question |
|---|---|---|
| [Template matching](template-matching.md) | compare all segments of m samples, called templates | How similar are the segments, and are similar segments still similar one sample later? |
| [Ordinal patterns](ordinal-patterns.md) | rank the samples in short windows | Are some rank orders more frequent than others? |
| [Symbol sequences](symbols.md) | replace each sample by a symbol | Are some sequences of symbols more frequent than others? |
| [Frequencies and components](frequencies.md) | divide the signal into frequencies, components or time scales | Is the signal concentrated in a few of them? |

[Multiscale analysis](multiscale.md) is not a fifth family. It applies a measure to successively coarser versions of the
series. [Composition](composition.md) explains how the two steps are expressed in the package, and
[Architecture](architecture.md) shows where they are in the code.

## How the twenty measures relate

Four families have one basic measure each, and the table lists what each variant changes. Most variants address a
specific weakness of the basic measure. Shannon entropy is the entropy of the values themselves.

| Basic measure | Variant | What the variant changes |
|---|---|---|
| {func}`~pyentrp.sample_entropy` | {func}`~pyentrp.approximate_entropy` | counts each template as matching itself (the older definition) |
| | {func}`~pyentrp.fuzzy_entropy` | replaces the binary match by a degree of similarity |
| | {func}`~pyentrp.range_entropy` | replaces the distance by one that does not depend on the amplitude |
| | {func}`~pyentrp.cosine_similarity_entropy` | replaces the distance by the angle between templates |
| | {func}`~pyentrp.distribution_entropy` | replaces the tolerance by the distribution of all distances |
| {func}`~pyentrp.permutation_entropy` | {func}`~pyentrp.weighted_permutation_entropy` | weights each window by its variance |
| | {func}`~pyentrp.amplitude_aware_permutation_entropy` | weights each window by its values and steps |
| | {func}`~pyentrp.bubble_entropy` | replaces the rank order by the number of swaps that sort the window |
| | {func}`~pyentrp.statistical_complexity` | multiplies the entropy by the divergence from a uniform distribution |
| {func}`~pyentrp.dispersion_entropy` | {func}`~pyentrp.reverse_dispersion_entropy` | replaces the entropy by the squared distance from a uniform distribution |
| | {func}`~pyentrp.slope_entropy` | derives the symbols from the differences between samples |
| | {func}`~pyentrp.corrected_conditional_entropy` | computes the entropy of the next symbol given the preceding symbols |
| | {func}`~pyentrp.lempel_ziv_complexity` | counts the phrases that have not occurred before |
| {func}`~pyentrp.spectral_entropy` | {func}`~pyentrp.svd_entropy` | replaces the frequencies by components estimated from the data |
| | {func}`~pyentrp.wavelet_entropy` | replaces the frequencies by time scales |
| {func}`~pyentrp.shannon_entropy` | | |

[Choose a measure](../how-to/choose-a-measure.md) relates measures to questions.

## Entropy and complexity

Most of these measures are highest for white noise, although white noise has no structure. A signal is usually called
complex if it lies between perfect order and complete randomness and has structure on several time scales. Two tools
address complexity in this sense:

- [Multiscale analysis](multiscale.md) computes the entropy of successively averaged series. The sample entropy of white
  noise decreases with the scale. The sample entropy of a signal with structure on many time scales does not.
- {func}`~pyentrp.statistical_complexity` is low for order and for noise, and higher in between.

## Conditions for a comparison

A single value, such as a sample entropy of 1.8, has little meaning without a reference. The value also depends on

- **the parameters:** the sample entropy of white noise is about 2.9 for a tolerance of 0.1 standard deviations and 1.8
  for 0.3. Templates match if their samples differ by less than the tolerance
- **the length of the series:** a short series does not contain every possible pattern
- **the sampling rate:** a higher rate makes neighboring samples more similar
- **the measure:** the unit is bits for some measures, nats for others, and none for normalized values

Compare values of one measure, computed with the same parameters, on series of the same length and sampling rate. The
values also vary by chance. To estimate this variation, divide each recording into several windows and compute the
standard deviation of the values.

A single recording has no other recording as a reference. Compare it with shuffled copies of itself instead. For a
measure that is highest for noise, an entropy below that of all 19 shuffled copies rejects the hypothesis that the
temporal order is irrelevant. The significance level is 5% (1 in 20).

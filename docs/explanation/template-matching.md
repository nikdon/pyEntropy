# Template matching

*Sample, approximate, fuzzy, range, cosine similarity and distribution entropy*

Sample, approximate, fuzzy and range entropy ask: **if two segments of the signal are similar, are they still similar
one sample later?** If the answer is almost always yes, the signal is regular and the entropy is low. If the next
samples are unrelated, the entropy is high. Cosine similarity and distribution entropy compare segments of one length
only.

## A worked example

The example uses ten samples and segments of two consecutive samples (`m=2`). Such a segment is called a **template**.

```{eval-rst}
.. plot:: templates.py
   :alt: A line chart of the ten samples 1, 2, 3, 1, 2, 4, 1, 2, 3, 1. The template (1, 2) occurs three times. The next sample is 3 in two cases and 4 in one case.
```

The template (1, 2) occurs three times and forms three matching pairs. The template (2, 3) occurs twice and forms one
more pair, so **four pairs** match. The last template, (3, 1), is excluded because no sample follows it. With the next
sample included, (1, 2, 3) and (2, 3, 1) occur twice each, so **two pairs** still match.

Two of the four pairs still match one sample later. Sample entropy is the negative natural logarithm of this fraction,
−ln(2 / 4) = 0.69. With `tolerance=0.5`, only equal samples match:

```{testcode}
import pyentrp as pe

x = [1, 2, 3, 1, 2, 4, 1, 2, 3, 1]
print(round(pe.sample_entropy(x, m=2, tolerance=0.5), 2))
```

```{testoutput}
0.69
```

Measured values rarely repeat exactly. Two templates therefore match if all their samples differ by less than the
**tolerance**. The default tolerance of sample, approximate and fuzzy entropy is 0.2 standard deviations of the series.

## Sample entropy

{func}`~pyentrp.sample_entropy` is the basic measure of the family. It is widely used for heart rate and other
physiological signals.

- **Use:** the regularity of signals with at least about 200 samples.
- **Limitation:** a short series may contain no matching templates. The result is then `inf` or `nan`, with a warning.
  With 50 samples of white noise, such results occur in about three of ten realizations.
- **Limitation:** large spikes increase the standard deviation and therefore the default tolerance, so more templates
  match. Three spikes of 30 standard deviations in 1,000 samples of white noise lower the result from 2.20 to 1.55.

## Approximate entropy

{func}`~pyentrp.approximate_entropy` (1991) is the predecessor of sample entropy. It counts each template as matching
itself, so the result is always finite.

- **Use:** comparison with studies that report approximate entropy.
- **Limitation:** on a short series most matches are self-matches, which bias the result toward regularity. White noise
  gives about 0.3 with 50 samples and 1.7 with 1,000, whereas sample entropy stays near 2.2. Sample entropy was
  introduced to remove this bias.

## Fuzzy entropy

{func}`~pyentrp.fuzzy_entropy` replaces the binary match by a degree of similarity between 0 and 1. The degree decreases
smoothly with the distance between the templates. The mean of each template is subtracted first, so the measure ignores
the local level of the signal.

- **Use:** short or noisy series. Every pair of templates contributes to the result, which reduces its variation. For 50
  samples of white noise, the standard deviation across realizations is less than half that of sample entropy.
- **Limitation:** fuzzy entropy is the slowest measure in the package for 10,000 samples or more, because it evaluates
  an exponential for every pair of templates.
- **Definition:** the similarity is exp(−(d / r)ⁿ) for a distance d, the tolerance r and the `exponent` n. Chen et al.
  (2007) use exp(−dⁿ / r), which depends on the unit of the signal. For 1,000 samples of white noise with a standard
  deviation of 1, r = 0.2 and n = 2, the two definitions give 2.15 and 1.37. Pass `tolerance=r ** (1 / n)` to reproduce
  published values that use their definition.

## Range entropy

{func}`~pyentrp.range_entropy` replaces the distance of sample entropy by a relative one. It takes the absolute
differences between the samples of two templates. The distance is their maximum minus their minimum, divided by the sum
of both. The distance and the tolerance lie between 0 and 1 and do not depend on the amplitude of the signal.

- **Use:** signals whose amplitude changes for irrelevant reasons, such as an electrode with unstable contact. If the
  amplitude of white noise increases slowly by a factor of five, sample entropy decreases from 2.2 to about 1.9, and
  range entropy stays at 1.5.
- **Limitation:** two templates that differ by the same constant at every sample match, whatever the size of the
  constant.

## Cosine similarity entropy

{func}`~pyentrp.cosine_similarity_entropy` treats each template as a vector and compares the angles between the vectors,
not their lengths. A spike affects only the few templates that contain it.

- **Use:** signals with spikes or changes of gain.
- **Limitation:** if the signal has a large offset, all vectors point in nearly the same direction. The argument
  `zero_median=True` subtracts the median first.
- **Limitation:** the maximum does not correspond to noise. The measure is the entropy of a binary outcome, whether two
  templates are similar, so it is highest if half of the pairs are similar. White noise gives 0.37, and a sine wave
  gives 0.92.

## Distribution entropy

{func}`~pyentrp.distribution_entropy` uses no tolerance. It computes the distances between all pairs of templates and
returns the entropy of their histogram, normalized by default.

- **Use:** very short series. White noise gives about 0.9 with 50 samples and with 1,000 samples.
- **Limitation:** the value does not order signals from regular to irregular. A sine wave gives 0.80, and the same
  samples in random order give 0.78. Use the measure only to compare recordings of the same kind.

## Common properties

- **Computation time.** The measures compare pairs of templates, so the time grows with the square of the length. Sample
  and approximate entropy skip pairs that are too far apart to match, which makes them the fastest on long series.
  [Performance](../reference/performance.md) lists the timings.
- **Parameters.** All six measures take the template length `m`, which defaults to 2. [Choose the
  parameters](../how-to/choose-parameters.md) covers `m` and the tolerance.

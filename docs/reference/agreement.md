# Agreement with other libraries

The script [`benchmarks/crosscheck.py`](https://github.com/nikdon/pyEntropy/blob/master/benchmarks/crosscheck.py)
compares pyentrp with EntropyHub 2.0, NeuroKit2 0.3.0, antropy 0.2.3, ordpy and PyWavelets. It runs 129 checks of 33
cases on three signals. All results agree within 1e-12, and most agree within 1e-15.

The results differ where the definitions differ. Each difference below was confirmed by computing the definition of the
other library and comparing the results, which agree within 1e-12:

- Composite multiscale sample and permutation entropy: EntropyHub cuts every coarse-grained series to the same length;
  pyentrp keeps every complete block.
- Multiscale dispersion entropy: EntropyHub maps each coarse-grained series with its own mean and standard deviation.
  pyentrp keeps those of the original series, as the reference code of Azami does.
- Composite and refined composite multiscale sample entropy: NeuroKit2 selects every k-th sample, as
  `coarse_graining=pe.CoarseGraining.TIME_SHIFT` does. The default of pyentrp averages blocks of k samples. At a scale
  that does not divide the length of the series, NeuroKit2 drops the remaining samples and pyentrp keeps them.
- Dispersion entropy: NeuroKit2 uses the sample standard deviation (ddof=1) and divides an entropy in bits by ln(classes
  ** m); pyentrp uses the population standard deviation and divides by log2(classes ** m).
- Fuzzy entropy: Chen et al. (2007) and EntropyHub compute the similarity of two templates at distance d as exp(-d^n /
  r); pyentrp computes exp(-(d / r)^n). `tolerance=r ** (1 / n)` converts between them.
- Fuzzy entropy: NeuroKit2 always uses the exponent 1; the default of pyentrp is 2. `exponent=1` gives the result of
  NeuroKit2.
- Reverse dispersion entropy: EntropyHub sums (p - 1/K)² over the observed patterns, where p is the probability of a
  pattern. pyentrp sums over all K = classes ** m patterns, as the paper does.
- Cosine similarity entropy: EntropyHub rounds angles to 6 digits and tests angle < r; pyentrp tests angle <= r, as the
  paper does.
- Range entropy: EntropyHub never matches identical templates, because their range distance is 0/0. pyentrp counts them
  as matches.
- Corrected conditional entropy: EntropyHub counts the patterns of length L - 1 that occur once and divides by N.
  pyentrp counts those of length L and divides by the number of patterns.
- Slope entropy: EntropyHub divides by the number of distinct patterns, as the paper does; pyentrp divides by the number
  of windows unless `frequency=pe.SlopeFrequency.PATTERNS` is passed.
- Variance coarse-graining: EntropyHub uses the biased variance; pyentrp uses the unbiased variance, as the paper does.

The comparison excludes refined composite fuzzy entropy, because EntropyHub implements a variant that coarse-grains by
the standard deviation.

To run the comparison:

```bash
pip install EntropyHub neurokit2 antropy ordpy PyWavelets
python -m benchmarks.crosscheck
```

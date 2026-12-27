# Multiscale analysis

*multiscale, composite multiscale, refined composite multiscale and hierarchical entropy*

Multiscale analysis asks: **how does the entropy of a signal change if the signal is averaged over longer and longer
blocks?** It is not a measure itself. It applies a measure to the series averaged over blocks of k samples and returns
one value for each **scale** k.

## The purpose of several scales

At scale 1, white noise has a high sample entropy, because no sample contains information about the next one. White
noise has no structure at larger scales: its block averages are white noise with a smaller standard deviation. A signal
with structure on many time scales, such as 1/f noise, keeps its entropy, because averaging removes only its fastest
fluctuations.

```{eval-rst}
.. plot:: multiscale_curves.py
   :alt: Mean sample entropy over 10 realizations of 10,000 samples at scales 1 to 20. The curve of white noise starts at 2.2 and falls steadily to 0.8. The curve of 1/f noise starts at 1.6 and stays almost flat. The curves cross between scale 3 and scale 4.
```

```{testcode}
import numpy as np
import pyentrp as pe


def one_over_f(n, rng):
    """Shape a random spectrum so that the power falls as 1 / frequency."""
    freq = np.fft.rfftfreq(n)
    amplitude = np.zeros_like(freq)
    amplitude[1:] = freq[1:] ** -0.5
    return np.fft.irfft(amplitude * np.exp(2j * np.pi * rng.random(len(freq))), n=n)


sampen = pe.compositions.sample_entropy(m=2)
white_curves, pink_curves = [], []
for seed in range(10):
    rng = np.random.default_rng(seed)
    white, pink = rng.standard_normal(10_000), one_over_f(10_000, rng)
    white_curves.append(pe.multiscale(white, measure=sampen, scales=range(1, 21)))
    pink_curves.append(pe.multiscale(pink, measure=sampen, scales=range(1, 21)))

scales = np.array([1, 2, 5, 10, 20])
print("scale      ", *(f"{k:5d}" for k in scales))
for name, curves in [("white noise", white_curves), ("1/f noise", pink_curves)]:
    print(f"{name:11s}", *(f"{v:5.2f}" for v in np.mean(curves, axis=0)[scales - 1]))
```

```{testoutput}
scale           1     2     5    10    20
white noise  2.19  1.84  1.40  1.07  0.75
1/f noise    1.62  1.58  1.56  1.54  1.54
```

Each value is the mean over 10 realizations of 10,000 samples. The two curves cross, so the order of the two signals
depends on the scale. A value at scale 1 alone is not sufficient for a comparison.

The entropy of white noise decreases because the tolerance is fixed. At every scale it is 0.2 standard deviations **of
the original series**. Averaging reduces the standard deviation of white noise, so the tolerance becomes large relative
to the averaged series, and more templates match. The variance of 1/f noise is dominated by slow fluctuations, which
averaging preserves.

At scale k the series is divided into blocks of k samples, and each block is replaced by its mean. The procedure is
called **coarse-graining** and shortens the series by a factor of k.

```{eval-rst}
.. plot:: coarse_graining.py
   :alt: Sixty samples of white noise in gray, and over them twelve blue horizontal segments, one for each block of five samples, at the height of the block's mean. The segments vary much less than the samples.
```

The standard deviation of averaged white noise decreases with the square root of k, from 1.0 at scale 1 to 0.32 at scale
10. A tolerance of 0.2 then corresponds to about 0.6 standard deviations of the averaged series. The averaged series is
also k times shorter and contains fewer templates. The first three functions below differ in how they use the shorter
series. The fourth also analyzes the fluctuations that averaging removes.

## Multiscale

{func}`~pyentrp.multiscale` is the original method. It computes the measure of the series averaged over blocks of k
samples.

- **Use:** a first analysis, and comparison with published results.
- **Limitation:** only n / k samples remain at scale k, where n is the length of the series. At large scales, sample
  entropy often finds no matches and returns `inf` or `nan`, and its finite values vary strongly.

## Composite multiscale

At scale k the first block starts at any of the first k samples. This gives k coarse-grained series with offsets 0 to
k - 1.
{func}`~pyentrp.composite_multiscale` returns the mean of the measure over these series. The mean varies less than a
single value.

- **Use:** series of a few hundred samples, for which the basic method gives erratic curves.
- **Limitation:** one undefined value makes the mean undefined. On very short series the composite method is undefined
  *more* often than the basic method, as the table below shows.

## Refined composite multiscale

{func}`~pyentrp.refined_composite_multiscale` uses the same k series, but it pools their values of the statistic
*before* it takes the logarithm. For sample entropy, these values are the counts of template matches. A series without
matches then does not make the result undefined.

- **Use:** short series. The result varies less than that of the basic method and is rarely undefined.
- **Limitation:** the values of the statistic have to combine across the k series, as they do for sample, fuzzy,
  permutation, dispersion and slope entropy. These statistics come with a [pooling function](composition.md). For
  another statistic, pass one as `pool=`, or the function raises `TypeError`. [Measures](../reference/index.md) marks
  the suitable measures with "all".

The table compares the three methods for sample entropy at scale 10 on 100 realizations of white noise. The column
"undefined (n=150)" is the number of realizations with an `inf` or `nan` result, for 150 samples. The column "std
(n=300)" is the standard deviation of the result over the 100 realizations, for 300 samples.

```{testcode}
import warnings

warnings.simplefilter("ignore")
methods = {
    "multiscale": pe.multiscale,
    "composite": pe.composite_multiscale,
    "refined composite": pe.refined_composite_multiscale,
}


def at_scale_10(method, n):
    noise = [np.random.default_rng(seed).standard_normal(n) for seed in range(100)]
    return np.array([method(x, measure=sampen, scales=[10])[0] for x in noise])


print(f"{'method':17s} undefined (n=150)   std (n=300)")
for name, method in methods.items():
    undefined = np.sum(~np.isfinite(at_scale_10(method, 150)))
    std = np.std(at_scale_10(method, 300))
    print(f"{name:17s} {undefined:17d}   {std:11.2f}")
```

```{testoutput}
method            undefined (n=150)   std (n=300)
multiscale                       13          0.24
composite                        72          0.16
refined composite                 0          0.15
```

The composite method reduces the standard deviation of the basic method by a third, but it is undefined for 72 of the
100 realizations with 150 samples. The refined method has a similar standard deviation and is defined for all 100.

## Hierarchical

Averaging removes the fast fluctuations of the signal. {func}`~pyentrp.hierarchical` also analyzes them. It divides the
series into pairs of neighboring samples and computes the mean and the half difference of each pair, which gives two
series of half the length. It repeats the division for each new series until the tree has `depth` levels, and returns
the measure of every node. The nodes that contain only means are the series at scales 2, 4, 8 and so on.

- **Use:** signals whose fast fluctuations carry information that averaging removes.
- **Limitation:** the series is cut to the largest power of two. With 1,000 samples, 488 are not used.
- **Order of the result:** the function returns `2 ** depth - 1` values, level by level. The children of node i are node
  2i + 1 (means) and node 2i + 2 (half differences).

The two series in the example have the same pair means. Their half differences contain the same values, in regular order
in one series and in random order in the other. The values at scales 2 and 4 are therefore identical, and only the value
of the half differences distinguishes the series:

```{testcode}
rng = np.random.default_rng(42)
pairs = np.arange(512)
slow = np.sin(2 * np.pi * pairs / 64) + 0.1 * rng.standard_normal(512)
fast = 0.5 * np.sin(2 * np.pi * pairs / 5.3)

close = pe.compositions.sample_entropy(m=2, tolerance=0.1)
for name, fast_part in [("regular", fast), ("shuffled", rng.permutation(fast))]:
    x = np.empty(1024)
    x[0::2], x[1::2] = slow + fast_part, slow - fast_part
    averaged = pe.multiscale(x, measure=close, scales=range(1, 5))
    tree = pe.hierarchical(x, measure=close, depth=2)
    print(f"{name:8s} scale 2: {averaged[1]:.2f}  scale 4: {averaged[3]:.2f}", end="  ")
    print(f"differences: {tree[2]:.2f}")
```

```{testoutput}
regular  scale 2: 0.90  scale 4: 0.74  differences: 0.15
shuffled scale 2: 0.90  scale 4: 0.74  differences: 1.70
```

## Interpretation of a curve

- **Decreasing:** the signal is irregular only on short time scales, and averaging removes the irregularity. White noise
  is an example.
- **Constant:** the signal is irregular on all time scales. 1/f noise is an example.
- **Increasing:** neighboring samples are similar, and the irregularity appears only at larger scales. The sample
  entropy of a random walk of 5,000 samples increases from about 0.1 at scale 1 to about 0.5 at scale 20, on average
  over 100 realizations.

Compare whole curves, for recordings with the same length and parameters. A single scale contains little information.

## Length of the series

The number of samples at the largest scale, n / k, determines the reliability of the result. For sample entropy with
`m=2`, use at least 200 samples at the largest scale, which requires a series of 4,000 samples for scale 20. The
standard deviation across realizations of white noise is then about 0.05. For shorter series, use the composite method,
the refined composite method or a smaller `scale`. A scale with too few samples returns `nan` with a warning.

## Time shift instead of the mean

Averaging weakens the fluctuations that are faster than a block. `coarse_graining=pe.CoarseGraining.TIME_SHIFT` does
not average: the series at scale k holds every k-th sample of the signal. {func}`~pyentrp.composite_multiscale` then
returns time-shift multiscale entropy, which Pham introduced in 2017.

Every k-th sample of white noise is again white noise with the same standard deviation. Its sample entropy therefore
stays the same across scales. With averaging, it falls:

```{testcode}
x = np.random.default_rng(42).standard_normal(10_000)
for method in (pe.CoarseGraining.MEAN, pe.CoarseGraining.TIME_SHIFT):
    curve = pe.composite_multiscale(x, measure=sampen, scales=[1, 2, 5, 10], coarse_graining=method)
    print(f"{method:10s}", *(f"{v:5.2f}" for v in curve))
```

```{testoutput}
mean        2.18  1.84  1.41  1.08
time_shift  2.18  2.18  2.17  2.19
```

- **Use:** a question about the dependence between samples that are k steps apart.
- **Limitation:** aliasing. No filter runs before the selection, so fast fluctuations appear as slower ones.

A statistic with a `delay` setting, such as {class}`~pyentrp.OrdinalPatterns`, also reads samples that are k steps
apart. {func}`~pyentrp.refined_composite_multiscale` with `TIME_SHIFT` and `pool=pe.pooled_counts` counts the patterns
of the original series with `delay=k`.

## Variance instead of the mean

`coarse_graining=pe.CoarseGraining.VARIANCE` replaces each block by its variance instead of its mean, to analyze how the volatility of
the signal changes. Scale 1 is `nan`, because the variance of one sample is undefined. Variances have a different unit
from the signal, so pass the `tolerance` explicitly. [Multiscale functions](../reference/multiscale.md) describes the
other parameters.

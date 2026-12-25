# Your first entropy analysis

In this tutorial you generate three signals, compute two entropy measures for each, and test how noise, shuffling and
averaging change the results. The tutorial takes about 15 minutes and requires Python 3.11 or later.

## Install

```console
$ pip install pyentrp matplotlib
```

## Generate three signals

Run the code in a notebook or in a script. It generates a sine wave with a period of 50 samples, white noise, and the
sum of the sine wave and half of that noise. **White noise** is a sequence of independent random numbers from one
distribution. The random seed is fixed, so your results match the results on this page.

```{testcode}
import numpy as np
import pyentrp as pe

rng = np.random.default_rng(42)
sine = np.sin(2 * np.pi * np.arange(1000) / 50)
noise = rng.standard_normal(1000)
signals = {"sine": sine, "sine and noise": sine + 0.5 * noise, "white noise": noise}
```

## Plot the signals

```python
import matplotlib.pyplot as plt

_, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 3))
for ax, (name, x) in zip(axes, signals.items()):
    ax.plot(x[:150])
    ax.set_title(name)
plt.show()
```

```{eval-rst}
.. plot:: tutorial_signals.py
   :alt: Three line charts of 150 samples. A smooth sine wave. The same wave with
         noise. White noise, which fluctuates without a visible pattern.
```

The plot shows the first 150 samples of each signal. The sine wave is smooth and periodic. White noise fluctuates from
sample to sample without a visible pattern. In the middle signal the sine wave is still visible under the noise.

## Compute two measures

The two measures compare the samples in different ways:

- {func}`~pyentrp.permutation_entropy` ranks the samples in every embedding vector, or window, of 3 consecutive samples
  (`order=3`). It counts the resulting **ordinal patterns**, such as rising, falling or a peak. Three samples have six
  possible patterns. `normalize=True` scales the result to lie between 0 and 1.
- {func}`~pyentrp.sample_entropy` finds pairs of similar **templates**, which are segments of 2 consecutive samples
  (`m=2`). Its value is low if most of these pairs are still similar one sample later.

```{testcode}
for name, x in signals.items():
    perm = pe.permutation_entropy(x, order=3, normalize=True)
    samp = pe.sample_entropy(x, m=2)
    print(f"{name:15s} permutation: {perm:.2f}   sample: {samp:.2f}")
```

```{testoutput}
sine            permutation: 0.49   sample: 0.25
sine and noise  permutation: 1.00   sample: 1.79
white noise     permutation: 1.00   sample: 2.20
```

Both measures are lowest for the sine wave, the most predictable of the three signals. A permutation entropy of 1.00
means that all six patterns are about equally frequent. The sine wave with noise already reaches 1.00, so permutation
entropy does not distinguish it from white noise. Sample entropy does: its value for the sine wave with noise lies
between the other two.

## Add noise step by step

Increase the amplitude of the noise and compute both measures at each level:

```{testcode}
for level in [0, 0.05, 0.1, 0.2, 0.5, 1.0]:
    x = sine + level * noise
    perm = pe.permutation_entropy(x, order=3, normalize=True)
    samp = pe.sample_entropy(x, m=2)
    print(f"noise {level:4.2f}   permutation: {perm:.2f}   sample: {samp:.2f}")
```

```{testoutput}
noise 0.00   permutation: 0.49   sample: 0.25
noise 0.05   permutation: 0.81   sample: 0.38
noise 0.10   permutation: 0.96   sample: 0.68
noise 0.20   permutation: 0.99   sample: 1.14
noise 0.50   permutation: 1.00   sample: 1.79
noise 1.00   permutation: 1.00   sample: 2.12
```

Sample entropy increases at every step. Permutation entropy also increases, but it reaches its maximum of 1.00 at a
noise level of 0.5. A window of three samples is short compared with the period of 50 samples, so the noise determines
the order within the window. [Choose a measure](how-to/choose-a-measure.md) relates measures to questions.

## Shuffle the samples

Shuffling keeps every value and destroys the temporal order. If the temporal order contains structure, shuffling
increases the entropy:

```{testcode}
for name, x in signals.items():
    before = pe.sample_entropy(x, m=2)
    after = pe.sample_entropy(rng.permutation(x), m=2)
    print(f"{name:15s} original: {before:.2f}   shuffled: {after:.2f}")
```

```{testoutput}
sine            original: 0.25   shuffled: 1.90
sine and noise  original: 1.79   shuffled: 2.20
white noise     original: 2.20   shuffled: 2.13
```

The entropy of the sine wave increases, with and without noise. White noise has no temporal structure, so its value
changes only by chance. The same comparison is a test for your own data. Generate 19 shuffled copies. If the entropy of
your series is below all 19, the test rejects the hypothesis that the temporal order is irrelevant. The significance
level is 5%.

## Compute a measure at several scales

{func}`~pyentrp.multiscale` divides the signal into blocks of k samples, replaces each block by its mean, and computes
the measure of the result. It repeats the procedure for each requested scale k. Scale 1 is the signal
itself.

A multiscale function takes a **measure**. It has a statistic, which is a function of a series, and a functional of its
value. {class}`~pyentrp.OrdinalPatterns` computes the distribution of the ordinal patterns, and
{func}`~pyentrp.shannon` computes its entropy. Together they give the permutation entropy of the first example, and
`partial` passes `normalize=True` to `shannon`. The example applies the measure to the two signals with noise:

```{testcode}
from functools import partial

permen = pe.Measure(pe.OrdinalPatterns(order=3), partial(pe.shannon, normalize=True))
for name in ["sine and noise", "white noise"]:
    x = signals[name]
    values = pe.multiscale(x, measure=permen, scales=range(1, 7))
    print(f"{name:15s}", values.round(2))
```

```{testoutput}
sine and noise  [1.   0.99 0.97 0.94 0.87 0.82]
white noise     [1.   1.   1.   1.   1.   0.99]
```

Averaging reduces the noise and preserves the slow sine wave. The permutation entropy of the sine wave with noise
therefore decreases with the scale, and that of white noise stays near 1. Sample entropy behaves differently: its value
for white noise also decreases with the scale. [Multiscale analysis](explanation/multiscale.md) explains the reason.

## Summary

- Most entropy measures are low for predictable signals and high for unpredictable signals.
- Different measures respond to different properties. At scale 1, sample entropy distinguished the sine wave with noise
  from white noise, and permutation entropy did not.
- A single value has little meaning. Compare values of one measure, computed with the same parameters on series of the
  same length.
- A comparison with shuffled copies tests whether the temporal order matters.
- Averaging over several scales separates fast noise from slow structure.

## Next steps

- [What entropy measures quantify](explanation/index.md) explains the principle of each measure.
- [Composition](explanation/composition.md) explains statistics, functionals and measures.
- [Choose a measure](how-to/choose-a-measure.md) relates measures to questions.
- [Choose the parameters](how-to/choose-parameters.md) covers `order`, `m`, the tolerance and the length of the series.
- [Handle short series, nan and inf](how-to/handle-missing-values.md) covers series with gaps.
- [Use entropy measures as model features](how-to/build-features.md) covers feature matrices.
- [Measures](reference/index.md) lists every measure and its parameters.

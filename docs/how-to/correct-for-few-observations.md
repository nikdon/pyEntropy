# Correct for few observations

This guide reduces the bias of an entropy that is estimated from a short series, and states what the estimators cannot
do.

## The bias

The entropy of the relative frequencies, the **plug-in estimate**, is too low if the number of observations is small
compared with the number of possible outcomes. Some outcomes are never observed, and the frequencies of the others vary
by chance. [Choose the parameters](choose-parameters.md#the-length-of-the-series) recommends about 10 observations per
outcome. Below that, a probability estimator or a bias correction reduces the bias. Lengthening the series is better.

Four functions do this:

| Function | Input | Result | Method |
|---|---|---|---|
| {func}`~pyentrp.additive_smoothing` | counts | a distribution | adds a constant to the count of every possible outcome |
| {func}`~pyentrp.james_stein` | counts | a distribution | moves the frequencies toward the uniform distribution (James-Stein) |
| {func}`~pyentrp.miller_madow` | counts | bits | bias correction: adds a term to the plug-in entropy |
| {func}`~pyentrp.chao_shen` | counts | bits | accounts for the outcomes that were not observed |

The first two are probability estimators. They return a distribution, so an information measure follows them. The last
two return the entropy.

## A worked example

White noise gives every ordinal pattern the same probability. For `order=4` there are 24 patterns, so the true entropy
is log2(24) = 4.585 bits. A series of 50 samples has only 47 embedding vectors, called windows:

```{testcode}
import numpy as np
import pyentrp as pe

x = np.random.default_rng(42).standard_normal(50)


def added_half(distribution):
    return pe.shannon(pe.additive_smoothing(distribution, pseudocount=0.5))


def james_stein_entropy(distribution):
    return pe.shannon(pe.james_stein(distribution))


functionals = {
    "plug-in": pe.shannon,
    "add 1/2": added_half,
    "James-Stein": james_stein_entropy,
    "Miller-Madow": pe.miller_madow,
    "Chao-Shen": pe.chao_shen,
}
patterns = pe.OrdinalPatterns(order=4)
estimators = {name: pe.Measure(patterns, functional) for name, functional in functionals.items()}
print(f"true {np.log2(24):.3f}")
for name, measure in estimators.items():
    values = [measure(np.random.default_rng(seed).standard_normal(50)) for seed in range(200)]
    print(f"{name:12s} one series {measure(x):.3f}   mean of 200 {np.mean(values):.3f}")
```

```{testoutput}
true 4.585
plug-in      one series 4.224   mean of 200 4.215
add 1/2      one series 4.393   mean of 200 4.377
James-Stein  one series 4.585   mean of 200 4.577
Miller-Madow one series 4.516   mean of 200 4.522
Chao-Shen    one series 4.645   mean of 200 4.669
```

The plug-in estimate is too low by 0.37 bits on average, and each of the four functions brings the mean closer to the
true value. They do not agree with each other. The example favors `james_stein`, because it moves the frequencies
toward the uniform distribution, which is the true distribution here. Chao-Shen overshoots: its mean is above the true
value, and its result for this one series is above the largest possible entropy. State which estimator you used.

Each of these measures works with the multiscale functions. In refined composite analysis, use `pool=pe.pooled_counts`
to retain observation counts across offsets. For normalized values, pass `normalize=True` to `shannon`
after `additive_smoothing` or `james_stein`. `miller_madow` and `chao_shen` return bits, which you can divide by log2 of
the number of outcomes.

## Pooling

The default pool for pattern statistics, {func}`~pyentrp.mean_distribution`, averages probabilities across offsets.
Those averaged probabilities lack the observation counts these estimators use. When only one offset is usable, the
default keeps its original counts. To use a count-based estimator across all scales in
{func}`~pyentrp.refined_composite_multiscale`, pass {func}`~pyentrp.pooled_counts`:

```{testcode}
x = np.random.default_rng(42).standard_normal(300)
measure = pe.Measure(pe.OrdinalPatterns(order=4), pe.miller_madow)
print(pe.refined_composite_multiscale(x, measure=measure, scales=[1, 5, 10], pool=pe.pooled_counts).round(3))
```

```{testoutput}
[4.601 4.592 4.589]
```

## Limits

- **Overlapping windows are dependent.** The four functions assume independent observations. Neighboring windows share
  samples, so the number of observations is effectively smaller than the count. Treat the results as
  approximations, and compare only values that were computed with the same estimator on series of the same length.
- **Not for weighted distributions.** {class}`~pyentrp.OrdinalPatterns` with `weights=` and spectra hold
  weights, not counts. The four functions raise `ValueError` for them.
- **The number of outcomes must be known and limited.** `additive_smoothing` and `james_stein` need a known number of
  possible outcomes of at most a million. `miller_madow` and `chao_shen` do not need it.
- **Values can exceed the maximum.** `miller_madow` and `chao_shen` can return more than log2 of the number of
  outcomes.
- **Not for templates.** Sample, fuzzy and approximate entropy compare templates, not counts of outcomes, so these
  functions do not apply to them.

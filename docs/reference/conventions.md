# Conventions

The rules on this page apply to every function.

## Calls

- Every scalar measure takes the series first and all other parameters by keyword, for example
  `pe.sample_entropy(x, m=2)`.
- For one number from one series, call a named function. For several time scales or several results, take a measure
  from `pyentrp.compositions`, which also holds measures without a named function. For your own parts, make a `Measure`.
- Multiscale functions take the series first. Pass a measure and the scales, for example
  `pe.multiscale(x, measure=pe.compositions.sample_entropy(m=2), scales=[1, 2, 4])`, or a function
  of a series with `func=`.
- A statistic takes its settings by keyword and checks them when it is made.
- `from pyentrp import entropy` keeps the API of 2.x and is deprecated, see
  [Migrate from 2.x](../how-to/migrate-from-2.md).

## Parameter names

| Name | Meaning |
|---|---|
| `m` | Embedding dimension: the length of a template, pattern or embedding vector. It is used by the [template-matching](../explanation/template-matching.md) measures, the dispersion entropies, bubble, slope and SVD entropy and {func}`~pyentrp.time_delay_embedding`. Sample, approximate, fuzzy and range entropy compare templates of `m` and `m + 1` samples. |
| `order` | Order of the ordinal patterns, equal to their embedding dimension. It is used by the permutation entropies and statistical complexity. |
| `delay` | Time delay: the distance between the samples of a pattern or embedding vector. 1 means neighbors. |
| `tolerance` | Tolerance r: the distance threshold for a match between two templates. The next table lists the units. |
| `normalize` | Divide by the largest possible value, so that the result lies between 0 and 1. Lempel-Ziv complexity and corrected conditional entropy are the exceptions. The first is divided by the value expected for a long random series and exceeds 1 for some series. The second is divided by the Shannon entropy of the levels. The default is False, but True for distribution entropy and Lempel-Ziv complexity, as their papers define them normalized. |
| `scales` | Ordered, distinct positive integers. {func}`~pyentrp.hierarchical` takes `depth`, the number of levels of its tree. Default depth: 3. |

The unit of `tolerance` depends on the measure:

| Measures | Unit | Default |
|---|---|---|
| Sample, approximate and fuzzy entropy | the unit of the signal | `0.2 * np.std(x)` |
| Range entropy | none (from 0 to 1) | 0.2 |
| Cosine similarity entropy | angle divided by π | 0.07 |

## Terms and symbols

The symbols of the literature for the terms and parameters of this package:

| Term or parameter | Symbol | Meaning |
|---|---|---|
| `time_series` | x | the series, of N samples |
| `m` | m | embedding dimension, the length of a template, pattern or embedding vector |
| `order` | m | order of the ordinal patterns, equal to their embedding dimension |
| `delay` | tau | time delay between the samples of a template, pattern or embedding vector |
| `tolerance` | r | largest distance at which two templates match; fuzzy entropy uses it as the width of its membership function |
| `exponent` | n | exponent of the fuzzy membership function exp(-(d / r)^n) for a distance d |
| `classes` | c | number of classes of dispersion patterns |
| `q` | q | order of Rényi entropy, entropic index of Tsallis entropy |
| `scale`, `scales` | tau | scale factor of the coarse-graining. These pages write k, because tau is also the time delay. |
| `n_templates` | N - m | number of templates that sample entropy compares |
| `matches_m` | B | template matches of length m |
| `matches_m1` | A | template matches of length m + 1 |
| `phi_m`, `phi_m1` | Phi^m, Phi^(m+1) | mean logarithms of the shares of matching templates, in approximate entropy |
| `similarity_m`, `similarity_m1` | phi^m, phi^(m+1) | mean similarities of the templates, in fuzzy entropy |
| `total_outcomes` | m! for ordinal patterns, c^m for dispersion patterns | number of outcomes of the outcome space, including those with probability 0 |
| `support_size` | S | number of outcomes with a positive probability |
| {func}`~pyentrp.disequilibrium` | D | sum of the squared differences from the uniform distribution |
| {func}`~pyentrp.jensen_shannon_complexity` | C | normalized entropy H times the normalized Jensen-Shannon divergence Q_J from the uniform distribution |

## Input

- The series of a measure must be finite. A measure raises an error for a masked value, `NaT` and text. A conversion
  to numbers would use the value under a mask, turn `NaT` into a number and read text as a number.
- Named functions take one-dimensional lists or arrays. Measures and multiscale functions
  also accept batches with an explicit `axis` for time.
- The minimum number of samples depends on the measure and its parameters.
- Integers above 2**53, such as nanosecond timestamps, are compared and subtracted before they are rounded to floats.
  Block means are floats and do round them. The multiscale functions therefore subtract a common offset first if the
  statistic does not depend on the level of the series. With `func=`, a plain function as the statistic, amplitude
  weights or weights of your own, subtract the offset yourself, as in `x - x.min()`.
- {func}`~pyentrp.shannon_entropy` is the exception: it accepts strings, bytes and sequences of any values. An empty
  series raises `ValueError`, and an iterator or a set raises `TypeError`.

## Errors, `nan` and `inf`

| Case | Result |
|---|---|
| Wrong type, such as `m=2.5` | `TypeError` |
| Value out of range, such as `delay=0` | `ValueError` |
| Text in a series | `TypeError` |
| NaN, `NaT`, infinity, a masked value or an omitted time axis for a batch | `ValueError` |
| Series too short for the measure | `ValueError` |
| Series too short at some scale of a multiscale function | `nan` at that scale, and one `RuntimeWarning` |
| Sample and range entropy: templates of `m` samples match, but no templates of `m + 1` samples do | `inf`, and a `RuntimeWarning` |
| Sample and range entropy: no templates match | `nan`, and a `RuntimeWarning` |
| Fuzzy entropy: the mean similarity of the templates is 0 | `nan`, and a `RuntimeWarning` |

[Handle short series, nan and inf](../how-to/handle-missing-values.md) describes how to handle these cases.

## Units

Sample, approximate, fuzzy and range entropy use natural logarithms and give nats. The other measures use base 2 and
give bits. [Measures](index.md) lists the exceptions. One nat is about 1.44 bits.

## Types

The package ships its type annotations through `py.typed`. Type checkers report unknown and mistyped parameters, and
can check that the functional of a measure fits the value of its statistic.

# Composition

*Statistics, functionals, measures and procedures*

A measure in this package has two parts. A **statistic** is a function of a series, and a **functional** turns the value
of the statistic into a number:

```text
series --statistic--> value --functional--> number          measure = pe.Measure(statistic, functional)
```

Everything else is combined with plain Python: functions, dicts, arguments and objects. There are no operators,
decorators or registries to learn. [Compose a measure](../how-to/compose-a-measure.md) takes you through the steps.
[Use your own function](../how-to/use-your-own-function.md) shows how to add your own
parts. [Architecture](architecture.md) shows where each part is in the code.

## Why two parts

One number from one series needs no composition: call `pe.sample_entropy(x)`. The two parts matter in an analysis of
several time scales, and when you want several results from one series.

**Settings from the original series.** A procedure derives shorter series and applies a measure to each. A measure, such
as one from {mod}`pyentrp.compositions`, computes the tolerance once, from the original series. A named function
computes it again from each shorter series, so the two give different curves:

```{testcode}
import numpy as np
import pyentrp as pe

x = np.random.default_rng(42).standard_normal(1000)
print(pe.multiscale(x, measure=pe.compositions.sample_entropy(), scales=range(1, 6)).round(2))
print(pe.multiscale(x, func=pe.sample_entropy, scales=range(1, 6)).round(2))
```

```{testoutput}
[2.2  1.97 1.6  1.65 1.5 ]
[2.2  2.27 2.09 2.13 2.55]
```

**Several results from one computation.** The complexity-entropy causality plane needs the entropy and the complexity
of the same patterns. One measure returns both, and the patterns are counted once:

```{testcode}
plane = pe.compositions.complexity_entropy_causality_plane(order=4)
print({name: round(value, 4) for name, value in plane(x).items()})
```

```{testoutput}
{'H': 0.9971, 'C': 0.0037}
```

## The terms

| Term | Meaning |
|---|---|
| Statistic | A function of a series, or an object with a `fit` method, such as {class}`~pyentrp.OrdinalPatterns`. |
| Value of a statistic | What the statistic computes from one series. It can be any object. The library uses immutable ones, such as a {class}`~pyentrp.Distribution` or {class}`~pyentrp.TemplateMatches`. |
| Functional | An ordinary function of that value that returns a number, such as {func}`~pyentrp.shannon`. A functional of a distribution is an information measure. |
| {class}`~pyentrp.Measure` | A statistic and a functional, or a dict of named functionals. |
| Procedure | {func}`~pyentrp.multiscale` and the other three. It derives series and knows no particular measure. |

## A measure is a statistic and a functional

Options of the functional are bound with `functools.partial`, as for any Python function:

```{testcode}
from functools import partial

import numpy as np
import pyentrp as pe

x = np.random.default_rng(42).standard_normal(1000)
measure = pe.Measure(pe.OrdinalPatterns(order=4), partial(pe.shannon, normalize=True))
print(round(measure(x), 4), round(pe.permutation_entropy(x, order=4, normalize=True), 4))
```

```{testoutput}
0.9971 0.9971
```

A named function, such as {func}`~pyentrp.permutation_entropy`, is the shortcut for one series. It is the same
calculation. A measure is what you pass to a procedure, which needs the two parts apart. {mod}`pyentrp.compositions`
holds the established measures in this form, under the names of the literature.

The value of the statistic is useful on its own. It keeps what the estimate rests on, such as the counts.
{func}`~pyentrp.compute_statistic` returns it:

```{testcode}
distribution = pe.compute_statistic(x, pe.OrdinalPatterns(order=3))
print(distribution.counts.tolist(), distribution.status)
print(round(pe.shannon(distribution), 4), round(pe.renyi(distribution, q=2), 4))
```

```{testoutput}
[190, 161, 159, 168, 171, 149] ok
2.5808 2.5766
```

## Several results from one statistic

A dict of named functionals gives a dict of results. The statistic is computed only once, so the results describe the
same patterns:

```{testcode}
plane = pe.Measure(pe.OrdinalPatterns(order=4), {"H": partial(pe.shannon, normalize=True), "C": pe.jensen_shannon_complexity})
print({name: round(value, 4) for name, value in plane(x).items()})
```

```{testoutput}
{'H': 0.9971, 'C': 0.0037}
```

Two steps in a row need no special form either. Write a function that calls both:

```{testcode}
def smoothed(distribution):
    return pe.renyi(pe.additive_smoothing(distribution, pseudocount=0.5), q=2)


print(round(pe.Measure(pe.OrdinalPatterns(order=4), smoothed)(x), 4))
```

```{testoutput}
4.559
```

## Parts are arguments

A variant of a statistic is chosen by an argument, not by a subclass. Weighted permutation entropy differs from
permutation entropy only in the weight of each window, so the weights are an argument of
{class}`~pyentrp.OrdinalPatterns`:

```{testcode}
weighted = pe.OrdinalPatterns(order=2, weights=pe.VarianceWeights())
print(round(pe.shannon(pe.compute_statistic(x, weighted)), 4), round(pe.weighted_permutation_entropy(x), 4))
```

```{testoutput}
0.9984 0.9984
```

The same holds for the tolerance of the template-matching statistics. One class then covers every combination, and you
can pass a function of your own where the library offers none.

## Pooling is a function of a list

Refined composite analysis combines the values of a statistic on several coarse-grained series before it applies the
functional. What "combine" means depends on the value: counts of template matches are added, and pattern distributions
are averaged. The function that does it takes the list of values and returns one value. Every statistic of the library
that works with the refined method has a usual one. The default keeps the original statistic when only one offset
is usable, including at scale 1. Pass another one, or one for your own statistic, as `pool=` of
{func}`~pyentrp.refined_composite_multiscale`.

Averaging the estimates, averaging the distributions and adding the counts are different operations. Take two series
with the counts `[9, 1]` and `[0, 1]` of two outcomes:

```{testcode}
a = pe.Distribution.from_counts([9, 1], outcome_space="example")
b = pe.Distribution.from_counts([0, 1], outcome_space="example")
averaged = pe.mean_distribution([a, b])
added = pe.pooled_counts([a, b])

print("average the estimates:    ", round((pe.shannon(a) + pe.shannon(b)) / 2, 3))
print("average the distributions:", averaged.probabilities.round(3).tolist(), round(pe.shannon(averaged), 3))
print("add the counts:           ", added.probabilities.round(3).tolist(), round(pe.shannon(added), 3))
```

```{testoutput}
average the estimates:     0.234
average the distributions: [0.45, 0.55] 0.993
add the counts:            [0.818, 0.182] 0.684
```

- **Average the estimates.** {func}`~pyentrp.composite_multiscale` does this. It evaluates each series and returns the
  mean of the results.
- **Average the distributions.** {func}`~pyentrp.mean_distribution` gives each series the same weight, whatever its
  number of observations.
- **Add the counts.** {func}`~pyentrp.pooled_counts` gives each observation the same weight. It needs counts.

The function gets all values at once, not two at a time, because averaging in pairs depends on the grouping. For
three series with probabilities 0, 0 and 1 of one outcome, pairwise averaging gives 1/2 or 1/4. Dividing once at the
end gives 1/3.

## Calibration is a fit method

Some settings depend on the data. The default tolerance of sample entropy is 0.2 standard deviations, and the class
boundaries of dispersion entropy follow from the mean and the standard deviation. A procedure that derives new series
has to know whether such a setting is computed once, from the original series, or again for each derived series. The two
choices give different results.

A statistic that needs the original series therefore has a `fit` method. It takes the original series and returns a
{class}`~pyentrp.FittedStatistic`, which computes its value for that series and for all series derived from it with the
same settings. To compute the setting for each derived series instead, say so:

```{testcode}
derived = pe.TemplateMatching(tolerance=pe.StandardDeviationTolerance(0.2, reference=pe.ToleranceReference.DERIVED))
for statistic in (pe.TemplateMatching(), derived):
    print(pe.multiscale(x, measure=pe.Measure(statistic, pe.entropy_rate), scales=range(1, 6)).round(2))
```

```{testoutput}
[2.2  1.97 1.6  1.65 1.5 ]
[2.2  2.27 2.09 2.13 2.55]
```

A plain function of a series needs no `fit`. It is applied to each derived series on its own. For a statistic with
both `fit` and `__call__`, `Measure` and `compute_statistic` use `fit`. Passing the object as `func=` calls it
directly on each derived series.

## Measures are values

The statistics of the library are frozen. They compare by value, print with their settings and can be pickled. A measure
can be pickled if its functions can, which allows sending it to another process. Functions defined at module level can.
A lambda or a local function cannot.

# Architecture

*How the code is organized*

This page is for a person who opens the code for the first time. [Composition](composition.md) explains the same parts
from the side of a user, with examples.

## The core idea

```text
series ----> statistic ----> its value ----> functional ----> number
             \_______________________________/
                      held by a Measure
```

A statistic is a function of a series, such as the distribution of its ordinal patterns. A functional turns the value
of the statistic into a number. A `Measure` holds the two parts, so that a procedure can apply them to many series.
Everything else in the library is a statistic, a value of a statistic, a functional or a procedure, or a tool to write
one.

## The tree

```text
pyentrp/
  __init__.py          every public name                                  start: the module docstring
  measure.py           what is a measure made of?                         start: here, read it first
  measures/            what does each measure compute from one series?    start: permutation.py
  compositions/        which parts make each established measure?         start: ordinal_patterns.py
  distributions/       how often does each outcome occur?                 start: distribution.py
  template_matching/   how often do similar templates repeat?             start: search.py, match_blocks
  scales/              how does it change across time scales?             start: procedures.py
  _common/             how are input and signals handled?                 start: validation.py
  typing.py            types for code that extends the package
  entropy.py           the deprecated 2.x API, translated to version 3
```

Each `__init__.py` of a package lists its files and says what each file holds.

## The components

| Component | Responsibility | Example |
|---|---|---|
| Statistic | Holds the settings and computes its value from a series. It is a function of a series, or has a `fit` method that calibrates on the original series. | {class}`~pyentrp.OrdinalPatterns` |
| {class}`~pyentrp.FittedStatistic` | Returned by `fit`. Holds the calibrated `compute` function, the shortest length that it accepts and the usual way to pool its values. | |
| Value of a statistic | Keeps what the estimate rests on, such as counts. The values of the library are immutable. | {class}`~pyentrp.Distribution` |
| Functional | Turns one value of a statistic into one real number. An information measure is a functional of a distribution. | {func}`~pyentrp.shannon` |
| {class}`~pyentrp.Measure` | Holds a statistic and a functional, or a dict of named functionals. It depends on no series. | |
| Procedure | Derives series from a series and applies a measure to them. It knows no particular measure. | {func}`~pyentrp.multiscale` |

A call of a measure on one series validates the series, calls `fit`, calls `compute` and then the functional.
`measure.py` holds all of these steps and is short.

## A multiscale call

The four procedures are in `scales/procedures.py`. They share one path. For each original series:

```text
original series
     |
     |  validate, then fit the statistic ONCE                  --> FittedStatistic
     v
derive series                                                  scales/decomposition.py
     |
     |  for each scale, or for each node of the tree:
     v
  multiscale, hierarchical       one series   --> compute --> functional
  composite_multiscale           every offset --> compute --> functional of each --> average the numbers
  refined_composite_multiscale   every offset --> compute --> pool the values --> functional once
     |
     v
one value for each scale or node
```

- `multiscale` takes the coarse-grained series that starts at the first sample. At scale k, the two composite
  procedures take the k coarse-grained series with offsets 0 to k - 1.
- `hierarchical` fits on the whole series, and then builds the tree from its longest part with a power-of-two length.
- A result is NaN, with one warning for the whole call, if there is too little data. `composite_multiscale` needs the
  series of every offset to be long enough. `refined_composite_multiscale` pools those that are long enough, and leaves
  out the others.
- A function passed as `func=` is wrapped in a `Measure`, so it takes the same path.

## Which package may import which

An arrow means "imports". The list shows the imports of the current code.

```text
compositions/        --> measures/, distributions/, template_matching/, measure.py, _common/
scales/              --> measure.py, _common/
measures/            --> distributions/, template_matching/, measure.py, _common/
template_matching/   --> measure.py, _common/
distributions/       --> _common/
measure.py           --> _common/
_common/             --> nothing else in pyentrp

typing.py            --> the files that define the types of the public signatures
entropy.py           --> pyentrp, measures/sample.py, _common/
__init__.py          --> the packages above and measure.py, not typing.py or entropy.py
```

`tests/test_api_contract.py` reads the imports from the source and enforces these rules:

- There are no import cycles.
- The files in `measures/` do not import each other. What they share goes into `distributions/` or
  `template_matching/`.
- `distributions/`, `template_matching/` and `measure.py` do not import `measures/` or `scales/`.
- `distributions/` and `template_matching/` do not import each other.
- The files in `compositions/` do not import each other. Outside it, only `pyentrp/__init__.py` imports it.
- Only `scales/`, `pyentrp/__init__.py` and `typing.py` import `scales/`. Only `pyentrp/__init__.py` may import `entropy.py`.

## Key decisions

**Composition, not inheritance.** No class of the library has a subclass, apart from exceptions and protocols. A variant
is an argument, such as `weights=`. A new part needs no base class, only the right function or method. See [Parts are
arguments](composition.md#parts-are-arguments).

**Calibration through `fit`.** A procedure has to fix settings such as a tolerance on the original series, not on each
derived series. `fit` is the one place where a statistic sees the original series. See [Calibration is a fit
method](composition.md#calibration-is-a-fit-method).

**Pooling is a function of a list.** Its result does not depend on how pairs are grouped, and any function of a list
works. See [Pooling is a function of a list](composition.md#pooling-is-a-function-of-a-list).

**Each value of a match statistic computes its own entropy rate.** Sample, fuzzy and approximate entropy have different
formulas. Each value therefore has an `entropy_rate` method, and {func}`~pyentrp.entropy_rate` only calls it.
`template_matching/` needs no knowledge of the classes in `measures/`, and a new match statistic needs no change to
`entropy_rate`.

**Named functions are shortcuts.** {func}`~pyentrp.sample_entropy` gives the same number as
`Measure(TemplateMatching(), entropy_rate)`, which `compositions.sample_entropy()` returns. A test compares the two
for every entry of `compositions/`. A few measures, such as {func}`~pyentrp.range_entropy`, have no reusable
statistic and are plain functions.

**What the underscore of `_common` means.** You need not read this package to understand the library. It holds input
checks, warnings, the arrays of batches and operations on windows of samples. Its two public names, {class}`~pyentrp.InsufficientDataError` and
{func}`~pyentrp.time_delay_embedding`, are also in `pyentrp`. Import them from there. The other packages are
open to import, and [Public names](../contributing.md#public-names) says which names are stable.

To add a part, follow the [checklists](../contributing.md#add-to-the-library).

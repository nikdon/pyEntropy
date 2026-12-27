# Contributing

Bug reports, fixes and new measures are welcome. Please open an [issue](https://github.com/nikdon/pyEntropy/issues) or a
pull request.

## Set up and check a change

```bash
poetry install --with docs
poetry run pre-commit install   # checks on every commit
```

CI runs the following checks:

```bash
poetry run ruff format --check . && poetry run ruff check . --no-fix
poetry run pyright
poetry run python -m unittest discover
poetry run sphinx-build -W -b doctest docs docs/_build/doctest
poetry run sphinx-build -W -b html docs docs/_build/html
```

The last two commands run the examples in the documentation and build the site. The start page is
`docs/_build/html/index.html`.

For a change that affects the speed, also run `poetry run python -m benchmarks.bench --sizes 1000 10000` before and
after the change. Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/), and commitizen
generates the changelog from them.

## Structure of the code

[Architecture](explanation/architecture.md) describes the packages, the parts and which package may import which. Read
it first.

## Public names

You may import any name without an underscore, from any package. How stable a name is depends on where it is listed:

- **Stable:** the names of `pyentrp` and of `pyentrp.compositions`, and the [building blocks](reference/functions.md#building-blocks). Renaming one
  breaks the code of users, so it needs a deprecation first. Choose such a name with care.
- **May change in a minor release:** every other name without an underscore, such as the kernels in the files of
  `measures/`. The changelog mentions the change. If many people need such a name, make it a building block.
- **May change at any time:** a name that starts with an underscore, and the content of `_common/`, apart from its two
  names that `pyentrp` exports.

## Rules for simple code

Code should be simple enough to understand, so that it is clear how and why it works.

1. Composition, not inheritance. No class of the library has a subclass (exceptions, protocols and enums
   aside). A parameter with a few named choices takes a `StrEnum`. Choose between its members with `match` and
   handle each one, so that pyright reports a forgotten member.
2. Prefer a function to a class, and the standard library to an own mechanism. There are no operators, decorators or
   registries to learn.
3. Settings are frozen dataclasses with keyword-only arguments, checked on construction. They compare by value and can
   be pickled.
4. The values of statistics are immutable, and their arrays are read-only. A value may have a `status`,
   a `StrEnum` whose `OK` member means usable.
5. `compute` raises `ValueError` for a kind of derived series that the settings cannot describe, and
   `InsufficientDataError` for a series with too little data. The procedures turn the second one into NaN.
6. A statistic with `fit` gets the validated series, in which integers stay exact. A plain function gets a writable
   copy in the dtype of the series it evaluates.
7. Only distributions with equal `outcome_space` can be pooled. `None` means unknown and cannot be pooled.
8. A named function, such as `permutation_entropy`, applies a functional to the value of its statistic in one line.
9. Python code never runs per sample, window or outcome. Keep validation out of inner numerical loops.

## Add to the library

Each checklist names the file, the exports, the entries in `tests/test_api_contract.py` and the pages.

- **Exports** always means two places: the import and `__all__` in the `__init__.py` of the package, and the import and
  `__all__` in `pyentrp/__init__.py`. A new file also gets a line in the docstring of its package.
- A new public name makes the tests fail until it is in `GROUPS`. **Required** marks the entries without which the tests
  fail. **Also add** marks entries that the tests do not ask for, but without which they do not check the new part.
- Every addition needs a docstring with the sections of the existing ones, annotations for every parameter and result,
  and tests of values that are derived by hand or published.

### A named measure

A named measure is the shortcut for one series. Write it as one functional of the value of its statistic. A measure
without a reusable statistic, such as {func}`~pyentrp.range_entropy`, is a plain function. The series is its first
parameter, and all other parameters are keyword-only. Check the input with the helpers in `_common/validation.py`, and
raise `InsufficientDataError` for a series that is too short, so that the multiscale functions return NaN for that
scale. The [worked example](#worked-example) shows the steps.

- **File:** `pyentrp/measures/<name>.py`, or the file of a closely related measure. The docstring has the paper and an
  example, which the unit tests run.
- **Exports:** `pyentrp/measures/__init__.py` and `pyentrp/__init__.py`.
- **Composition:** a measure with a statistic of its own gets a function of the same name in the file of its family
  in `pyentrp/compositions/`, with the same settings. A variant from the literature that needs no new code, such as Rényi permutation entropy,
  gets only that function. Add its name to `__all__` of the package and to [Functions and classes](reference/functions.md).
- **Required:** `OPTIONS`, with keyword values for a call. It puts the name in the group of named measures.
- **Required in special cases:** `REQUIRED` for a parameter without a default, and `NOT_ZERO_FOR_CONSTANT` if a constant
  series does not give 0.
- **Also add:** `NAMED_OPTIONS` for a parameter that takes one of a few names, and `COMPOSITIONS` if the measure has a
  statistic of its own.
- **Benchmarks:** a case in `benchmarks/cases.py`, and a comparison in `benchmarks/crosscheck.py` if another library
  implements the measure.
- **Pages:** a row in [Measures](reference/index.md), a name in [Functions and classes](reference/functions.md) and a
  section on the explanation page of its family. `README.md`, `docs/index.md` and the explanation pages state the number
  of measures.

### A statistic

- **File:** in `pyentrp/measures/`, with its named measure. A frozen dataclass with keyword-only settings that all have
  defaults and are checked on construction. Never store a lambda or a local function in it, because statistics are
  compared and pickled.
- **Code:** `fit` calibrates on the original series and returns `FittedStatistic(compute, min_length, pool)`. `compute`
  takes a `DerivedSeries`, converts the samples to floats if it needs them, and returns an immutable value with
  read-only arrays. Set `location_invariant=True` if adding a constant to the series leaves the value unchanged, and
  convert integers with `as_float_without_integer_offset`. Give a `pool` only if the values have a meaningful
  combination. A `Distribution` needs
  `outcome_space`, which names the definition of its outcomes, including fitted settings.
- **Exports:** `pyentrp/measures/__init__.py` and `pyentrp/__init__.py`.
- **Required:** `GROUPS`, under "statistics of a distribution" or "statistics of matches".
- **Also add:** `STATISTICS`, with settings other than the defaults, and `COMPOSITIONS`.
- **Pages:** [Functions and classes](reference/functions.md), and the column `measure=` in
  [Measures](reference/index.md).

A variant of an existing statistic is usually an argument of it, such as `weights=` of
{class}`~pyentrp.OrdinalPatterns`.

### A function of a distribution

- **File:** `pyentrp/distributions/information.py`. The distribution is the first argument, the options are
  keyword-only, and the result is a `float`. Users bind options with `functools.partial`, so nothing has to be
  registered.
- **Exports:** `pyentrp/distributions/__init__.py` and `pyentrp/__init__.py`.
- **Required:** `GROUPS`, under "functions of a distribution".
- **Also add:** the function and its options to `options` in
  `test_functions_of_a_distribution_return_a_float_and_take_options_by_keyword`.
- **Pages:** [Functions and classes](reference/functions.md).

### A probability estimator or a bias correction

- **File:** `pyentrp/distributions/estimators.py`. It takes a distribution. A probability estimator returns a
  `Distribution`. A bias correction of the entropy returns a `float`.
- **Exports:** `pyentrp/distributions/__init__.py` and `pyentrp/__init__.py`.
- **Required:** `GROUPS`, under "functions of a distribution". There is no separate group.
- **Pages:** [Functions and classes](reference/functions.md), and the table of
  [Correct for few observations](how-to/correct-for-few-observations.md).

### A pooling function

- **File:** `pyentrp/distributions/pooling.py`. It takes the list of values of a statistic and returns one value. A
  function that pools only the values of one statistic stays in the file of that measure and needs no export.
- **Exports:** `pyentrp/distributions/__init__.py` and `pyentrp/__init__.py`.
- **Required:** `GROUPS`, under "pooling".
- **Pages:** [Functions and classes](reference/functions.md), and [Pooling is a function of a
  list](explanation/composition.md#pooling-is-a-function-of-a-list) if it combines in a new way.

### A match statistic

- **File:** in `pyentrp/measures/`. The statistic, and an immutable class for its value with an `entropy_rate` method
  that returns nats. {func}`~pyentrp.entropy_rate` calls that method and does not change. Calibrate the statistic with
  `fit_matching` of `template_matching/tolerance.py`, and count with `count_matches` or `count_matches_per_template` of
  `template_matching/search.py`.
- **Exports:** `pyentrp/measures/__init__.py` and `pyentrp/__init__.py`.
- **Required:** `GROUPS`, the class of the value under "values of the statistics" and the statistic under "statistics of
  matches".
- **Also add:** `STATISTICS` and `COMPOSITIONS`.
- **Pages:** [Functions and classes](reference/functions.md), [Template matching](explanation/template-matching.md), and
  the list of formulas in the docstring of `entropy_rate`.

### A way to derive series, or a procedure

- **Files:** a new way to derive series is a grid in `pyentrp/scales/decomposition.py`, which lists the derived series
  behind each result. A procedure in `pyentrp/scales/procedures.py` passes a grid, and a function that computes one
  result, to `_traverse`. It names no measure. A new `kind` of derived series is added to `Kind` in `measure.py`; check
  what each statistic does with it.
- **Exports:** `pyentrp/scales/__init__.py` and `pyentrp/__init__.py`.
- **Required:** `GROUPS`, under "procedures". The tests then check that all parameters but the series are keyword-only.
- **Also add:** the procedure to the loop in `test_unknown_named_option` if it takes `coarse_graining`.
- **Pages:** [Multiscale functions](reference/multiscale.md), [Functions and classes](reference/functions.md) and
  [Multiscale analysis](explanation/multiscale.md).

## Worked example

**Direction entropy is a teaching example. It is not in the library.** It is the Shannon entropy of the patterns of
rises and falls. Each step of a series is a rise or not, and a pattern is `length` consecutive steps.

### 1. The file

`pyentrp/measures/direction.py` holds the statistic and the named measure. The value of the statistic is a
{class}`~pyentrp.Distribution`, so no new class is needed for it, and pooling comes from the library.

```{testcode}
"""Direction entropy, the entropy of the patterns of rises and falls.

`DirectionPatterns` is the statistic and `direction_entropy` the measure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import SupportsIndex

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import window_length
from pyentrp._common.validation import Series, check_integer, settle
from pyentrp.distributions.distribution import Distribution  # noqa: TC001 - runtime annotation
from pyentrp.distributions.information import shannon
from pyentrp.distributions.patterns import pattern_distribution, window_codes
from pyentrp.distributions.pooling import mean_distribution
from pyentrp.measure import DerivedSeries, FittedStatistic, compute_statistic


@dataclass(frozen=True, slots=True, init=False)
class DirectionPatterns:
    """The distribution of the patterns of `length` consecutive steps, each a rise or not a rise.

    Attributes
    ----------
    length : int, default=3
        Number of steps in a pattern (1 <= length <= 20).

    """

    length: int

    def __init__(self, *, length: SupportsIndex = 3) -> None:
        """Check and store the settings, described under Attributes."""
        settle(self, length=check_integer("length", length, 1, 20))

    def fit(self, original: Series) -> FittedStatistic[Distribution]:
        """Return the fitted statistic. There is nothing to calibrate."""
        # a pattern of `length` steps needs one more sample
        return FittedStatistic(self._compute, window_length(self.length, 1) + 1, mean_distribution)

    def _compute(self, derived: DerivedSeries) -> Distribution:
        x = derived.series
        rises = (x[1:] > x[:-1]).astype(np.int64)
        codes = window_codes(rises, 2, self.length, 1)
        return pattern_distribution(codes, None, 2**self.length, ("direction", self.length))


def direction_entropy(time_series: ArrayLike, *, length: SupportsIndex = 3, normalize: bool = False) -> float:
    """Calculate the entropy of the patterns of rises and falls.

    Parameters
    ----------
    time_series : array_like
        1D series of finite values.
    length : int, default=3
        Number of steps in a pattern (1 <= length <= 20).
    normalize : bool, default=False
        If True, divide by `length`, the largest entropy.

    Returns
    -------
    float
        The entropy in bits, or between 0 and 1 if normalized.

    Raises
    ------
    TypeError
        If length is not an integer.
    ValueError
        If length or the series is invalid, or the series has fewer than length + 1 samples.

    Examples
    --------
    >>> round(direction_entropy([1, 2, 1, 2, 1, 2], length=1), 3)
    0.971

    """
    return shannon(compute_statistic(time_series, DirectionPatterns(length=length)), normalize=normalize)
```

A file in the library imports each name from the module that defines it, such as `pyentrp.distributions.patterns`, not
from `pyentrp`. It does not import another file of `measures/`. An import that is used only in annotations needs the
`noqa` comment that the existing files use.

### 2. Try it

```{testcode}
import numpy as np
import pyentrp as pe

y = [1, 2, 1, 2, 1, 2, 3, 4]
print(pe.compute_statistic(y, DirectionPatterns(length=2)).counts.tolist())
print(round(direction_entropy(y, length=2), 4), direction_entropy(np.ones(10)))

noise = np.random.default_rng(42).standard_normal(1000)
measure = pe.Measure(DirectionPatterns(), pe.shannon)
print(pe.multiscale(noise, measure=measure, scales=[1, 2, 4]).round(3))
```

```{testoutput}
[0, 2, 2, 2]
1.585 0.0
[2.831 2.826 2.832]
```

### 3. The exports

In `pyentrp/measures/__init__.py`, add a line to the docstring, the import, and both names to `__all__`:

```python
# in the docstring
# - ``direction.py``: the patterns of rises and falls.

from .direction import DirectionPatterns, direction_entropy

# in __all__: "DirectionPatterns", "direction_entropy"
```

In `pyentrp/__init__.py`, add both names to the import from `.measures` and to `__all__`.

### 4. The test entries

In `tests/test_api_contract.py`, add these lines. The first two are required:

```python
# in OPTIONS
"direction_entropy": {"length": 2},
# in GROUPS["statistics of a distribution"]
"DirectionPatterns",
# in STATISTICS
pe.DirectionPatterns(length=2),
# in COMPOSITIONS
"direction_entropy": (pe.DirectionPatterns(length=2), pe.shannon),
```

The tests of the values go into a new file, `tests/test_direction_entropy.py`:

```python
import unittest

import pyentrp as pe


class TestDirectionEntropy(unittest.TestCase):
    def test_value_by_hand(self):
        """Three patterns of two steps occur twice each."""
        self.assertAlmostEqual(pe.direction_entropy([1, 2, 1, 2, 1, 2, 3, 4], length=2), 1.584962500721156)
```

### 5. The pages

In [Functions and classes](reference/functions.md), add `DirectionPatterns` and `direction_entropy` under `measures/`.
In [Measures](reference/index.md), add a row to the table of its family:

```markdown
| Direction entropy | {func}`~pyentrp.direction_entropy` | bits, or 0-1 | `Measure(DirectionPatterns(), shannon)` (all) | paper |
```

Then add a section to the explanation page of the family, here [Symbol sequences](explanation/symbols.md).

[Use your own function](how-to/use-your-own-function.md) shows the same tools from the side of a user, who needs no
change to the package.

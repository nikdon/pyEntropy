# pyentrp

pyentrp is a Python package of twenty entropy and complexity measures for time series. Most measures quantify how
regular or irregular a series is. A measure is composed of a statistic, which is a function of a series, and a
functional of its value, and you can replace either part with your own. Four functions apply measures at several time
scales. NumPy is the only runtime dependency.

```bash
pip install pyentrp
```

```{testcode}
import numpy as np
import pyentrp as pe

rng = np.random.default_rng(42)
noise = rng.standard_normal(1000)
sine = np.sin(2 * np.pi * np.arange(1000) / 50)

print(f"noise: {pe.sample_entropy(noise):.2f}")
print(f"sine:  {pe.sample_entropy(sine):.2f}")
```

```{testoutput}
noise: 2.20
sine:  0.25
```

Sample entropy is low for a signal that repeats itself and high for a signal whose next sample is hard to predict.

## Contents

- **Tutorial:** [Your first entropy analysis](tutorial.md) takes about 15 minutes.
- **How-to guides:** [Choose a measure](how-to/choose-a-measure.md) and [Choose the
  parameters](how-to/choose-parameters.md) are the starting points for your own data.
- **Explanation:** [What entropy measures quantify](explanation/index.md) relates the twenty measures to each other,
  [Composition](explanation/composition.md) explains how measures are built, and
  [Architecture](explanation/architecture.md) how the code is organized.
- **Reference:** [Measures](reference/index.md) lists every measure with its unit and its paper.
- **Migration:** [Migrate from 2.x](how-to/migrate-from-2.md). `from pyentrp import entropy` still works and is
  deprecated.

## Cite

If pyentrp contributes to your research, please cite it with [DOI
10.5281/zenodo.17727789](https://doi.org/10.5281/zenodo.17727789). Please also cite the paper of each measure that you
use. The [reference](reference/index.md) links every paper.

```{toctree}
:hidden:
:caption: Tutorial

tutorial
```

```{toctree}
:hidden:
:caption: How-to guides

how-to/choose-a-measure
how-to/choose-parameters
how-to/handle-missing-values
how-to/build-features
how-to/compose-a-measure
how-to/use-your-own-function
how-to/correct-for-few-observations
how-to/migrate-from-2
```

```{toctree}
:hidden:
:caption: Explanation

explanation/index
explanation/composition
explanation/architecture
explanation/template-matching
explanation/ordinal-patterns
explanation/symbols
explanation/frequencies
explanation/multiscale
```

```{toctree}
:hidden:
:caption: Reference

reference/index
reference/functions
reference/multiscale
reference/conventions
reference/agreement
reference/performance
```

```{toctree}
:hidden:
:caption: Project

contributing
Changelog <https://github.com/nikdon/pyEntropy/blob/master/CHANGELOG.md>
```

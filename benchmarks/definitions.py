"""Compute sample and fuzzy entropy of the same series with four libraries (the fuzzy entropy values in paper/paper.md).

Requires the libraries of the comparison:

    pip install EntropyHub neurokit2 antropy
    python -m benchmarks.definitions
"""

import contextlib
import io

import antropy
import EntropyHub as EH
import neurokit2 as nk
import numpy as np

import pyentrp as pe

SEEDS, N, M, R = 20, 1000, 2, 0.2


def entropyhub(function, x, r):
    """Return the entropy for embedding dimension M, without the messages that EntropyHub prints."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(x, m=M, r=r)[0][-1]


METHODS = {
    "sample entropy": {
        "pyEntropy": lambda x: pe.sample_entropy(x, m=M, tolerance=R),
        "EntropyHub": lambda x: entropyhub(EH.SampEn, x, R),
        "NeuroKit2": lambda x: nk.entropy_sample(x, dimension=M, tolerance=R)[0],
        "AntroPy": lambda x: antropy.sample_entropy(x, order=M, tolerance=R),
    },
    "fuzzy entropy": {
        "pyEntropy": lambda x: pe.fuzzy_entropy(x, m=M, tolerance=R),
        "EntropyHub": lambda x: entropyhub(EH.FuzzEn, x, (R, 2)),
        "NeuroKit2": lambda x: nk.entropy_fuzzy(x, dimension=M, tolerance=R)[0],
        "pyEntropy, definition of EntropyHub": lambda x: pe.fuzzy_entropy(x, m=M, tolerance=R**0.5),
        "pyEntropy, definition of NeuroKit2": lambda x: pe.fuzzy_entropy(x, m=M, tolerance=R, exponent=1),
    },
}


def main():
    """Print the mean over white-noise series with mean 0 and standard deviation 1."""
    noise = [np.random.default_rng(seed).standard_normal(N) for seed in range(SEEDS)]
    series = [(x - x.mean()) / x.std() for x in noise]
    for measure, libraries in METHODS.items():
        for library, compute in libraries.items():
            print(f"{measure:15s} {library:36s} {np.mean([compute(x) for x in series]):.3f}")


if __name__ == "__main__":
    main()

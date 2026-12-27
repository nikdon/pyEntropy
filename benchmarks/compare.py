"""Time the same measures in pyentrp and in other libraries, and print their values.

Requires the libraries of the comparison. Run on one thread:

    pip install EntropyHub neurokit2 antropy ordpy
    OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python -m benchmarks.compare

The fuzzy entropy of each library has its own definition, so only the times are comparable.
"""

import contextlib
import io
import time

import antropy
import EntropyHub as EH
import neurokit2 as nk
import numpy as np
import ordpy

import pyentrp as pe

LENGTHS = 1_000, 10_000
BUDGET, REPEATS = 3.0, 15


def signals(n):
    """Return white noise, a random walk and a noisy sine."""
    rng = np.random.default_rng(0)
    return {
        "white noise": rng.standard_normal(n),
        "random walk": np.cumsum(rng.standard_normal(n)),
        "noisy sine": np.sin(np.arange(n) / 20) + 0.05 * rng.standard_normal(n),
    }


def cases(x):
    """Return the calls to compare: measure, then library."""
    r = 0.2 * x.std()
    return {
        "permutation entropy": {
            "pyentrp": lambda: pe.permutation_entropy(x, order=3, normalize=True),
            "AntroPy": lambda: antropy.perm_entropy(x, order=3, normalize=True),
            "NeuroKit2": lambda: nk.entropy_permutation(x, dimension=3, weighted=False, corrected=True)[0],
            "EntropyHub": lambda: EH.PermEn(x, m=3, Norm=False)[0][-1],
            "ordpy": lambda: ordpy.permutation_entropy(x, dx=3),
        },
        "sample entropy": {
            "pyentrp": lambda: pe.sample_entropy(x, m=2, tolerance=r),
            "AntroPy": lambda: antropy.sample_entropy(x, order=2, tolerance=r),
            "NeuroKit2": lambda: nk.entropy_sample(x, dimension=2, tolerance=r)[0],
            "EntropyHub": lambda: EH.SampEn(x, m=2, r=r)[0][-1],
        },
        "fuzzy entropy": {
            "pyentrp": lambda: pe.fuzzy_entropy(x, m=2, tolerance=r),
            "NeuroKit2": lambda: nk.entropy_fuzzy(x, dimension=2, tolerance=r)[0],
            "EntropyHub": lambda: EH.FuzzEn(x, m=2, r=(r, 2))[0][-1],
        },
    }


def best_time(call):
    """Return the shortest of several runs, in seconds, and the value."""
    times, start = [], time.perf_counter()
    while not times or (time.perf_counter() - start < BUDGET and len(times) < REPEATS):
        before = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            value = call()
        times.append(time.perf_counter() - before)
    return min(times), float(value)


def main():
    """Print one line per length, signal, measure and library."""
    # compile the functions of AntroPy before timing them
    warmup = np.random.default_rng(1).standard_normal(200)
    antropy.sample_entropy(warmup)
    antropy.perm_entropy(warmup)
    for n in LENGTHS:
        for signal, x in signals(n).items():
            for measure, libraries in cases(x).items():
                for library, call in libraries.items():
                    seconds, value = best_time(call)
                    print(f"{n:6d} {signal:12} {measure:20} {library:11} {seconds * 1000:9.2f} ms  {value:.4f}")


if __name__ == "__main__":
    main()

"""Sample entropy of white noise and of 1/f noise at scales 1 to 20."""

import matplotlib.pyplot as plt
import numpy as np

import pyentrp as pe

n, scale, seeds = 10_000, 20, 10


def pink(rng):
    """1/f noise: random phases, and a power that falls as 1 / frequency."""
    freq = np.fft.rfftfreq(n)
    amplitude = np.zeros_like(freq)
    amplitude[1:] = freq[1:] ** -0.5
    return np.fft.irfft(amplitude * np.exp(2j * np.pi * rng.random(len(freq))), n=n)


series = {"white noise": lambda rng: rng.standard_normal(n), "1/f noise": pink}
sample_entropy = pe.Measure(pe.TemplateMatching(m=2), pe.entropy_rate)
_, ax = plt.subplots()
for color, (name, make) in zip(("C0", "C1"), series.items(), strict=True):
    curves = [
        pe.multiscale(make(np.random.default_rng(seed)), measure=sample_entropy, scales=range(1, scale + 1))
        for seed in range(seeds)
    ]
    ax.plot(range(1, scale + 1), np.mean(curves, axis=0), color=color, marker="o", markersize=4, label=name)
ax.set(xlabel="scale", ylabel="sample entropy", xticks=[1, 5, 10, 15, 20])
ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))

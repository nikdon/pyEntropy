"""The five windows of three samples of the series 4, 7, 9, 10, 6, 11, 3, grouped by ordinal pattern."""

import matplotlib.pyplot as plt
import numpy as np

x = np.array([4, 7, 9, 10, 6, 11, 3])
names = ("low", "mid", "high")
# windows with the same shape share a color
shape_color = {(0, 1, 2): "C0", (1, 2, 0): "C1", (1, 0, 2): "C2"}

_, axes = plt.subplots(1, 5, sharey=True)
for i, ax in enumerate(axes):
    window = x[i : i + 3]
    ranks = tuple(int(r) for r in np.argsort(np.argsort(window)))
    ax.plot(window, color=shape_color[ranks], marker="o", markersize=8)
    ax.set(title=f"{window[0]}, {window[1]}, {window[2]}", xlim=(-0.4, 2.4), xticks=[], ylim=(2, 12))
    ax.set_xlabel("\n".join((", ".join(names[r] for r in ranks), "ranks " + " ".join(str(r) for r in ranks))))
axes[0].set_ylabel("value")

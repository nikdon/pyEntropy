"""The hand-worked example of sample entropy: templates that match the first one."""

import matplotlib.pyplot as plt
import numpy as np

x = np.array([1, 2, 3, 1, 2, 4, 1, 2, 3, 1])

_, ax = plt.subplots()
ax.plot(x, color="#bbbbbb", marker="o", markersize=5, linewidth=1)
for start in (0, 3, 6):
    label = "template (1, 2)" if start == 0 else None
    ax.plot([start, start + 1], x[start : start + 2], color="C0", marker="o", markersize=9, label=label)
ax.plot([2, 8], x[[2, 8]], "o", color="C2", markersize=9, label="next sample is 3")
ax.plot([5], x[[5]], "o", color="C1", markersize=9, label="next sample is 4")
ax.set(xlabel="sample", ylabel="value", xticks=range(len(x)), yticks=[1, 2, 3, 4], ylim=(0.6, 4.4))
ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))

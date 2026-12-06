"""Figure: one worked example (October 2024 gasoline CPI): samples, pooled forecast, widened band."""
import json

import matplotlib.pyplot as plt
import numpy as np

from style import BASELINE, DATA, GOOD, INK, METHOD, METHOD_LIGHT, MUTED, save, setup

d = json.loads((DATA / "example_gasoline.json").read_text())
size = setup(rel_width=1.0, height_to_width_ratio=0.19)
fig, ax = plt.subplots(figsize=size)
rng = np.random.default_rng(0)
s = np.array(d["samples"])
ax.scatter(s, 2 + rng.uniform(-0.12, 0.12, len(s)), s=9, color=METHOD_LIGHT, edgecolor=METHOD, lw=0.4, zorder=3)
p = d["pooled"]
ax.plot([p["lo"], p["hi"]], [1, 1], color=METHOD, lw=2.2, solid_capstyle="butt")
ax.plot(p["point"], 1, "o", color="white", mec=METHOD, ms=4.5, mew=1.2, zorder=4)
f = d["final"]
ax.plot([f["lo"], f["hi"]], [0, 0], color=METHOD, lw=2.2, alpha=0.45, solid_capstyle="butt")
ax.plot(f["point"], 0, "o", color="white", mec=METHOD, ms=4.5, mew=1.2, zorder=4)
ax.axvline(d["naive"], color=BASELINE, lw=0.8, ls=(0, (2, 2)))
ax.text(d["naive"] - 0.25, 2.75, "naive (last print) $-4.10$", color=BASELINE, ha="right", va="center", fontsize=6.5)
ax.axvline(d["outcome"], color=GOOD, lw=0.9)
ax.text(d["outcome"] + 0.25, 2.75, "outcome (first print) $-0.87$", color=GOOD, ha="left", va="center", fontsize=6.5)
ax.set_yticks([2, 1, 0], [f"{len(s)} model samples", "pooled: median, 90% band", r"band widened $2.3\times$"], fontsize=7)
ax.set_ylim(-0.5, 3.3)
ax.set_xlim(-11, 8)
ax.set_xlabel("October 2024 gasoline CPI, month-over-month change (%)", fontsize=7)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
save(fig, "example_gasoline")

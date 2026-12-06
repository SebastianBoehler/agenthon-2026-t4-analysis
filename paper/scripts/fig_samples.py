"""Figure: how the number of pooled samples per entity changes interval score and point error."""
import json
import statistics as st

import matplotlib.pyplot as plt

from style import DATA, INK, METHOD, METHOD_LIGHT, MUTED, save, setup

d = json.loads((DATA / "practice.json").read_text())["k_curve"]
ks = list(range(1, 10))
size = setup(rel_width=0.42, height_to_width_ratio=0.78)
fig, ax = plt.subplots(figsize=size)
for metric, color, label in (("is_rel", METHOD, "interval score"), ("mae_rel", MUTED, "point error (MAE)")):
    per_unit = [[d[u][str(k)][metric] for k in ks] for u in d if d[u][str(1)][metric] is not None]
    mean = [st.mean(v[i] for v in per_unit) for i in range(len(ks))]
    for v in per_unit:
        ax.plot(ks, v, color=color, lw=0.4, alpha=0.25)
    ax.plot(ks, mean, color=color, lw=1.6, marker="o", ms=2.5)
    if metric == "is_rel":
        ax.text(1.35, mean[0] + 0.03, label, color=color, fontsize=6.5, ha="left", va="bottom")
    else:
        ax.text(4.0, 1.13, label, color=color, fontsize=6.5, ha="left", va="bottom")
ax.axhline(1.0, color=INK, lw=0.5, ls=(0, (2, 2)))
ax.set_xticks(ks)
ax.set_xlim(0.7, 9.3)
ax.set_ylim(0.9, 2.0)
ax.set_xlabel("Samples pooled per entity", fontsize=7)
ax.set_ylabel("Relative to 9 samples", fontsize=7)
ax.spines["bottom"].set_bounds(1, 9)
save(fig, "samples")

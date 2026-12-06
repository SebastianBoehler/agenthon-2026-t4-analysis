"""Figure: official per-unit Development scores of the submitted agent (0.5 = naive rule)."""
import json

import matplotlib.pyplot as plt

from style import BASELINE, DATA, INK, METHOD, MUTED, UNIT_NAMES, save, setup

d = json.loads((DATA / "official.json").read_text())
items = sorted(d["dev_units"].items(), key=lambda kv: kv[1])
size = setup(rel_width=0.5, height_to_width_ratio=0.95)
fig, ax = plt.subplots(figsize=size)
ys = range(len(items))
for y, (unit, s) in zip(ys, items):
    ax.plot([0.5, s], [y, y], color=METHOD if s >= 0.5 else BASELINE, lw=1.2, solid_capstyle="round")
    ax.plot(s, y, "o", ms=3.5, color=METHOD if s >= 0.5 else BASELINE)
    ax.text(s + 0.012, y, f"{s:.2f}", va="center", ha="left", fontsize=6.5, color=INK)
ax.axvline(0.5, color=MUTED, lw=0.6, ls=(0, (2, 2)))
ax.text(0.497, len(items) - 0.35, "naive rule", ha="right", va="center", fontsize=6.5, color=MUTED)
ax.set_yticks(list(ys), [UNIT_NAMES[u] for u, _ in items], fontsize=7)
ax.set_xlim(0.40, 0.93)
ax.set_ylim(-0.6, len(items) - 0.1)
ax.set_xlabel("Official unit score", fontsize=7)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
save(fig, "dev_scores")

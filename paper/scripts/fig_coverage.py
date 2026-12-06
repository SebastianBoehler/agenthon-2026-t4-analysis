"""Figure: coverage of the nominal 90% interval per unit, before and after widening by 2.3."""
import json

import matplotlib.pyplot as plt

from style import BASELINE, DATA, INK, METHOD, MUTED, UNIT_NAMES, save, setup

d = json.loads((DATA / "practice.json").read_text())
rows = [(u, v["calib"]) for u, v in d["units"].items() if "calib" in v]
rows.sort(key=lambda r: r[1]["cov_raw"])
size = setup(rel_width=1.0, height_to_width_ratio=0.24)
fig, ax = plt.subplots(figsize=size)
for y, (u, c) in enumerate(rows):
    r, w = c["cov_raw"], c["cov_wide"]
    if abs(w - r) > 0.01:
        ax.annotate("", xy=(w, y), xytext=(r, y), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=METHOD, lw=1.1, mutation_scale=7,
                                    shrinkA=3.5, shrinkB=3.5))
    else:
        ax.text(r + 0.03, y, "unchanged", va="center", ha="left", fontsize=6, color=MUTED)
    ax.plot(r, y, "o", ms=4.2, color=BASELINE, mfc="white", mew=1.2, zorder=3)
    ax.plot(w, y, "o", ms=4.2, color=METHOD, zorder=4)
    ax.text(1.035, y, f"n={c['n']}", va="center", ha="left", fontsize=6, color=MUTED)
ax.axvline(0.9, color=INK, lw=0.6, ls=(0, (2, 2)))
ax.text(0.895, len(rows) - 0.6, "nominal 90%", ha="right", va="bottom", fontsize=6.5, color=INK)
ax.set_yticks(range(len(rows)), [UNIT_NAMES[u] for u, _ in rows], fontsize=7)
ax.set_xlim(-0.03, 1.12)
ax.set_xticks([0, 0.25, 0.5, 0.75, 0.9, 1.0], ["0", "0.25", "0.5", "0.75", "0.9", "1"])
ax.set_ylim(-0.6, len(rows) - 0.1)
ax.set_xlabel("Share of outcomes inside the 90% interval", fontsize=7)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
h1, = ax.plot([], [], "o", ms=4.2, color=BASELINE, mfc="white", mew=1.2, ls="none")
h2, = ax.plot([], [], "o", ms=4.2, color=METHOD, ls="none")
ax.legend([h1, h2], ["before widening", r"widened $2.3\times$"], loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=6.5,
          handletextpad=0.3, borderaxespad=0.2)
save(fig, "coverage")

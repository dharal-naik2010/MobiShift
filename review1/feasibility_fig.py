import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
HERE = Path(__file__).parent
res = np.load(HERE.parent / "sim" / "prototype_results.npy", allow_pickle=True).item()
SPEEDS = [3, 30, 60, 120]
CONFIGS = [(1.0, 0.04), (2.0, 0.16), (3.0, 0.32), (4.0, 0.64)]
# ordinal configs -> one hue, light (aggressive) to dark (conservative)
cols = ["#8CC9C1", "#4FA79D", "#2A7F78", "#16484A"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E6E6E6", "axes.edgecolor": "#555", "savefig.dpi": 220})
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
x = np.arange(len(SPEEDS))
for (h, t), c in zip(CONFIGS, cols):
    lab = f"Hys {h:.0f} dB, TTT {int(t*1000)} ms"
    a.plot(x, [res[(v, h, t)][1] for v in SPEEDS], "-o", color=c, lw=2, ms=6, label=lab)
    b.plot(x, [100 * res[(v, h, t)][2] for v in SPEEDS], "-o", color=c, lw=2, ms=6, label=lab)
for ax, ttl, yl in ((a, "(a) Radio link failures", "RLF per UE-minute"),
                    (b, "(b) Ping-pong handovers", "Ping-pong (% of HOs)")):
    ax.set_xticks(x, [f"{v} km/h" for v in SPEEDS])
    ax.set_title(ttl, fontweight="bold", loc="left")
    ax.set_ylabel(yl)
    ax.set_xlabel("UE speed")
a.set_ylim(0, None); b.set_ylim(0, None)
h, l = a.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=3)
fig.savefig(HERE / "figures" / "feasibility.png", facecolor="white")

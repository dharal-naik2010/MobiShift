"""Figures for the MobiShift Review 1 deck (plain matplotlib style).

Run: python3 review1/figures.py  -> writes PNGs into review1/figures/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

INK = "#1D3438"
TEAL = "#2A7F78"
TEAL_TINT = "#DCEBE8"
ORANGE = "#D9692B"
ORANGE_TINT = "#F8E4D6"
GREY = "#6B7B7D"
RED = "#B33A3A"

plt.rcParams.update({
    "font.size": 11,
    "axes.edgecolor": "#444444",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E3E3E3",
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "savefig.dpi": 220,
    "savefig.facecolor": "white",
})


def box(ax, x, y, w, h, fc, ec=INK, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw))


def arrow(ax, p, q, color=INK, lw=1.5, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=color,
                                 lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- problem: late HO vs ping-pong
def fig_problem():
    rng = np.random.default_rng(3)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.8))

    # (a) fast user: serving cell collapses before TTT ends.  Lines are labelled
    # directly so nothing sits on top of the shaded TTT band.
    t = np.linspace(0, 4, 300)
    s = -80 - 9 * t ** 1.25
    n = -105 + 6 * t
    te, ttt = 1.55, 1.6
    a.axvspan(te, te + ttt, color=ORANGE_TINT, lw=0)
    a.annotate("", xy=(te, -75), xytext=(te + ttt, -75),
               arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1))
    a.text(te + ttt / 2, -74.2, "TTT: still waiting", ha="center", va="bottom", fontsize=9.5)
    a.plot(t, s, color=TEAL, lw=2.2)
    a.plot(t, n, color=ORANGE, lw=2.2)
    a.axhline(-112, color=RED, lw=1.3, ls="--")
    a.text(0.02, -111.2, "Link-failure level", color=RED, fontsize=9.5, va="bottom")
    a.text(0.08, -78.3, "Serving cell", color=TEAL, fontsize=10, fontweight="bold", va="bottom")
    a.text(3.95, -79.3, "Neighbour cell", color=ORANGE, fontsize=10, fontweight="bold",
           ha="right", va="bottom")
    t_rlf = ((112 - 80) / 9) ** (1 / 1.25)
    a.plot(t_rlf, -112, "o", ms=8, color=RED, zorder=5)
    a.annotate("Link lost before\nhandover completes", xy=(t_rlf, -112), xytext=(0.85, -121),
               fontsize=9.5, color=RED, ha="center", va="center",
               arrowprops=dict(arrowstyle="->", color=RED, shrinkB=5))
    a.set_title("(a) Fast user (120 km/h): late handover")
    a.set_xlabel("Time (s)")
    a.set_ylabel("RSRP (dBm)")
    a.set_xlim(0, 4)
    a.set_ylim(-128, -70)

    # (b) slow user at cell edge: shadowing makes the two cells cross repeatedly
    t2 = np.linspace(0, 10, 500)
    s2 = -95 - 0.5 * t2 + 2.6 * np.sin(1.7 * t2) + rng.normal(0, 0.35, t2.size)
    n2 = -99 + 0.45 * t2 + 2.4 * np.sin(1.7 * t2 + 2.6) + rng.normal(0, 0.35, t2.size)
    b.plot(t2, s2, color=TEAL, lw=2.0, label="Cell A")
    b.plot(t2, n2, color=ORANGE, lw=2.0, label="Cell B")
    for x, lab in ((2.6, "A→B"), (4.6, "B→A"), (6.3, "A→B"), (8.3, "B→A")):
        b.axvline(x, color=GREY, lw=1.0, ls=":")
        b.text(x, -88.6, lab, ha="center", fontsize=9.5, fontweight="bold", color=INK,
               bbox=dict(fc="white", ec="none", pad=1))
    b.text(9.9, -108.9, "Ping-pong: 4 handovers in 10 s", ha="right", fontsize=10, color=RED,
           bbox=dict(fc="white", ec="none", pad=1))
    b.set_title("(b) Slow user at cell edge (3 km/h)")
    b.set_xlabel("Time (s)")
    b.set_xlim(0, 10)
    b.set_ylim(-110, -88)
    b.set_yticks(range(-110, -87, 5))
    b.legend(loc="lower left", fontsize=9.5)

    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / "problem.png")
    plt.close(fig)


# ---------------------------------------------------------------- A3 event
def fig_a3():
    t = np.linspace(0, 10, 400)
    serving = -75 - 2.2 * t
    neigh = -100 + 2.0 * t
    hys = 3
    t_enter = (25 + hys) / 4.2
    ttt = 1.6
    t_ho = t_enter + ttt

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    # TTT band and its dimension arrow (labelled in place, not in the legend)
    ax.axvspan(t_enter, t_ho, color=ORANGE_TINT, lw=0)
    ax.annotate("", xy=(t_enter, -107), xytext=(t_ho, -107),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1))
    ax.text((t_enter + t_ho) / 2, -106.3, "TTT", ha="center", va="bottom", fontsize=10,
            fontweight="bold")
    ax.axvline(t_ho, color=INK, lw=1.4)

    ax.plot(t, serving, color=TEAL, lw=2.2, label="Serving cell")
    ax.plot(t, neigh, color=ORANGE, lw=2.2, label="Neighbour cell")
    ax.plot(t, serving + hys, color=GREY, lw=1.2, ls="--", label="Serving + Hys")

    # Hys shown as the gap between serving and serving + Hys
    th = 1.2
    ax.annotate("", xy=(th, -75 - 2.2 * th), xytext=(th, -75 - 2.2 * th + hys),
                arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.1, shrinkA=0, shrinkB=0))
    ax.text(th + 0.1, -75 - 2.2 * th + hys + 1.7, "Hys", va="center", fontsize=9.5, color=GREY)

    # step 1: entering condition
    y_enter = -100 + 2.0 * t_enter
    ax.plot(t_enter, y_enter, "o", color=INK, ms=6, zorder=5)
    ax.annotate("1. Neighbour > serving + Hys:\n    A3 condition met", xy=(t_enter, y_enter),
                xytext=(0.3, -105), fontsize=9.5, va="center",
                arrowprops=dict(arrowstyle="->", color=INK, shrinkB=4,
                                connectionstyle="arc3,rad=0.25"))
    # step 2: handover after TTT
    ax.text(t_ho - 0.12, -66.2, "2. Still true after TTT: handover triggered", fontsize=9.5,
            ha="right", va="center")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RSRP (dBm)")
    ax.set_xlim(0, 10)
    ax.set_ylim(-110, -63)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9.5,
              handlelength=1.8, columnspacing=1.4)
    fig.tight_layout()
    fig.savefig(OUT / "a3_event.png")
    plt.close(fig)


# ---------------------------------------------------------------- architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0.2, 4.75)
    ax.axis("off")

    w, h, y0 = 2.5, 2.45, 1.55
    xs = [0.05, 2.92, 5.79, 8.66]
    layers = [
        ("1. Network & Mobility", "white", INK,
         ["7–19 hexagonal cells", "3GPP macro path loss", "Correlated shadowing",
          "3 mobility models", "A3 baseline handover"]),
        ("2. Data", "white", INK,
         ["RSRP & SINR, 4 cells", "Speed, heading, ΔRSRP", "Time in current cell",
          "2 s sliding windows", "Label: HO in next 1 s"]),
        ("3. Intelligence", TEAL_TINT, TEAL,
         ["LR → RF/XGB → GRU", "Out 1: HO in next 1 s?", "Out 2: target cell",
          "Confidence score", "Speed class"]),
        ("4. Decision", ORANGE_TINT, ORANGE,
         ["Per-user Hys & TTT", "Early HO preparation", "Ping-pong guard",
          "A3 fallback if unsure"]),
    ]
    for x, (title, fc, ec, lines) in zip(xs, layers):
        box(ax, x, y0, w, h, fc, ec=ec, lw=1.8)
        ax.text(x + w / 2, y0 + h - 0.12, title, ha="center", va="top", fontsize=10.5,
                fontweight="bold", color=INK)
        ax.text(x + 0.15, y0 + h - 0.55, "\n".join("• " + s for s in lines), ha="left",
                va="top", fontsize=9.8, color=INK, linespacing=1.55)

    # forward flow
    for x in xs[:3]:
        arrow(ax, (x + w + 0.04, y0 + h / 2), (x + w + 0.33, y0 + h / 2))

    # control loop back to the network
    yb = 0.95
    x4c, x1c = xs[3] + w / 2, xs[0] + w / 2
    ax.plot([x4c, x4c, x1c + 0.25], [y0, yb, yb], color=INK, lw=1.5)
    arrow(ax, (x1c + 0.25, yb), (x1c + 0.25, y0 - 0.02))
    ax.text((x1c + x4c) / 2, yb - 0.08, "Handover command + per-user Hys / TTT",
            ha="center", va="top", fontsize=10, color=INK)
    # KPI feedback (dashed)
    yk = 0.35
    ax.plot([x1c - 0.25, x1c - 0.25, x4c + 0.25], [y0, yk, yk], color=GREY, lw=1.3, ls="--")
    arrow(ax, (x4c + 0.25, yk), (x4c + 0.25, y0 - 0.02), color=GREY, lw=1.3, ls="--")
    ax.text((x1c + x4c) / 2, yk + 0.06, "KPI feedback (RLF, ping-pong, HO rate)",
            ha="center", va="bottom", fontsize=9.5, color=GREY)

    # bracket marking the MobiShift contribution
    yt = y0 + h + 0.2
    ax.plot([xs[2], xs[2], xs[3] + w, xs[3] + w], [yt - 0.08, yt, yt, yt - 0.08],
            color=ORANGE, lw=1.6)
    ax.text((xs[2] + xs[3] + w) / 2, yt + 0.08, "MobiShift contribution: predict, then adapt",
            ha="center", va="bottom", fontsize=10.5, color=ORANGE, fontweight="bold")
    ax.plot([xs[0], xs[0], xs[1] + w, xs[1] + w], [yt - 0.08, yt, yt, yt - 0.08],
            color=GREY, lw=1.3)
    ax.text((xs[0] + xs[1] + w) / 2, yt + 0.08, "Simulation + data pipeline",
            ha="center", va="bottom", fontsize=10.5, color=GREY, fontweight="bold")

    fig.savefig(OUT / "architecture.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ---------------------------------------------------------------- predictor design
def fig_model():
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    ax.set_xlim(0, 9.0)
    ax.set_ylim(0.4, 4.0)
    ax.axis("off")

    # input window drawn as a feature x time grid
    feats = ["RSRP serving", "RSRP nbr 1-3", "SINR", "Speed", "Heading", "ΔRSRP"]
    gx, gy, cw, ch, nt = 1.5, 0.95, 0.15, 0.36, 8
    for r, f in enumerate(feats):
        yy = gy + (len(feats) - 1 - r) * ch
        ax.text(gx - 0.1, yy + ch / 2, f, ha="right", va="center", fontsize=10)
        for c in range(nt):
            shade = 0.25 + 0.6 * (c / (nt - 1))
            ax.add_patch(plt.Rectangle((gx + c * cw, yy), cw, ch, fc=TEAL, alpha=shade * 0.55,
                                       ec="white", lw=1))
    ax.text(gx + nt * cw / 2, gy - 0.12, "time steps t−k … t", ha="center", va="top", fontsize=10.5)
    ax.text(0.05, gy + len(feats) * ch + 0.1, "Input window (~2 s)", ha="left",
            va="bottom", fontsize=11.5, fontweight="bold")

    # model ladder: three candidate models, compared on the same windows
    x0 = gx + nt * cw + 0.35
    mw = 2.45
    arrow(ax, (x0 - 0.25, 2.03), (x0, 2.03))
    ax.add_patch(FancyBboxPatch((x0, 0.85), mw, 2.4, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="white", ec=GREY, lw=1.2, ls="--"))
    ax.text(x0 + mw / 2, 3.32, "Model ladder (compared)", ha="center", va="bottom",
            fontsize=11.5, fontweight="bold")
    for i, (lab, fc, ec) in enumerate((("Logistic Regression", "white", INK),
                                       ("RF / XGBoost", "white", INK),
                                       ("GRU (2 × 64 units)", TEAL_TINT, TEAL))):
        yy = 2.55 - i * 0.7
        box(ax, x0 + 0.12, yy, mw - 0.24, 0.55, fc, ec=ec, lw=1.4)
        ax.text(x0 + mw / 2, yy + 0.275, lab, ha="center", va="center", fontsize=10)

    # two outputs
    hx = x0 + mw + 0.45
    for yy, title, sub in ((2.6, "HO in next 1 s?", "yes / no + probability"),
                           (0.75, "Target cell", "which neighbour")):
        box(ax, hx, yy, 2.4, 0.8, "white", ec=INK, lw=1.4)
        ax.text(hx + 1.2, yy + 0.47, title, ha="center", va="center", fontsize=10.5,
                fontweight="bold")
        ax.text(hx + 1.2, yy + 0.2, sub, ha="center", va="center", fontsize=10, color=GREY)
    arrow(ax, (x0 + mw + 0.03, 2.2), (hx - 0.02, 2.95))
    arrow(ax, (x0 + mw + 0.03, 1.85), (hx - 0.02, 1.15))
    ax.text(hx + 1.2, 3.55, "Best model feeds the controller", ha="center", fontsize=11,
            color=ORANGE, fontweight="bold")

    fig.savefig(OUT / "predictor.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
    fig_problem()
    fig_a3()
    fig_architecture()
    fig_model()
    print("figures written to", OUT)

"""Phase 4: compare all handover schemes on unseen test seeds.

  python -m controller.experiment            # 6 schemes × 3 mobility types × 5 seeds
  python -m controller.experiment --quick    # 1 seed, 15 UEs × 60 s

Every scheme runs on the same channels (same trajectories and shadowing), so differences
are paired. Settings come from results/best_settings.json (Phase 1 sweep) and
results/controller_settings.json (validation tuning); the test seeds 300-304 were used by
neither. Outputs in results/: experiment_runs.csv, experiment_summary.csv / .md,
experiment_headline.json and the fig_*.png charts.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from controller.engine import run_policy
from controller.tune import build
from models.predictor import GRUPredictor, SavedPredictor, deployed_name
from sim.config import DEFAULT
from sim.kpi import COST, cost, summarize
from sim.mobility import MOBILITY
from sim.run import simulate_mobility

RESULTS = Path(__file__).parents[1] / "results"
TEST_SEEDS = [300, 301, 302, 303, 304]
SCHEMES = ["baseline", "speed_only", "speed_guard", "ml_only", "mobishift", "mobishift_gru"]
_CLASSIC = deployed_name("sim")
LABELS = {"baseline": "Baseline A3 (best fixed)", "speed_only": "Speed-only",
          "speed_guard": "Speed + guard", "ml_only": f"ML-only ({_CLASSIC})",
          "mobishift": f"MobiShift ({_CLASSIC})", "mobishift_gru": "MobiShift (GRU)"}
METRICS = ["rlf_per_min", "pingpong_per_min", "return5s_per_min", "return10s_per_min", "ho_per_min", "throughput_mbps", "outage_ratio",
           "too_late_per_min", "too_early_per_min", "wrong_cell_per_min", "other_per_min"]


def settings() -> dict:
    return {s: v["params"] for s, v in
            json.loads((RESULTS / "controller_settings.json").read_text())["schemes"].items()}


def _job(job):
    mobility, seed, n_ue, duration_s, params = job
    rng = np.random.default_rng([seed, list(MOBILITY).index(mobility)])
    traj, meas, filt = simulate_mobility(mobility, n_ue, duration_s, DEFAULT, rng)
    predictors = {"rf": SavedPredictor(), "gru": GRUPredictor()}
    rows = []
    for scheme in SCHEMES:
        t0 = time.perf_counter()
        ev = run_policy(meas, filt, traj, build(scheme, predictors, **params.get(scheme, {})), DEFAULT)
        rows.append({"scheme": scheme, "mobility": mobility, "seed": seed,
                     **summarize(ev, n_ue, meas.shape[1], DEFAULT),
                     "early_ho": ev.decisions["early_ho"], "run_s": time.perf_counter() - t0})
    print(f"  {mobility:10s} seed {seed}: done ({sum(r['run_s'] for r in rows):.0f} s)", flush=True)
    return rows


def run(seeds, n_ue, duration_s) -> pd.DataFrame:
    params = settings()
    jobs = [(m, s, n_ue, duration_s, params) for m in MOBILITY for s in seeds]
    with ProcessPoolExecutor() as ex:
        df = pd.DataFrame([r for chunk in ex.map(_job, jobs) for r in chunk])
    df["cost"] = cost(df["rlf_per_min"], df["return5s_per_min"])
    return df


def summarize_runs(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    cols = METRICS + ["cost"]
    summ = df.groupby(["scheme", "mobility"])[cols].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ = summ.reindex(SCHEMES, level=0)

    base = df[df["scheme"] == "baseline"].set_index(["mobility", "seed"])
    head = {"cost": COST, "runs_per_scheme": int((df["scheme"] == "baseline").sum()),
            "schemes": {}}
    for s in SCHEMES:
        g = df[df["scheme"] == s].set_index(["mobility", "seed"])
        overall = g.groupby("mobility")[cols].mean().mean()           # equal weight per mobility type
        b_overall = base.groupby("mobility")[cols].mean().mean()
        wins = int((g["cost"] < base["cost"]).sum())
        head["schemes"][s] = {
            "label": LABELS[s],
            **{k: round(float(overall[k]), 4) for k in cols},
            "change_vs_baseline_pct": {k: round(float(100 * (overall[k] - b_overall[k]) / b_overall[k]), 1)
                                       for k in ("cost", "rlf_per_min", "pingpong_per_min", "return5s_per_min",
                                                 "return10s_per_min", "ho_per_min", "throughput_mbps")},
            "paired_wins_vs_baseline": f"{wins}/{len(g)}",
            "by_mobility": {m: {k: round(float(v), 4) for k, v in r.items()}
                            for m, r in g.groupby("mobility")[["cost", "rlf_per_min", "pingpong_per_min",
                                                                "return5s_per_min"]].mean().iterrows()},
        }
    # what the prediction adds: mobishift vs speed_guard, paired
    sg = df[df["scheme"] == "speed_guard"].set_index(["mobility", "seed"])
    for s in ("mobishift", "mobishift_gru"):
        g = df[df["scheme"] == s].set_index(["mobility", "seed"])
        d = (g["cost"] - sg["cost"])
        head["schemes"][s]["vs_speed_guard"] = {
            "mean_cost_diff": round(float(d.mean()), 4),
            "paired_wins": f"{int((d < 0).sum())}/{len(d)}",
            "rlf_change_pct": round(float(100 * (g["rlf_per_min"].mean() - sg["rlf_per_min"].mean())
                                          / sg["rlf_per_min"].mean()), 1)}
    return summ, head


def markdown_table(head: dict) -> str:
    lines = ["| Scheme | Cost | Δ cost | RLF/min | Returns <5 s/min | Returns <10 s/min | Ping-pong <1 s/min | HO/min | Throughput (Mbit/s) | Wins vs baseline |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s, v in head["schemes"].items():
        c = v["change_vs_baseline_pct"]
        lines.append(f"| {v['label']} | {v['cost']:.3f} | {c['cost']:+.1f} % | {v['rlf_per_min']:.3f} | "
                     f"{v['return5s_per_min']:.3f} | {v['return10s_per_min']:.3f} | {v['pingpong_per_min']:.3f} | "
                     f"{v['ho_per_min']:.2f} | "
                     f"{v['throughput_mbps']:.2f} | "
                     f"{v['paired_wins_vs_baseline']} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- charts
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # validated, fixed order
COLOR = dict(zip(SCHEMES, PALETTE))


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.grid": True, "axes.grid.axis": "y",
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "legend.frameon": False, "savefig.dpi": 200, "savefig.facecolor": "white"})
    return plt


def grouped_bars(ax, df, metric, title, ylabel, label_scheme="mobishift"):
    mobs = list(MOBILITY)
    w = 0.8 / len(SCHEMES)
    x = np.arange(len(mobs))
    for i, s in enumerate(SCHEMES):
        g = df[df["scheme"] == s].groupby("mobility")[metric]
        mean, std = g.mean().reindex(mobs), g.std().reindex(mobs)
        bars = ax.bar(x + (i - (len(SCHEMES) - 1) / 2) * w, mean, w * 0.88, yerr=std, color=COLOR[s],
                      label=LABELS[s], error_kw={"elinewidth": 0.9, "capsize": 2, "ecolor": "#555555"})
        if s in ("baseline", label_scheme):                         # selective direct labels
            for b, v in zip(bars, mean):
                ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=8, color="#333333")
    ax.set_xticks(x, [m.capitalize() for m in mobs])
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, None)


def plot_all(df: pd.DataFrame, head: dict):
    plt = _style()
    for name, pairs in (("fig_rlf_pingpong.png", [("rlf_per_min", "(a) Radio link failures", "RLF per UE-minute"),
                                                  ("return5s_per_min", "(b) Back-and-forth handovers (return within 5 s)",
                                                   "Returns per UE-minute")]),
                        ("fig_ho_throughput.png", [("ho_per_min", "(a) Handover rate", "Handovers per UE-minute"),
                                                   ("throughput_mbps", "(b) Mean link throughput", "Mbit/s per UE")])):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        for ax, (m, t, yl) in zip(axes, pairs):
            grouped_bars(ax, df, m, t, yl)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, fontsize=9.5, bbox_to_anchor=(0.5, -0.03))
        fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=3)
        fig.savefig(RESULTS / name)
        plt.close(fig)

    # trade-off: mean over mobility types, error bars = std over seeds of the per-seed means
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    pts = {s: (head["schemes"][s]["return5s_per_min"], head["schemes"][s]["rlf_per_min"]) for s in SCHEMES}
    labelled = set()
    for s in SCHEMES:
        g = df[df["scheme"] == s]
        x, y = pts[s]
        same = [o for o in SCHEMES if np.allclose(pts[o], pts[s])]       # identical results share a label
        ax.errorbar(x, y, xerr=g.groupby("seed")["return5s_per_min"].mean().std(),
                    yerr=g.groupby("seed")["rlf_per_min"].mean().std(), fmt="o", ms=10, color=COLOR[s],
                    mec="white", mew=2, elinewidth=1, capsize=3, label=LABELS[s], zorder=3)
        if same[0] == s and s not in labelled:
            text = " = ".join(LABELS[o] for o in same)
            ax.annotate(text, (x, y), xytext=(10, -14 if s == "mobishift_gru" else 8),
                        textcoords="offset points", fontsize=9, color="#333333")
            labelled.update(same)
    xs, ys = zip(*pts.values())
    ax.set_xlim(min(xs) - 0.15, max(xs) + 0.45)
    ax.set_ylim(min(ys) - 0.05, max(ys) + 0.06)
    ax.set_xlabel("Returns to previous cell within 5 s, per UE-minute (lower is better)")
    ax.set_ylabel("RLF per UE-minute (lower is better)")
    ax.set_title("Trade-off: dropped connections vs back-and-forth handovers", loc="left", fontweight="bold")
    ax.grid(True, axis="both")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_tradeoff.png")
    plt.close(fig)

    # model ladder: F1 on simulated and real test sets (single series per panel)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    names = {"rule": "Rule", "logreg": "Logistic\nRegression", "random_forest": "Random\nForest",
             "xgboost": "XGBoost", "gru": "GRU"}
    for ax, data, title in zip(axes, ("sim", "real"), ("(a) Simulated test set (HO within 1 s)",
                                                        "(b) Real 5G traces (HO within 2 s)")):
        t = pd.read_csv(RESULTS / f"models_{data}.csv").set_index("model").reindex(list(names))
        bars = ax.bar(range(len(t)), t["f1"], 0.6, color=PALETTE[0])
        for b, v in zip(bars, t["f1"]):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=9, color="#333333")
        ax.set_xticks(range(len(t)), [names[m] for m in t.index])
        ax.set_ylim(0, max(0.8, t["f1"].max() * 1.15))
        ax.set_ylabel("F1 on test set")
        ax.set_title(title, loc="left", fontweight="bold")
    fig.tight_layout(w_pad=3)
    fig.savefig(RESULTS / "fig_models.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n-ue", type=int, default=50)
    ap.add_argument("--duration", type=float, default=240, help="s")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = TEST_SEEDS[:1] if a.quick else TEST_SEEDS
    if a.quick:
        a.n_ue, a.duration = 15, 60

    t0 = time.time()
    df = run(seeds, a.n_ue, a.duration)
    summ, head = summarize_runs(df)
    head["setup"] = {"test_seeds": seeds, "n_ue": a.n_ue, "duration_s": a.duration,
                     "settings": settings()}
    tag = "_quick" if a.quick else ""
    df.to_csv(RESULTS / f"experiment_runs{tag}.csv", index=False)
    summ.round(4).to_csv(RESULTS / f"experiment_summary{tag}.csv")
    (RESULTS / f"experiment_headline{tag}.json").write_text(json.dumps(head, indent=2))
    (RESULTS / f"experiment_summary{tag}.md").write_text(markdown_table(head))
    if not a.quick:
        plot_all(df, head)
    print(f"{len(df)} runs in {time.time() - t0:.0f} s\n")
    print(markdown_table(head))


if __name__ == "__main__":
    main()

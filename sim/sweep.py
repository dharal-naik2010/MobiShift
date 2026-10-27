"""Parameter sweep: find the best fixed A3 setting (the baseline) and the best per mobility type.

  python -m sim.sweep                 # full sweep: 66 settings × 3 mobility types × 5 seeds
  python -m sim.sweep --quick         # small smoke test

Cost of a setting: sim.kpi.cost = RLF/min + 0.5 × returns-to-previous-cell-within-5-s/min.
Outputs in results/: sweep_runs.csv, sweep_summary.csv, best_settings.json, sweep_heatmaps.png
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from sim.config import DEFAULT
from sim.handover import run_a3
from sim.kpi import COST, cost, summarize
from sim.mobility import MOBILITY
from sim.run import simulate_mobility

RESULTS = Path(__file__).parents[1] / "results"
HYS_DB = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
TTT_MS = [40, 80, 160, 320, 640, 1280]


def _job(args):
    """One mobility type and seed: build the channel once, then run every setting on it."""
    mobility, seed, n_ue, duration_s = args
    cfg = DEFAULT
    rng = np.random.default_rng([seed, list(MOBILITY).index(mobility)])
    _, meas, filt = simulate_mobility(mobility, n_ue, duration_s, cfg, rng)
    rows = []
    for hys, ttt in product(HYS_DB, TTT_MS):
        k = summarize(run_a3(meas, filt, hys, ttt / 1000, cfg), n_ue, meas.shape[1], cfg)
        rows.append({"mobility": mobility, "seed": seed, "hys_db": hys, "ttt_ms": ttt, **k})
    return rows


def run_sweep(seeds: int, n_ue: int, duration_s: float, workers: int | None = None) -> pd.DataFrame:
    jobs = [(m, s, n_ue, duration_s) for m in MOBILITY for s in range(seeds)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [r for chunk in ex.map(_job, jobs) for r in chunk]
    df = pd.DataFrame(rows)
    df["cost"] = cost(df["rlf_per_min"], df["return5s_per_min"])
    return df


def best_settings(df: pd.DataFrame) -> dict:
    mean = df.groupby(["mobility", "hys_db", "ttt_ms"]).mean(numeric_only=True).reset_index()
    out = {"cost": COST, "per_mobility": {}}
    keep = ["rlf_per_min", "pingpong_per_min", "return5s_per_min", "ho_per_min", "throughput_mbps", "cost"]
    for m, g in mean.groupby("mobility"):
        b = g.loc[g["cost"].idxmin()]
        out["per_mobility"][m] = {"hys_db": float(b.hys_db), "ttt_ms": int(b.ttt_ms),
                                  **{k: round(float(b[k]), 4) for k in keep}}
    overall = mean.groupby(["hys_db", "ttt_ms"])["cost"].mean()
    hys, ttt = overall.idxmin()
    at_best = mean[(mean.hys_db == hys) & (mean.ttt_ms == ttt)].set_index("mobility")
    out["best_fixed"] = {"hys_db": float(hys), "ttt_ms": int(ttt), "mean_cost": round(float(overall.min()), 4),
                         "per_mobility": {m: {k: round(float(at_best.loc[m, k]), 4) for k in keep}
                                          for m in at_best.index}}
    return out


def plot_heatmaps(df: pd.DataFrame, best: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    mean = df.groupby(["mobility", "hys_db", "ttt_ms"]).mean(numeric_only=True)
    metrics = [("rlf_per_min", "RLF per UE-minute", "Blues"),
               ("return5s_per_min", "Returns within 5 s per UE-minute", "Oranges")]
    mobs = list(MOBILITY)
    fig, axes = plt.subplots(2, 3, figsize=(22, 9.6))
    bf = best["best_fixed"]
    for r, (col, label, cmap) in enumerate(metrics):
        vmax = mean[col].max()
        for c, m in enumerate(mobs):
            ax = axes[r, c]
            grid = mean.loc[m][col].unstack("hys_db").reindex(index=TTT_MS, columns=HYS_DB)
            im = ax.imshow(grid.values, cmap=cmap, vmin=0, vmax=vmax, origin="lower", aspect="auto")
            for i, ttt in enumerate(TTT_MS):
                for j, hys in enumerate(HYS_DB):
                    v = grid.values[i, j]
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if v > 0.6 * vmax else "#222222")
            pm = best["per_mobility"][m]
            ax.add_patch(Rectangle((HYS_DB.index(pm["hys_db"]) - 0.5, TTT_MS.index(pm["ttt_ms"]) - 0.5),
                                   1, 1, fill=False, ec="black", lw=2.5))
            ax.add_patch(Rectangle((HYS_DB.index(bf["hys_db"]) - 0.5, TTT_MS.index(bf["ttt_ms"]) - 0.5),
                                   1, 1, fill=False, ec="#C0392B", lw=2.5, ls="--"))
            ax.set_xticks(range(len(HYS_DB)), HYS_DB)
            ax.set_yticks(range(len(TTT_MS)), TTT_MS)
            ax.set_xlabel("Hys (dB)")
            if c == 0:
                ax.set_ylabel(f"{label}\n\nTTT (ms)")
            if r == 0:
                ax.set_title(m.capitalize(), fontweight="bold")
        fig.colorbar(im, ax=axes[r, :].tolist(), shrink=0.9, label=label)
    fig.suptitle("A3 parameter sweep (mean over seeds).  Black box: best for that mobility type.  "
                 "Red dashed: best single fixed setting.", fontsize=11.5)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-ue", type=int, default=100)
    ap.add_argument("--duration", type=float, default=180, help="s")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="2 seeds × 20 UEs × 60 s")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.n_ue, a.duration = 2, 20, 60

    t0 = time.time()
    df = run_sweep(a.seeds, a.n_ue, a.duration, a.workers)
    best = best_settings(df)
    best["setup"] = {"seeds": a.seeds, "n_ue": a.n_ue, "duration_s": a.duration,
                     "hys_db": HYS_DB, "ttt_ms": TTT_MS}

    RESULTS.mkdir(exist_ok=True)
    tag = "_quick" if a.quick else ""
    df.to_csv(RESULTS / f"sweep_runs{tag}.csv", index=False)
    summary = df.groupby(["mobility", "hys_db", "ttt_ms"]).agg(["mean", "std"]).drop(columns="seed")
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary.round(5).to_csv(RESULTS / f"sweep_summary{tag}.csv")
    (RESULTS / f"best_settings{tag}.json").write_text(json.dumps(best, indent=2))
    plot_heatmaps(df, best, RESULTS / f"sweep_heatmaps{tag}.png")

    bf = best["best_fixed"]
    print(f"{len(df)} runs in {time.time() - t0:.0f} s")
    print(f"best fixed setting: Hys {bf['hys_db']:g} dB, TTT {bf['ttt_ms']} ms (mean cost {bf['mean_cost']})")
    for m, pm in best["per_mobility"].items():
        print(f"  best for {m:10s}: Hys {pm['hys_db']:g} dB, TTT {pm['ttt_ms']:4d} ms  "
              f"RLF/min {pm['rlf_per_min']:.3f}  returns<5s/min {pm['return5s_per_min']:.3f}")


if __name__ == "__main__":
    main()

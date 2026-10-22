"""Build the simulated handover dataset.

  python -m features.build_dataset            # 3 mobility types × 5 seeds × 50 UEs × 240 s
  python -m features.build_dataset --quick    # small smoke test

Runs the simulator with the best fixed A3 setting from the Phase 1 sweep
(results/best_settings.json), logs every user every 100 ms, adds features and labels,
splits whole trajectories 70/15/15 per mobility type, and writes
data/generated/{train,val,test}.parquet plus meta.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features.common import add_future_labels, assign_splits
from features.schema import HORIZON_S, SIM_FEATURES
from sim.config import DEFAULT
from sim.handover import run_a3
from sim.logger import build_log
from sim.mobility import MOBILITY
from sim.run import simulate_mobility

ROOT = Path(__file__).parents[1]
OUT = ROOT / "data" / "generated"
SEED_OFFSET = 100        # dataset seeds differ from the sweep's (0-4), so no channel is reused


def baseline_setting() -> tuple[float, float]:
    best = json.loads((ROOT / "results" / "best_settings.json").read_text())["best_fixed"]
    return best["hys_db"], best["ttt_ms"] / 1000


def simulate_logs(seeds: int, n_ue: int, duration_s: float, hys_db: float, ttt_s: float) -> pd.DataFrame:
    cfg = DEFAULT
    parts = []
    for m_idx, mobility in enumerate(MOBILITY):
        for s in range(seeds):
            seed = SEED_OFFSET + s
            rng = np.random.default_rng([seed, m_idx])
            traj, meas, filt = simulate_mobility(mobility, n_ue, duration_s, cfg, rng)
            log = build_log(traj, filt, run_a3(meas, filt, hys_db, ttt_s, cfg), cfg)
            log.insert(0, "mobility", mobility)
            log.insert(1, "seed", np.int16(seed))
            log.insert(2, "traj_id", log["ue_id"].astype(np.int32) + (m_idx * 1000 + s) * 1000)
            parts.append(log)
    df = pd.concat(parts, ignore_index=True)
    df["mobility"] = df["mobility"].astype("category")
    return df


def add_sim_features(df: pd.DataFrame, dt_s: float = DEFAULT.dt_s) -> pd.DataFrame:
    """Features from the current and past rows of each trajectory only (sorted by traj_id, t)."""
    g = df.groupby("traj_id", sort=False)
    for k in (1, 2, 3):
        df[f"margin{k}"] = df[f"nbr{k}_rsrp"] - df["rsrp_serving"]
    n05, n10 = int(round(0.5 / dt_s)), int(round(1.0 / dt_s))
    df["d_serving_05"] = df["rsrp_serving"] - g["rsrp_serving"].shift(n05)
    df["d_serving_10"] = df["rsrp_serving"] - g["rsrp_serving"].shift(n10)
    df["d_margin1_05"] = df["margin1"] - g["margin1"].shift(n05)
    df["d_margin1_10"] = df["margin1"] - g["margin1"].shift(n10)
    df["heading_sin"] = np.sin(df["heading"])
    df["heading_cos"] = np.cos(df["heading"])

    # time since the serving cell last changed (changes are visible from the next step)
    changed = (df["serving_cell"] != g["serving_cell"].shift(1)).astype(int)
    stint = changed.groupby(df["traj_id"]).cumsum()
    df["time_in_cell"] = df.groupby(["traj_id", stint])["t"].transform(lambda t: t - t.iloc[0])

    # handovers in the previous 10 s, excluding this step (its decision is not yet known)
    past_ho = g["ho_event"].shift(1).fillna(0)
    df["ho_count_10s"] = past_ho.groupby(df["traj_id"]).transform(
        lambda s: s.rolling(int(round(10 / dt_s)), min_periods=1).sum())

    df[SIM_FEATURES] = df[SIM_FEATURES].astype(np.float32)
    return df


def add_target_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Which of the current top-3 neighbours the upcoming handover goes to (3 = another cell)."""
    rank = np.full(len(df), -1, dtype=np.int8)
    has = df["target_cell"].to_numpy() >= 0
    rank[has] = 3
    for k in (3, 2, 1):                       # lower k wins if ids repeat
        match = has & (df[f"nbr{k}_id"].to_numpy() == df["target_cell"].to_numpy())
        rank[match] = k - 1
    df["target_rank"] = rank
    return df


def build(seeds: int, n_ue: int, duration_s: float) -> tuple[pd.DataFrame, dict]:
    hys, ttt = baseline_setting()
    df = simulate_logs(seeds, n_ue, duration_s, hys, ttt)
    df = df.sort_values(["traj_id", "t"], ignore_index=True)
    df = add_sim_features(df)
    df = add_future_labels(df, "traj_id", HORIZON_S)
    df = add_target_rank(df)
    # drop the first 1 s of each trajectory: the 1 s difference features are undefined there
    df = df[df["t"] >= 1.0 - 1e-6].reset_index(drop=True)
    df = assign_splits(df, "traj_id", "mobility", seed=0)
    meta = {"baseline": {"hys_db": hys, "ttt_ms": int(round(ttt * 1000))},
            "horizon_s": HORIZON_S, "features": SIM_FEATURES,
            "setup": {"seeds": [SEED_OFFSET + s for s in range(seeds)], "n_ue": n_ue,
                      "duration_s": duration_s, "mobility": list(MOBILITY)}}
    return df, meta


def summarize(df: pd.DataFrame) -> dict:
    out = {"rows": len(df), "trajectories": int(df["traj_id"].nunique()),
           "positive_rate": round(float(df["ho_next"].mean()), 4), "by_split": {}, "by_mobility": {}}
    for sp, g in df.groupby("split"):
        out["by_split"][sp] = {"rows": len(g), "trajectories": int(g["traj_id"].nunique()),
                               "positive_rate": round(float(g["ho_next"].mean()), 4)}
    for m, g in df.groupby("mobility", observed=True):
        pos = g[g["ho_next"] == 1]
        out["by_mobility"][m] = {
            "rows": len(g), "handovers": int(g["ho_event"].sum()),
            "positive_rate": round(float(g["ho_next"].mean()), 4),
            "target_rank_share": {str(k): round(float(v), 3)
                                  for k, v in pos["target_rank"].value_counts(normalize=True).sort_index().items()}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-ue", type=int, default=50)
    ap.add_argument("--duration", type=float, default=240, help="s")
    ap.add_argument("--quick", action="store_true", help="1 seed × 10 UEs × 60 s")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.n_ue, a.duration = 1, 10, 60

    t0 = time.time()
    df, meta = build(a.seeds, a.n_ue, a.duration)
    out = OUT / "quick" if a.quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test"):
        df[df["split"] == sp].drop(columns="split").to_parquet(out / f"{sp}.parquet", index=False)
    meta["summary"] = summarize(df)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    if not a.quick:
        (ROOT / "results" / "dataset_summary_sim.json").write_text(json.dumps(meta, indent=2))
    s = meta["summary"]
    print(f"{s['rows']:,} rows, {s['trajectories']} trajectories in {time.time() - t0:.0f} s -> {out}")
    print(f"positive rate (HO within {HORIZON_S:g} s): {100 * s['positive_rate']:.2f} %")
    for sp, v in s["by_split"].items():
        print(f"  {sp:5s}: {v['rows']:>9,} rows, {v['trajectories']:3d} trajectories, {100 * v['positive_rate']:.2f} % positive")
    for m, v in s["by_mobility"].items():
        print(f"  {m:10s}: {v['handovers']:5d} HOs, {100 * v['positive_rate']:.2f} % positive, target rank {v['target_rank_share']}")


if __name__ == "__main__":
    main()

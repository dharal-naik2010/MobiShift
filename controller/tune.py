"""Tune the controller on validation seeds (never the Phase 4 test seeds).

  python -m controller.tune

Stage A - early handover: threshold × relief_db for ml_only, mobishift (Random Forest) and
          mobishift_gru, with the default guard (2 s, 3 dB).
Stage B - ping-pong guard: guard_s × guard_margin_db for speed_guard, mobishift and
          mobishift_gru, each with its stage-A best.
Each setting runs on 3 mobility types × VAL_SEEDS; cost = sim.kpi.cost (RLF/min + 0.5 ×
returns-within-5-s/min), averaged over mobility types, as in the Phase 1 sweep.
Writes results/controller_tuning.csv and results/controller_settings.json (read by
controller/experiment.py).
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from controller.engine import run_policy
from controller.mobishift import make_scheme
from models.predictor import GRUPredictor, SavedPredictor
from sim.config import DEFAULT
from sim.kpi import COST, cost, summarize
from sim.mobility import MOBILITY
from sim.run import simulate_mobility

RESULTS = Path(__file__).parents[1] / "results"
VAL_SEEDS = [200, 201]                   # Phase 4 test seeds are 300-304
N_UE, DURATION_S = 40, 120
THRESHOLDS = [0.75, 0.85, 0.95]
RELIEF_DB = [0.0, 1.0, 2.0, 3.0]
GUARD_S = [1.0, 2.0, 3.0]            # capped below the 5 s return window, so the guard cannot hide returns from it
GUARD_MARGIN_DB = [2.0, 4.0, 6.0, 99.0]       # 99 dB = hard block of the return

# scheme -> (base scheme in make_scheme, predictor)
VARIANTS = {"ml_only": ("ml_only", "rf"), "mobishift": ("mobishift", "rf"),
            "mobishift_gru": ("mobishift", "gru"), "speed_guard": ("speed_guard", None),
            "baseline": ("baseline", None), "speed_only": ("speed_only", None)}


def build(scheme: str, predictors: dict, **kw):
    base, pred = VARIANTS[scheme]
    return make_scheme(base, predictors.get(pred), **kw)


def _channel(mobility, seed):
    rng = np.random.default_rng([seed, list(MOBILITY).index(mobility)])
    return simulate_mobility(mobility, N_UE, DURATION_S, DEFAULT, rng)


def _run(job):
    """job = (mobility, seed, [(scheme, params), ...]) -> one row per (scheme, params)."""
    mobility, seed, settings = job
    traj, meas, filt = _channel(mobility, seed)
    predictors = {"rf": SavedPredictor(), "gru": GRUPredictor()}
    rows = []
    for scheme, params in settings:
        t0 = time.perf_counter()
        ev = run_policy(meas, filt, traj, build(scheme, predictors, **params), DEFAULT)
        rows.append({"scheme": scheme, **params, "mobility": mobility, "seed": seed,
                     **summarize(ev, N_UE, meas.shape[1], DEFAULT),
                     "early_ho": ev.decisions["early_ho"], "run_s": time.perf_counter() - t0})
    print(f"  {mobility:10s} seed {seed}: {len(settings)} runs, slowest {max(r['run_s'] for r in rows):.1f} s",
          flush=True)
    return rows


def run_grid(settings) -> pd.DataFrame:
    jobs = [(m, s, settings) for m in MOBILITY for s in VAL_SEEDS]
    with ProcessPoolExecutor() as ex:
        df = pd.DataFrame([r for chunk in ex.map(_run, jobs) for r in chunk])
    df["cost"] = cost(df["rlf_per_min"], df["return5s_per_min"])
    return df


def best_params(df: pd.DataFrame, scheme: str, keys: list[str]) -> tuple[dict, pd.Series]:
    g = df[df["scheme"] == scheme]
    per_mob = g.groupby(keys + ["mobility"])[["cost", "rlf_per_min", "pingpong_per_min"]].mean()
    overall = per_mob.groupby(keys).mean()
    best = overall["cost"].idxmin()
    best = best if isinstance(best, tuple) else (best,)
    return dict(zip(keys, map(float, best))), overall.loc[best if len(best) > 1 else best[0]]


def main():
    t0 = time.time()
    print("stage A: early handover (threshold × relief)")
    early = [(s, {"threshold": t, "relief_db": r})
             for s in ("ml_only", "mobishift", "mobishift_gru") for t, r in product(THRESHOLDS, RELIEF_DB)]
    fixed = [(s, {}) for s in ("baseline", "speed_only")]
    a = run_grid(fixed + early)
    chosen = {s: best_params(a, s, ["threshold", "relief_db"])[0] for s in ("ml_only", "mobishift", "mobishift_gru")}

    print("stage B: ping-pong guard (guard_s × guard_margin_db)")
    guard = [(s, {**chosen.get(s, {}), "guard_s": gs, "guard_margin_db": gm})
             for s in ("speed_guard", "mobishift", "mobishift_gru") for gs, gm in product(GUARD_S, GUARD_MARGIN_DB)]
    b = run_grid(guard)
    for s in ("speed_guard", "mobishift", "mobishift_gru"):
        chosen[s] = {**chosen.get(s, {}), **best_params(b, s, ["guard_s", "guard_margin_db"])[0]}

    df = pd.concat([a.assign(stage="A"), b.assign(stage="B")], ignore_index=True)
    df.to_csv(RESULTS / "controller_tuning.csv", index=False)
    settings = {"cost": COST, "val_seeds": VAL_SEEDS,
                "n_ue": N_UE, "duration_s": DURATION_S, "schemes": {}}
    for s in ("baseline", "speed_only", "speed_guard", "ml_only", "mobishift", "mobishift_gru"):
        params = chosen.get(s, {})
        g = df[df["scheme"] == s]
        for k, v in params.items():
            g = g[np.isclose(g[k], v)]
        if s == "ml_only":                       # stage A only
            g = g[g["stage"] == "A"]
        m = g.groupby("mobility")[["cost", "rlf_per_min", "pingpong_per_min", "return5s_per_min",
                                   "ho_per_min"]].mean().mean()
        settings["schemes"][s] = {"params": params, **{f"val_{k}": round(float(v), 4) for k, v in m.items()}}
    (RESULTS / "controller_settings.json").write_text(json.dumps(settings, indent=2))

    print(f"{len(df)} runs in {time.time() - t0:.0f} s")
    for s, v in settings["schemes"].items():
        print(f"{s:14s} cost {v['val_cost']:.3f}  RLF/min {v['val_rlf_per_min']:.3f}  "
              f"PP/min {v['val_pingpong_per_min']:.3f}  return<5s/min {v['val_return5s_per_min']:.3f}  "
              f"HO/min {v['val_ho_per_min']:.2f}  {v['params']}")


if __name__ == "__main__":
    main()

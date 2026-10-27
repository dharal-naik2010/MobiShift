"""Run one live scenario for the dashboard: baseline A3 and MobiShift on the same channel."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from controller.engine import run_policy
from controller.mobishift import Policy
from controller.tune import build
from models.predictor import GRUPredictor, SavedPredictor
from sim.channel import hex_sites, measure
from sim.config import DEFAULT
from sim.kpi import cost, summarize
from sim.mobility import random_direction
from sim.run import simulate_mobility

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"


class Recording:
    """Wraps a predictor and keeps every probability it returns (one row per step)."""

    def __init__(self, inner):
        self.inner, self.threshold, self.probs = inner, inner.threshold, []

    def reset(self):
        self.probs = []
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    def predict_proba(self, X):
        p = self.inner.predict_proba(X)
        self.probs.append(p)
        return p


@dataclass
class SchemeRun:
    name: str
    serving: np.ndarray                      # (n_ue, steps)
    sinr: np.ndarray                         # (n_ue, steps) dB
    handovers: list                          # (ue, t, from, to, is_pingpong)
    rlfs: list                               # (ue, t, failed, new, type)
    kpi: dict
    prob: np.ndarray | None = None           # (n_ue, steps) P(HO within 1 s), NaN before warm-up
    early_ho: int = 0


@dataclass
class LiveResult:
    mobility: str
    seed: int
    traj: np.ndarray                         # (n_ue, steps, 2)
    filt: np.ndarray                         # (n_ue, steps, K) L3-filtered RSRP
    sites: np.ndarray
    dt: float
    runs: dict = field(default_factory=dict)


def load_settings() -> dict:
    return {s: v["params"] for s, v in
            json.loads((RESULTS / "controller_settings.json").read_text())["schemes"].items()}


def models_ready() -> bool:
    saved = ROOT / "models" / "saved"
    return (saved / "sim_meta.json").exists() and (saved / "sim_gru.pt").exists() \
        and (RESULTS / "controller_settings.json").exists()


def run_live(mobility: str, n_ue: int, duration_s: float, seed: int,
             schemes=("baseline", "mobishift"), predictors: dict | None = None) -> LiveResult:
    """Automated scenario: trajectories from the pedestrian / vehicular / highway mobility model."""
    cfg = DEFAULT
    rng = np.random.default_rng([seed, ["pedestrian", "vehicular", "highway"].index(mobility)])
    traj, meas, filt = simulate_mobility(mobility, n_ue, duration_s, cfg, rng)
    return _run(traj, meas, filt, mobility, seed, schemes, predictors)


def run_manual(n_ue: int, speed_kmh: float, duration_s: float, seed: int, baseline_hys_db: float,
               baseline_ttt_s: float, compare: str = "mobishift", predictors: dict | None = None) -> LiveResult:
    """Manual setup: every user moves at `speed_kmh` (random direction, as in the Review 1 prototype),
    and the baseline uses the Hys/TTT chosen by the user."""
    cfg = DEFAULT
    rng = np.random.default_rng([seed, 99])
    traj = random_direction(speed_kmh, n_ue, duration_s, cfg, rng)
    meas, filt = measure(traj, hex_sites(cfg), cfg, rng)
    return _run(traj, meas, filt, f"{speed_kmh:g} km/h", seed, ("baseline", compare), predictors,
                baseline=(baseline_hys_db, baseline_ttt_s))


def _run(traj, meas, filt, label, seed, schemes, predictors, baseline=None) -> LiveResult:
    cfg = DEFAULT
    n_ue, steps = meas.shape[0], meas.shape[1]
    predictors = predictors or {"rf": SavedPredictor(), "gru": GRUPredictor()}
    params = load_settings()
    out = LiveResult(label, seed, traj, filt, hex_sites(cfg), cfg.dt_s)
    for s in schemes:
        rec = {k: Recording(v) for k, v in predictors.items()}
        policy = Policy(baseline) if (s == "baseline" and baseline) else build(s, rec, **params.get(s, {}))
        ev = run_policy(meas, filt, traj, policy, cfg)
        k = summarize(ev, n_ue, steps, cfg)
        k["cost"] = float(cost(k["rlf_per_min"], k["return5s_per_min"]))
        used = [r for r in rec.values() if r.probs]
        prob = None
        if used:
            p = np.stack(used[0].probs, axis=1)                      # (n_ue, steps after warm-up)
            prob = np.full((n_ue, steps), np.nan)
            prob[:, steps - p.shape[1]:] = p
        out.runs[s] = SchemeRun(s, ev.serving.copy(), ev.sinr.copy(), list(ev.handovers), list(ev.rlfs),
                                k, prob, ev.decisions["early_ho"])
    return out

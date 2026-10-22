"""Turn handover events into the KPIs reported in the deck."""
import numpy as np

from sim.config import SimConfig
from sim.handover import RLF_TYPES, Events


def throughput_bps(sinr_db: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Shannon rate B·log2(1 + SINR) (Unit 5); zero while out of sync (SINR < Qout)."""
    rate = cfg.bandwidth_hz * np.log2(1 + 10 ** (sinr_db / 10))
    return np.where(sinr_db < cfg.qout_db, 0.0, rate)


def summarize(ev: Events, n_ue: int, steps: int, cfg: SimConfig) -> dict:
    minutes = n_ue * steps * cfg.dt_s / 60
    n_ho = len(ev.handovers)
    n_pp = sum(1 for h in ev.handovers if h[4])
    out = {
        "ho_per_min": n_ho / minutes,
        "rlf_per_min": len(ev.rlfs) / minutes,
        "pingpong_ratio": n_pp / max(n_ho, 1),
        "pingpong_per_min": n_pp / minutes,
    }
    for kind in RLF_TYPES:
        out[f"{kind}_per_min"] = sum(1 for r in ev.rlfs if r[4] == kind) / minutes
    if ev.sinr is not None:
        out["throughput_mbps"] = float(throughput_bps(ev.sinr, cfg).mean() / 1e6)
        out["outage_ratio"] = float((ev.sinr < cfg.qout_db).mean())
    return out

"""Turn handover events into the KPIs reported in the deck."""
from sim.config import SimConfig
from sim.handover import Events


def summarize(ev: Events, n_ue: int, steps: int, cfg: SimConfig) -> dict:
    minutes = n_ue * steps * cfg.dt_s / 60
    n_ho = len(ev.handovers)
    n_pp = sum(1 for h in ev.handovers if h[4])
    return {
        "ho_per_min": n_ho / minutes,
        "rlf_per_min": len(ev.rlfs) / minutes,
        "pingpong_ratio": n_pp / max(n_ho, 1),
    }

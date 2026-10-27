"""Turn handover events into the KPIs reported in the deck."""
import numpy as np

from sim.config import SimConfig
from sim.handover import RLF_TYPES, Events


# Cost used everywhere (sweep, tuning, experiments): dropped connections plus back-and-forth
# handovers. Back-and-forth is counted as "return to the previous cell within 5 s", not the
# 1 s 3GPP ping-pong: a guard that blocks returns for 1 s removes 1 s ping-pong by construction
# while users still bounce back just after it. The 1 s ping-pong is still reported.
W_RETURN = 0.5
COST = f"rlf_per_min + {W_RETURN} * return5s_per_min"


def cost(rlf_per_min, return5s_per_min):
    return rlf_per_min + W_RETURN * return5s_per_min


def throughput_bps(sinr_db: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Shannon rate B·log2(1 + SINR) (Unit 5); zero while out of sync (SINR < Qout)."""
    rate = cfg.bandwidth_hz * np.log2(1 + 10 ** (sinr_db / 10))
    return np.where(sinr_db < cfg.qout_db, 0.0, rate)


def returns_within(ev: Events, window_s: float) -> int:
    """Handovers straight back to the previous cell within `window_s` of the previous handover.

    With window_s = cfg.pingpong_window_s this is the ping-pong count. A longer window checks
    that a scheme removes back-and-forth handovers rather than only delaying them past 1 s.
    """
    last, n = {}, 0
    for u, t, src, dst, _ in sorted(ev.handovers, key=lambda h: (h[0], h[1])):
        if u in last and last[u][2] == src and last[u][1] == dst and t - last[u][0] < window_s:
            n += 1
        last[u] = (t, src, dst)
    return n


def summarize(ev: Events, n_ue: int, steps: int, cfg: SimConfig) -> dict:
    minutes = n_ue * steps * cfg.dt_s / 60
    n_ho = len(ev.handovers)
    n_pp = sum(1 for h in ev.handovers if h[4])
    out = {
        "ho_per_min": n_ho / minutes,
        "rlf_per_min": len(ev.rlfs) / minutes,
        "pingpong_ratio": n_pp / max(n_ho, 1),
        "pingpong_per_min": n_pp / minutes,
        "return5s_per_min": returns_within(ev, 5.0) / minutes,
        "return10s_per_min": returns_within(ev, 10.0) / minutes,   # robustness check of the 5 s metric
    }
    for kind in RLF_TYPES:
        out[f"{kind}_per_min"] = sum(1 for r in ev.rlfs if r[4] == kind) / minutes
    if ev.sinr is not None:
        out["throughput_mbps"] = float(throughput_bps(ev.sinr, cfg).mean() / 1e6)
        out["outage_ratio"] = float((ev.sinr < cfg.qout_db).mean())
    return out

"""Baseline A3 handover with Time-to-Trigger, radio link failure and ping-pong detection."""
from dataclasses import dataclass, field

import numpy as np

from sim.channel import sinr_db
from sim.config import SimConfig


@dataclass
class Events:
    """Everything that happened in one run. Times are in seconds."""
    handovers: list = field(default_factory=list)   # (ue, t, from_cell, to_cell, is_pingpong)
    rlfs: list = field(default_factory=list)        # (ue, t, cell)
    serving: np.ndarray | None = None               # (n_ue, steps) serving cell per step


def run_a3(meas: np.ndarray, filt: np.ndarray, hys_db: float, ttt_s: float,
           cfg: SimConfig) -> Events:
    """A3: hand over when best neighbour - Hys > serving (filtered RSRP) for longer than TTT.

    RLF: raw SINR below Qout for T310 -> re-establish on the strongest cell.
    Ping-pong: a handover back to the previous cell within `pingpong_window_s`.
    """
    n, steps, _ = meas.shape
    sinr = sinr_db(meas, cfg)
    n_ttt = int(round(ttt_s / cfg.dt_s))
    ev = Events(serving=np.empty((n, steps), dtype=int))
    for u in range(n):
        s = int(np.argmax(filt[u, 0]))
        cand, cnt, below = -1, 0, 0.0
        last = None                                  # (time, from, to) of the last handover
        for t in range(steps):
            ev.serving[u, t] = s
            below = below + cfg.dt_s if sinr[u, t, s] < cfg.qout_db else 0.0
            if below >= cfg.t310_s:
                ev.rlfs.append((u, t * cfg.dt_s, s))
                s = int(np.argmax(filt[u, t]))
                below, cand, cnt = 0.0, -1, 0
                continue
            f = filt[u, t].copy()
            f[s] = -np.inf
            b = int(np.argmax(f))
            if filt[u, t, b] - hys_db > filt[u, t, s]:
                cnt = cnt + 1 if b == cand else 1
                cand = b
                if cnt > n_ttt:
                    tnow = t * cfg.dt_s
                    pp = (last is not None and last[2] == s and last[1] == b
                          and tnow - last[0] < cfg.pingpong_window_s)
                    ev.handovers.append((u, tnow, s, b, pp))
                    last = (tnow, s, b)
                    s, cand, cnt = b, -1, 0
            else:
                cand, cnt = -1, 0
    return ev

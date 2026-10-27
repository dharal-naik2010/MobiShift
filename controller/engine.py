"""Time-major handover engine: all users advance together, a policy is asked every step.

`sim.handover.run_a3` loops user by user, which is fine for fixed A3 but far too slow to call
a predictor every 100 ms. This engine steps through time with all users at once, computes the
same features as the offline dataset (features/build_dataset.py) online from past and current
measurements, and lets a policy set Hys / TTT per user, force an early handover, and block a
quick return to the previous cell. With a fixed policy it reproduces `run_a3` exactly
(tests/test_controller.py).
"""
import numpy as np

from features.schema import SIM_FEATURES
from sim.channel import sinr_db
from sim.config import SimConfig
from sim.handover import Events, classify_rlf

N05, N10, N_HO_WINDOW = 5, 10, 100          # 0.5 s, 1 s and 10 s at 100 ms steps


def motion(traj: np.ndarray, cfg: SimConfig):
    """Speed (km/h) and heading per step, defined exactly as in sim/logger.py."""
    step = np.diff(traj, axis=1)
    step = np.concatenate([step[:, :1], step], axis=1)
    return np.linalg.norm(step, axis=-1) / cfg.dt_s * 3.6, np.arctan2(step[..., 1], step[..., 0])


def run_policy(meas: np.ndarray, filt: np.ndarray, traj: np.ndarray, policy, cfg: SimConfig) -> Events:
    n, steps, _ = meas.shape
    if hasattr(policy, "reset"):
        policy.reset()                       # e.g. clear a sequence model's history buffer
    sinr = sinr_db(meas, cfg)
    speed, heading = motion(traj, cfg)
    ar = np.arange(n)
    ev = Events(serving=np.empty((n, steps), dtype=int), sinr=np.empty((n, steps)))
    ev.decisions = {"early_ho": 0, "blocked": 0}

    s = np.argmax(filt[:, 0], axis=1)
    cand = np.full(n, -1)
    cnt = np.zeros(n, dtype=int)
    below = np.zeros(n)
    last_t = np.full(n, np.nan)              # last handover: time, from, to
    last_from = np.full(n, -1)
    last_to = np.full(n, -1)
    rsrp_hist = np.full((n, steps), np.nan, dtype=np.float32)
    m1_hist = np.full((n, steps), np.nan, dtype=np.float32)
    ho_hist = np.zeros((n, steps), dtype=np.int8)
    stint_start = np.zeros(n, dtype=np.float32)

    for t in range(steps):
        tnow = t * cfg.dt_s
        if t > 0:
            changed = s != ev.serving[:, t - 1]
            stint_start[changed] = np.float32(t) * np.float32(cfg.dt_s)
        ev.serving[:, t] = s
        f_t = filt[:, t]
        sinr_s = sinr[ar, t, s]
        ev.sinr[:, t] = sinr_s

        # ---- online features (same definitions as the offline dataset)
        others = f_t.copy()
        others[ar, s] = -np.inf
        nbr = np.argsort(-others, axis=1)[:, :3]
        nbr_rsrp = np.take_along_axis(others, nbr, 1)
        rsrp_s = f_t[ar, s]
        rsrp_hist[:, t] = rsrp_s
        m1_hist[:, t] = nbr_rsrp[:, 0] - rsrp_s
        state = {"t": tnow, "step": t, "serving": s, "nbr_ids": nbr, "filt": f_t,
                 "speed": speed[:, t], "last_t": last_t, "last_from": last_from, "last_to": last_to}
        if getattr(policy, "needs_features", False):
            back = lambda h, k: h[:, t - k] if t >= k else np.full(n, np.nan, np.float32)
            t32 = np.float32(t) * np.float32(cfg.dt_s)
            cols = {
                "rsrp_serving": rsrp_s, "sinr": sinr_s,
                "nbr1_rsrp": nbr_rsrp[:, 0], "nbr2_rsrp": nbr_rsrp[:, 1], "nbr3_rsrp": nbr_rsrp[:, 2],
                "margin1": nbr_rsrp[:, 0] - rsrp_s, "margin2": nbr_rsrp[:, 1] - rsrp_s,
                "margin3": nbr_rsrp[:, 2] - rsrp_s,
                "d_serving_05": rsrp_s - back(rsrp_hist, N05), "d_serving_10": rsrp_s - back(rsrp_hist, N10),
                "d_margin1_05": m1_hist[:, t] - back(m1_hist, N05),
                "d_margin1_10": m1_hist[:, t] - back(m1_hist, N10),
                "speed": speed[:, t], "heading_sin": np.sin(heading[:, t]), "heading_cos": np.cos(heading[:, t]),
                "time_in_cell": t32 - stint_start,
                "ho_count_10s": ho_hist[:, max(0, t - N_HO_WINDOW):t].sum(1),
            }
            state["features"] = np.column_stack([cols[c] for c in SIM_FEATURES]).astype(np.float32)
        act = policy.decide(state)
        hys, ttt = act["hys"], act["ttt"]
        force_to = act.get("force_to", np.full(n, -1))
        block_cell = act.get("block_cell", np.full(n, -1))
        block_margin = act.get("block_margin", np.zeros(n))
        n_ttt = np.rint(np.asarray(ttt) / cfg.dt_s).astype(int)

        # ---- per-user state machine (same order of checks as run_a3)
        for u in range(n):
            su = s[u]
            below[u] = below[u] + cfg.dt_s if sinr_s[u] < cfg.qout_db else 0.0
            if below[u] >= cfg.t310_s:
                new = int(np.argmax(f_t[u]))
                last = None if np.isnan(last_t[u]) else (last_t[u], last_from[u], last_to[u])
                ev.rlfs.append((u, tnow, su, new, classify_rlf(su, new, last, tnow, cfg)))
                s[u] = new
                below[u], cand[u], cnt[u] = 0.0, -1, 0
                continue
            b = nbr[u, 0]
            need = hys[u] + (block_margin[u] if b == block_cell[u] else 0.0)
            target = -1
            if f_t[u, b] - need > f_t[u, su]:
                cnt[u] = cnt[u] + 1 if b == cand[u] else 1
                cand[u] = b
                if cnt[u] > n_ttt[u]:
                    target = b
            else:
                if f_t[u, b] - hys[u] > f_t[u, su]:
                    ev.decisions["blocked"] += 1
                cand[u], cnt[u] = -1, 0
            if target < 0 and force_to[u] >= 0 and force_to[u] != su:
                target = int(force_to[u])
                ev.decisions["early_ho"] += 1
            if target >= 0:
                pp = (not np.isnan(last_t[u]) and last_to[u] == su and last_from[u] == target
                      and tnow - last_t[u] < cfg.pingpong_window_s)
                ev.handovers.append((u, tnow, su, target, pp))
                ho_hist[u, t] = 1
                last_t[u], last_from[u], last_to[u] = tnow, su, target
                s[u], cand[u], cnt[u] = target, -1, 0
    return ev

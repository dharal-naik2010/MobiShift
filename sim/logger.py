"""Per-step simulator log: one row per user per 100 ms, columns as in features/schema.py."""
import numpy as np
import pandas as pd

from sim.config import SimConfig
from sim.handover import Events


def build_log(traj: np.ndarray, filt: np.ndarray, ev: Events, cfg: SimConfig) -> pd.DataFrame:
    """traj: (n, steps, 2) positions; filt: (n, steps, K) L3-filtered RSRP; ev: run_a3 output.

    RSRP columns are the L3-filtered values the UE would report. A handover or RLF logged at
    step t executes at the end of that step: `serving_cell` changes from step t + 1.
    """
    n, steps, _ = filt.shape
    serving = ev.serving
    rsrp_serving = np.take_along_axis(filt, serving[..., None], -1)[..., 0]
    others = filt.copy()
    np.put_along_axis(others, serving[..., None], -np.inf, -1)
    nbr = np.argsort(-others, axis=-1)[..., :3]                 # strongest 3 neighbours
    nbr_rsrp = np.take_along_axis(others, nbr, -1)

    step = np.diff(traj, axis=1)
    step = np.concatenate([step[:, :1], step], axis=1)          # first step: reuse the next
    speed = np.linalg.norm(step, axis=-1) / cfg.dt_s * 3.6
    heading = np.arctan2(step[..., 1], step[..., 0])

    ho_event = np.zeros((n, steps), dtype=np.int8)
    ho_to = np.full((n, steps), -1, dtype=np.int16)
    pingpong = np.zeros((n, steps), dtype=np.int8)
    for u, t, _, dst, pp in ev.handovers:
        k = int(round(t / cfg.dt_s))
        ho_event[u, k], ho_to[u, k], pingpong[u, k] = 1, dst, int(pp)
    rlf_event = np.zeros((n, steps), dtype=np.int8)
    for u, t, *_ in ev.rlfs:
        rlf_event[u, int(round(t / cfg.dt_s))] = 1

    f32 = lambda a: a.reshape(-1).astype(np.float32)
    i16 = lambda a: a.reshape(-1).astype(np.int16)
    return pd.DataFrame({
        "ue_id": np.repeat(np.arange(n, dtype=np.int16), steps),
        "t": np.tile(np.arange(steps, dtype=np.float32) * cfg.dt_s, n),
        "x": f32(traj[..., 0]), "y": f32(traj[..., 1]),
        "speed": f32(speed), "heading": f32(heading),
        "serving_cell": i16(serving), "rsrp_serving": f32(rsrp_serving), "sinr": f32(ev.sinr),
        "nbr1_id": i16(nbr[..., 0]), "nbr1_rsrp": f32(nbr_rsrp[..., 0]),
        "nbr2_id": i16(nbr[..., 1]), "nbr2_rsrp": f32(nbr_rsrp[..., 1]),
        "nbr3_id": i16(nbr[..., 2]), "nbr3_rsrp": f32(nbr_rsrp[..., 2]),
        "ho_event": ho_event.reshape(-1), "ho_to": ho_to.reshape(-1),
        "pingpong": pingpong.reshape(-1), "rlf_event": rlf_event.reshape(-1),
    })

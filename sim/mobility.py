"""User mobility models. Each returns positions of shape (n_ue, steps, 2) in metres.

Phase 1 (Member 1) adds the three models from the plan, with the same signature:
  - random_waypoint   pedestrian, 3-6 km/h, random destinations and pauses
  - manhattan_grid    urban vehicle, 20-60 km/h, streets with turns at junctions
  - gauss_markov      highway, 80-120 km/h, smooth correlated speed and heading
"""
import numpy as np

from sim.config import SimConfig


def random_direction(speed_kmh: float, n_ue: int, duration_s: float, cfg: SimConfig,
                     rng: np.random.Generator) -> np.ndarray:
    """Constant speed, random heading with occasional turns, kept inside the inner rings.

    This is the prototype's model, used for the Review 1 feasibility result.
    """
    v = speed_kmh / 3.6
    steps = int(duration_s / cfg.dt_s)
    out = np.empty((n_ue, steps, 2))
    for u in range(n_ue):
        p = rng.uniform(-cfg.isd_m * 0.9, cfg.isd_m * 0.9, 2)
        th = rng.uniform(0, 2 * np.pi)
        for t in range(steps):
            if rng.random() < cfg.dt_s / 20:              # new heading every ~20 s
                th = rng.uniform(0, 2 * np.pi)
            p = p + v * cfg.dt_s * np.array([np.cos(th), np.sin(th)])
            if np.linalg.norm(p) > 1.6 * cfg.isd_m:       # turn back towards the centre
                th = np.arctan2(-p[1], -p[0]) + rng.uniform(-0.6, 0.6)
            out[u, t] = p
    return out

"""User mobility models. Each returns positions of shape (n_ue, steps, 2) in metres.

  random_direction   fixed speed (any), used for the Review 1 prototype result
  random_waypoint    pedestrian, 3-6 km/h, random destinations and pauses
  manhattan_grid     urban vehicle, 20-60 km/h, streets with turns at junctions
  gauss_markov       highway, 80-120 km/h, smooth correlated speed and heading

All users stay inside the inner part of the 19-cell layout, so every user is
surrounded by interfering cells.
"""
import numpy as np

from sim.config import SimConfig


def _uniform_in_disk(rng: np.random.Generator, radius: float) -> np.ndarray:
    r = radius * np.sqrt(rng.random())
    th = rng.uniform(0, 2 * np.pi)
    return np.array([r * np.cos(th), r * np.sin(th)])


def _wrap(a):
    """Wrap an angle to (-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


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


def random_waypoint(n_ue: int, duration_s: float, cfg: SimConfig, rng: np.random.Generator,
                    speed_kmh=(3.0, 6.0), max_pause_s: float = 10.0) -> np.ndarray:
    """Pedestrian: walk to a random point at a random speed, pause, repeat."""
    steps = int(duration_s / cfg.dt_s)
    radius = 1.5 * cfg.isd_m
    lo, hi = speed_kmh[0] / 3.6, speed_kmh[1] / 3.6
    out = np.empty((n_ue, steps, 2))
    for u in range(n_ue):
        p = _uniform_in_disk(rng, radius)
        dest = _uniform_in_disk(rng, radius)
        v = rng.uniform(lo, hi)
        pause = 0.0
        for t in range(steps):
            if pause > 0:
                pause -= cfg.dt_s
            else:
                step = v * cfg.dt_s
                gap = dest - p
                dist = np.linalg.norm(gap)
                if dist <= step:                          # arrived: pause, then a new leg
                    p = dest
                    dest = _uniform_in_disk(rng, radius)
                    v = rng.uniform(lo, hi)
                    pause = rng.uniform(0, max_pause_s)
                else:
                    p = p + gap / dist * step
            out[u, t] = p
    return out


_DIRS = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])   # E, N, W, S


def _turn(d: int, p: np.ndarray, half_width: float, block_m: float,
          rng: np.random.Generator) -> int:
    """At a junction: straight 50 %, left 25 %, right 25 %; never leave the street grid."""
    options = [d, (d + 1) % 4, (d + 3) % 4]
    probs = np.array([0.5, 0.25, 0.25])
    ok = np.array([np.all(np.abs(p + _DIRS[o] * block_m) <= half_width + 1e-6) for o in options])
    if not ok.any():
        return (d + 2) % 4                                # dead end: U-turn
    probs = probs * ok
    return options[rng.choice(3, p=probs / probs.sum())]


def manhattan_grid(n_ue: int, duration_s: float, cfg: SimConfig, rng: np.random.Generator,
                   speed_kmh=(20.0, 60.0), block_m: float = 100.0) -> np.ndarray:
    """Urban vehicle on a square street grid; speed changes by up to ±10 % at each junction."""
    steps = int(duration_s / cfg.dt_s)
    half_width = cfg.isd_m                                # grid spans ±500 m
    n_blocks = int(half_width // block_m)
    lo, hi = speed_kmh[0] / 3.6, speed_kmh[1] / 3.6
    out = np.empty((n_ue, steps, 2))
    for u in range(n_ue):
        p = rng.integers(-n_blocks, n_blocks + 1, 2).astype(float) * block_m
        d = _turn(int(rng.integers(4)), p, half_width, block_m, rng)
        v = rng.uniform(lo, hi)
        to_next = block_m                                 # distance to the next junction
        for t in range(steps):
            step = v * cfg.dt_s
            while step >= to_next:
                p = np.round((p + _DIRS[d] * to_next) / block_m) * block_m
                step -= to_next
                d = _turn(d, p, half_width, block_m, rng)
                v = float(np.clip(v * rng.uniform(0.9, 1.1), lo, hi))
                to_next = block_m
            p = p + _DIRS[d] * step
            to_next -= step
            out[u, t] = p
    return out


def gauss_markov(n_ue: int, duration_s: float, cfg: SimConfig, rng: np.random.Generator,
                 speed_kmh=(80.0, 120.0), alpha: float = 0.99, speed_sigma_kmh: float = 8.0,
                 heading_sigma_rad: float = 0.3) -> np.ndarray:
    """Highway: speed and heading follow Gauss-Markov processes around per-user means.

    x_t = a·x_{t-1} + (1 - a)·mean + sqrt(1 - a²)·sigma·N(0, 1), with a = alpha per 100 ms
    step (~10 s memory). Near the area edge the mean heading points back to the centre and
    the heading adapts faster (a turn), so users stay inside the layout.
    """
    steps = int(duration_s / cfg.dt_s)
    radius = 1.6 * cfg.isd_m
    lo, hi = speed_kmh[0] / 3.6, speed_kmh[1] / 3.6
    sig_v = speed_sigma_kmh / 3.6
    k = np.sqrt(1 - alpha ** 2)
    out = np.empty((n_ue, steps, 2))
    for u in range(n_ue):
        p = _uniform_in_disk(rng, 0.9 * cfg.isd_m)
        v_mean = rng.uniform(lo, hi)
        v = v_mean
        th_mean = rng.uniform(0, 2 * np.pi)
        th = th_mean
        for t in range(steps):
            a_th = alpha
            if np.linalg.norm(p) > 0.8 * radius:          # approaching the edge: turn back
                to_centre = np.arctan2(-p[1], -p[0])
                if abs(_wrap(th_mean - to_centre)) > np.pi / 2:
                    th_mean = to_centre + rng.uniform(-0.5, 0.5)
                a_th = 0.9
            v = alpha * v + (1 - alpha) * v_mean + k * sig_v * rng.normal()
            v = float(np.clip(v, lo, hi))
            th = th + (1 - a_th) * _wrap(th_mean - th) + np.sqrt(1 - a_th ** 2) * heading_sigma_rad * rng.normal()
            p = p + v * cfg.dt_s * np.array([np.cos(th), np.sin(th)])
            out[u, t] = p
    return out


# scenario name -> model, used by run.py and sweep.py
MOBILITY = {
    "pedestrian": random_waypoint,
    "vehicular": manhattan_grid,
    "highway": gauss_markov,
}

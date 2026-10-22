"""Cell layout, path loss, shadowing, measurements and SINR."""
import numpy as np

from sim.config import SimConfig


def hex_sites(cfg: SimConfig) -> np.ndarray:
    """Centre site plus `n_rings` hexagonal rings. Returns (K, 2) positions in metres."""
    sites = [(0.0, 0.0)]
    for ring in range(1, cfg.n_rings + 1):
        for k in range(6):
            a = np.deg2rad(60 * k + 30)
            b = np.deg2rad(60 * (k + 2) + 30)
            p = np.array([np.cos(a), np.sin(a)]) * cfg.isd_m * ring
            for j in range(ring):
                sites.append(tuple(p + j * cfg.isd_m * np.array([np.cos(b), np.sin(b)])))
    return np.array(sites)


def pathloss_db(d_m, cfg: SimConfig):
    """3GPP TR 36.814 macro path loss at 2 GHz: 128.1 + 37.6 log10(d in km)."""
    return 128.1 + 37.6 * np.log10(np.maximum(d_m, cfg.min_distance_m) / 1000.0)


def measure(traj: np.ndarray, sites: np.ndarray, cfg: SimConfig, rng: np.random.Generator):
    """Received power from every cell along each trajectory.

    traj: (n_ue, steps, 2) positions. Returns (meas, filt), both (n_ue, steps, K) in dBm:
    raw per-sample measurements and their L3-filtered version.
    """
    n, steps, _ = traj.shape
    K = len(sites)
    d = np.linalg.norm(traj[:, :, None, :] - sites[None, None], axis=-1)
    rx = cfg.tx_power_dbm - pathloss_db(d, cfg)

    # shadowing: AR(1) along the path, correlation exp(-distance moved / d_corr)
    moved = np.linalg.norm(np.diff(traj, axis=1), axis=-1)          # (n, steps-1)
    rho = np.exp(-moved / cfg.shadow_decorr_m)[:, :, None]
    sf = np.empty((n, steps, K))
    sf[:, 0] = rng.normal(0, cfg.shadow_sigma_db, (n, K))
    for t in range(1, steps):
        r = rho[:, t - 1]
        sf[:, t] = r * sf[:, t - 1] + np.sqrt(1 - r ** 2) * rng.normal(0, cfg.shadow_sigma_db, (n, K))

    meas = rx - sf + rng.normal(0, cfg.meas_noise_db, rx.shape)
    filt = np.empty_like(meas)
    filt[:, 0] = meas[:, 0]
    for t in range(1, steps):
        filt[:, t] = (1 - cfg.l3_alpha) * filt[:, t - 1] + cfg.l3_alpha * meas[:, t]
    return meas, filt


def sinr_db(meas: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """SINR for every cell taken as the serving cell; all others interfere (reuse 1, Unit 2).

    Returns an array the same shape as `meas`.
    """
    lin = 10 ** (meas / 10)
    tot = lin.sum(-1, keepdims=True)
    noise = 10 ** (cfg.noise_dbm / 10)
    return 10 * np.log10(lin / (tot - lin + noise))

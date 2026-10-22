"""Simulation parameters (single source of truth).

Values follow 3GPP TR 36.814 (macro layout and channel), TS 38.331 (measurement,
RLF timers) and TR 36.839 (ping-pong definition). Change values here, not inline.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimConfig:
    # layout (Unit 2: hexagonal cellular concept)
    isd_m: float = 500.0            # inter-site distance
    n_rings: int = 2                # 2 rings around the centre -> 19 sites

    # radio
    carrier_ghz: float = 2.0        # the macro path-loss formula below is for 2 GHz
    bandwidth_hz: float = 10e6
    tx_power_dbm: float = 46.0
    noise_figure_db: float = 9.0
    min_distance_m: float = 35.0    # path loss is clamped below this distance

    # shadowing (log-normal, spatially correlated, Gudmundson model)
    shadow_sigma_db: float = 8.0
    shadow_decorr_m: float = 50.0
    meas_noise_db: float = 1.0      # residual fast fading / measurement error

    # measurement and handover timing (Unit 3 / TS 38.331)
    dt_s: float = 0.1               # measurement period
    l3_alpha: float = 0.5           # L3 filter: F_n = (1 - a) F_{n-1} + a M_n
    qout_db: float = -6.0           # out-of-sync SINR threshold
    t310_s: float = 1.0             # time below Qout before RLF is declared
    pingpong_window_s: float = 1.0  # return to the previous cell within this time
    mro_window_s: float = 2.0       # RLF this soon after a HO counts as too-early / wrong-cell

    @property
    def noise_dbm(self) -> float:
        """Thermal noise kTB plus receiver noise figure (Unit 1)."""
        return -174.0 + 10.0 * np.log10(self.bandwidth_hz) + self.noise_figure_db


DEFAULT = SimConfig()

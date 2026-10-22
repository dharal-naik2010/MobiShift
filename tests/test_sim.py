"""Sanity checks from the implementation plan. Run: python -m pytest -q"""
from pathlib import Path

import numpy as np
import pytest

from sim.channel import hex_sites, measure, pathloss_db, sinr_db
from sim.config import DEFAULT
from sim.handover import OTHER, RLF_TYPES, TOO_EARLY, TOO_LATE, WRONG_CELL, classify_rlf, run_a3
from sim.kpi import summarize, throughput_bps
from sim.mobility import MOBILITY, random_direction
from sim.run import reproduce_prototype, simulate_mobility


def test_layout_has_19_sites():
    assert hex_sites(DEFAULT).shape == (19, 2)


def test_pathloss_at_500m():
    assert abs(pathloss_db(500.0, DEFAULT) - 116.78) < 0.01


def test_noise_floor():
    assert abs(DEFAULT.noise_dbm - (-95.0)) < 0.01


def test_cell_centre_sinr_is_high():
    sites = hex_sites(DEFAULT)
    ue = np.array([50.0, 0.0])                       # 50 m from the centre site, no shadowing
    rx = DEFAULT.tx_power_dbm - pathloss_db(np.linalg.norm(sites - ue, axis=1), DEFAULT)
    assert sinr_db(rx[None, None], DEFAULT)[0, 0, 0] > 10


def _kpis(speed, hys, ttt, seed=7):
    rng = np.random.default_rng(seed)
    traj = random_direction(speed, 30, 60, DEFAULT, rng)
    meas, filt = measure(traj, hex_sites(DEFAULT), DEFAULT, rng)
    return summarize(run_a3(meas, filt, hys, ttt, DEFAULT), 30, meas.shape[1], DEFAULT)


def test_same_seed_same_result():
    assert _kpis(60, 3, 0.32) == _kpis(60, 3, 0.32)


def test_longer_ttt_more_rlf_at_high_speed():
    assert _kpis(120, 4, 0.64)["rlf_per_min"] > _kpis(120, 1, 0.04)["rlf_per_min"]


def test_smaller_hys_more_pingpong():
    assert _kpis(30, 1, 0.04)["pingpong_ratio"] > _kpis(30, 4, 0.64)["pingpong_ratio"]


def test_reproduces_review1_prototype(capsys):
    ref = np.load(Path(__file__).parents[1] / "sim" / "prototype_results.npy", allow_pickle=True).item()
    res = reproduce_prototype()
    assert all(np.allclose(res[k], ref[k]) for k in ref)


# ---------------------------------------------------------------- mobility models
SPEED_RANGES = {"pedestrian": (3, 6), "vehicular": (20, 60), "highway": (80, 120)}


@pytest.mark.parametrize("name", list(MOBILITY))
def test_mobility_speed_and_area(name):
    traj = MOBILITY[name](20, 120, DEFAULT, np.random.default_rng(3))
    assert traj.shape == (20, int(120 / DEFAULT.dt_s), 2)
    speed = np.linalg.norm(np.diff(traj, axis=1), axis=-1) / DEFAULT.dt_s * 3.6
    lo, hi = SPEED_RANGES[name]
    assert speed.max() <= hi * 1.001
    if name == "highway":                            # Gauss-Markov never stops or crawls
        assert speed.min() >= lo * 0.999
    else:                                            # pauses and corners allowed, mean in range
        assert lo * 0.5 <= speed.mean() <= hi
    assert np.linalg.norm(traj, axis=-1).max() < 1.6 * DEFAULT.isd_m   # stays inside the layout


def test_manhattan_moves_along_streets():
    traj = MOBILITY["vehicular"](10, 60, DEFAULT, np.random.default_rng(4))
    step = np.abs(np.diff(traj, axis=1))
    # away from junctions every step is purely east-west or north-south
    assert np.mean(np.minimum(step[..., 0], step[..., 1]) < 1e-6) > 0.95


# ---------------------------------------------------------------- RLF classification
def test_classify_rlf_cases():
    cfg = DEFAULT
    ho = (10.0, 1, 2)                                # at t = 10 s the user moved 1 -> 2
    assert classify_rlf(2, 1, ho, 11.5, cfg) == TOO_EARLY     # back to the old cell soon after
    assert classify_rlf(2, 5, ho, 11.5, cfg) == WRONG_CELL    # to a third cell soon after
    assert classify_rlf(2, 5, ho, 30.0, cfg) == TOO_LATE      # long after: HO came too late
    assert classify_rlf(2, 5, None, 30.0, cfg) == TOO_LATE
    assert classify_rlf(2, 2, ho, 11.5, cfg) == OTHER         # same cell: coverage dip


def test_every_rlf_has_exactly_one_type():
    rng = np.random.default_rng(5)
    _, meas, filt = simulate_mobility("highway", 30, 60, DEFAULT, rng)
    ev = run_a3(meas, filt, 4, 0.64, DEFAULT)
    k = summarize(ev, 30, meas.shape[1], DEFAULT)
    assert len(ev.rlfs) > 0
    assert all(r[4] in RLF_TYPES for r in ev.rlfs)
    assert np.isclose(sum(k[f"{t}_per_min"] for t in RLF_TYPES), k["rlf_per_min"])


# ---------------------------------------------------------------- throughput
def test_throughput_centre_higher_than_edge():
    sites = hex_sites(DEFAULT)

    def sinr_at(pos):
        rx = DEFAULT.tx_power_dbm - pathloss_db(np.linalg.norm(sites - pos, axis=1), DEFAULT)
        return sinr_db(rx[None, None], DEFAULT)[0, 0, 0]

    centre, edge = sinr_at(np.array([50.0, 0.0])), sinr_at(np.array([240.0, 0.0]))
    assert throughput_bps(np.array(centre), DEFAULT) > throughput_bps(np.array(edge), DEFAULT)
    assert throughput_bps(np.array(DEFAULT.qout_db - 1), DEFAULT) == 0   # out of sync -> no data

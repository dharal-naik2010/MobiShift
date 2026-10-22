"""Sanity checks from the implementation plan. Run: python -m pytest -q"""
from pathlib import Path

import numpy as np

from sim.channel import hex_sites, measure, pathloss_db, sinr_db
from sim.config import DEFAULT
from sim.handover import run_a3
from sim.kpi import summarize
from sim.mobility import random_direction
from sim.run import reproduce_prototype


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

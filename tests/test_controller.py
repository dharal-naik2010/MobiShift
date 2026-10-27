"""Phase 3 checks: the engine matches run_a3, online features match the dataset, policies behave."""
import numpy as np
import pandas as pd
import pytest

from controller.engine import run_policy
from controller.mobishift import Policy
from features.build_dataset import add_sim_features
from features.schema import SIM_FEATURES
from models.predictor import StubPredictor
from sim.config import DEFAULT
from sim.handover import run_a3
from sim.logger import build_log
from sim.run import simulate_mobility


@pytest.fixture(scope="module")
def channel():
    rng = np.random.default_rng(21)
    return simulate_mobility("vehicular", 12, 90, DEFAULT, rng)


@pytest.mark.parametrize("hys,ttt", [(5.0, 0.08), (2.0, 0.32)])
def test_engine_with_fixed_policy_equals_run_a3(channel, hys, ttt):
    traj, meas, filt = channel
    a = run_a3(meas, filt, hys, ttt, DEFAULT)
    b = run_policy(meas, filt, traj, Policy((hys, ttt)), DEFAULT)
    assert sorted(a.handovers) == sorted(b.handovers)
    assert sorted(a.rlfs) == sorted(b.rlfs)
    assert (a.serving == b.serving).all()


class Recorder:
    """Records the online feature rows the engine passes to a predictor."""
    threshold = 1.0

    def __init__(self):
        self.rows = []

    def predict_proba(self, X):
        self.rows.append(X.copy())
        return np.zeros(len(X))


def test_online_features_match_offline_dataset(channel):
    traj, meas, filt = channel
    rec = Recorder()
    ev = run_policy(meas, filt, traj, Policy((5.0, 0.08), predictor=rec, warmup_s=0.0), DEFAULT)
    online = np.stack(rec.rows, axis=1).reshape(-1, len(SIM_FEATURES))       # (n*steps, F), user-major
    log = build_log(traj, filt, ev, DEFAULT)
    log["traj_id"] = log["ue_id"].astype(int)
    offline = add_sim_features(log.sort_values(["traj_id", "t"], ignore_index=True))
    keep = (offline["t"] >= 1.0 - 1e-6).to_numpy()                           # as in the dataset
    np.testing.assert_allclose(online[keep], offline.loc[keep, SIM_FEATURES].to_numpy(), atol=1e-3)


def test_stub_predictor_changes_nothing(channel):
    traj, meas, filt = channel
    a = run_policy(meas, filt, traj, Policy((5.0, 0.08)), DEFAULT)
    b = run_policy(meas, filt, traj, Policy((5.0, 0.08), predictor=StubPredictor()), DEFAULT)
    assert a.handovers == b.handovers and a.rlfs == b.rlfs


class Always:
    threshold = 0.5

    def predict_proba(self, X):
        return np.ones(len(X))


def test_early_handover_and_guard(channel):
    traj, meas, filt = channel
    base = run_policy(meas, filt, traj, Policy((5.0, 0.08)), DEFAULT)
    early = run_policy(meas, filt, traj, Policy((5.0, 0.08), predictor=Always()), DEFAULT)
    assert early.decisions["early_ho"] > 0
    assert len(early.handovers) > len(base.handovers)
    guarded = run_policy(meas, filt, traj, Policy((5.0, 0.08), predictor=Always(), guard_s=2.0), DEFAULT)
    n_pp = lambda ev: sum(h[4] for h in ev.handovers)
    assert n_pp(guarded) < n_pp(early)


def test_speed_classes():
    p = Policy((5.0, 0.08), per_class={"pedestrian": (3, 0.04), "vehicular": (5, 0.04), "highway": (7, 0.04)})
    state = {"serving": np.zeros(3, int), "speed": np.array([4.0, 40.0, 100.0]), "t": 5.0}
    out = p.decide(state)
    assert out["hys"].tolist() == [3, 5, 7]

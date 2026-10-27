"""Checks for the Phase 2 dataset: labels, no future leakage, splits, windows, real-trace parsing."""
import numpy as np
import pandas as pd

from features.build_dataset import add_sim_features, add_target_rank
from features.common import add_future_labels, assign_splits, make_windows
from features.real_traces import add_real_features, load_trace, split_stretches
from features.schema import SIM_FEATURES
from sim.config import DEFAULT
from sim.handover import run_a3
from sim.logger import build_log
from sim.run import simulate_mobility


def _toy(times, events, to, group=0):
    return pd.DataFrame({"g": group, "t": times, "ho_event": events, "ho_to": to})


def test_future_labels_window_and_target():
    df = _toy([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
              [0, 0, 0, 1, 0, 0, 1],
              [-1, -1, -1, 7, -1, -1, 9])
    df = add_future_labels(df, "g", horizon_s=1.0)
    # t=2.0 is exactly 1.0 s before the event at t=3.0, so it is inside the horizon
    assert df["ho_next"].tolist() == [0, 1, 1, 1, 1, 1, 1]
    assert df["target_cell"].tolist() == [-1, 7, 7, 7, 9, 9, 9]
    assert np.allclose(df["time_to_ho"].fillna(-1), [-1, 1.0, 0.5, 0.0, 1.0, 0.5, 0.0])


def test_future_labels_do_not_cross_trajectories():
    df = pd.concat([_toy([0.0, 0.5], [0, 0], [-1, -1], group=0),
                    _toy([0.0, 0.5], [1, 0], [3, -1], group=1)], ignore_index=True)
    df = add_future_labels(df, "g", horizon_s=1.0)
    assert df["ho_next"].tolist() == [0, 0, 1, 0]


def _sim_log(seed=11):
    rng = np.random.default_rng(seed)
    traj, meas, filt = simulate_mobility("vehicular", 6, 60, DEFAULT, rng)
    log = build_log(traj, filt, run_a3(meas, filt, 5, 0.08, DEFAULT), DEFAULT)
    log["traj_id"] = log["ue_id"].astype(int)
    return log.sort_values(["traj_id", "t"], ignore_index=True)


def test_logger_serving_changes_after_ho_event():
    log = _sim_log()
    assert log["ho_event"].sum() > 0
    nxt = log.groupby("traj_id")["serving_cell"].shift(-1)
    rows = log["ho_event"] == 1
    assert (nxt[rows].dropna() == log.loc[rows, "ho_to"][nxt[rows].notna()]).all()


def test_features_use_no_future_rows():
    log = _sim_log()
    full = add_sim_features(log.copy())
    cut = log.groupby("traj_id").head(300)                       # drop each trajectory's future
    part = add_sim_features(cut.copy().reset_index(drop=True))
    a = full.groupby("traj_id").head(300).reset_index(drop=True)[SIM_FEATURES]
    pd.testing.assert_frame_equal(a, part[SIM_FEATURES], check_dtype=False)


def test_target_rank_matches_neighbours():
    log = add_future_labels(add_sim_features(_sim_log()), "traj_id", 1.0)
    log = add_target_rank(log)
    r0 = log[log["target_rank"] == 0]
    assert (r0["target_cell"] == r0["nbr1_id"]).all()
    assert ((log["target_rank"] == -1) == (log["ho_next"] == 0)).all()


def test_splits_keep_trajectories_whole():
    df = pd.DataFrame({"traj": np.repeat(np.arange(40), 5), "mob": np.repeat(["a", "b"], 100)})
    df = assign_splits(df, "traj", "mob", seed=1)
    assert df.groupby("traj")["split"].nunique().max() == 1
    counts = df.drop_duplicates("traj").groupby(["mob", "split"]).size()
    assert counts[("a", "train")] == 14 and counts[("a", "val")] == 3 and counts[("a", "test")] == 3


def test_windows_align_with_last_row():
    df = pd.DataFrame({"traj": [0] * 5 + [1] * 2, "f": np.arange(7.0), "ho_next": [0, 0, 1, 0, 1, 1, 1]})
    X, y, idx = make_windows(df, ["f"], "traj", steps=3)
    assert X.shape == (3, 3, 1)                                  # trajectory 1 is too short
    assert X[:, -1, 0].tolist() == [2.0, 3.0, 4.0]
    assert y["ho_next"].tolist() == [1, 0, 1]
    assert idx.tolist() == [2, 3, 4]
    keep = np.array([0, 0, 1, 0, 1, 1, 1], bool)                  # subsample by last row
    X, y, idx = make_windows(df, ["f"], "traj", steps=3, keep=keep)
    assert idx.tolist() == [2, 4] and X[:, -1, 0].tolist() == [2.0, 4.0]


def test_real_trace_parsing(tmp_path):
    rows = [  # Timestamp, NetworkMode, RAWCELLID, RSRP
        ("2019.12.01_10.00.00", "LTE", 100, -90), ("2019.12.01_10.00.00", "LTE", 100, -91),  # duplicate ts
        ("2019.12.01_10.00.01", "LTE", 100, -95), ("2019.12.01_10.00.02", "5G", 101, -92),   # handover
        ("2019.12.01_10.00.03", "HSPA+", 9, -80),                                            # 3G: ends stretch
        ("2019.12.01_10.00.04", "LTE", 101, -200),                                           # invalid RSRP
        ("2019.12.01_10.00.05", "LTE", 101, -88),
    ]
    csv = tmp_path / "trace.csv"
    pd.DataFrame([{"Timestamp": ts, "NetworkMode": m, "RAWCELLID": c, "RSRP": r, "RSRQ": -10,
                   "SNR": "-", "Speed": 30} for ts, m, c, r in rows]).to_csv(csv, index=False)
    d = split_stretches(load_trace(csv), trace_id=0)
    assert len(d) == 4 and d["stretch_id"].nunique() == 2
    d = add_real_features(d.reset_index(drop=True))
    first = d[d["stretch_id"] == d["stretch_id"].min()]
    assert first["ho_event"].tolist() == [0, 1, 0] and first["ho_to"].iloc[1] == 101

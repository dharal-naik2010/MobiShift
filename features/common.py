"""Labelling, splitting and windowing shared by the simulated and real datasets."""
import numpy as np
import pandas as pd


def add_future_labels(df: pd.DataFrame, group: str, horizon_s: float,
                      event_col: str = "ho_event", to_col: str = "ho_to") -> pd.DataFrame:
    """Label each row with the first event at or after it, within `horizon_s`.

    An event logged on a row executes at the end of that step, so it is still in the future
    for that row's measurements (time_to_ho = 0). Adds ho_next (0/1), target_cell (or -1)
    and time_to_ho (s, NaN if none). `df` must be sorted by (group, t).
    """
    ev = df[event_col].astype(bool)
    g = df[group]
    ev_time = df["t"].where(ev)
    ev_to = df[to_col].where(ev)
    # time / target of the first event at this or a later row of the same group
    next_time = ev_time.groupby(g).bfill()
    next_to = ev_to.groupby(g).bfill()
    dt = next_time - df["t"]
    hit = dt <= horizon_s + 1e-6
    df["ho_next"] = hit.astype(np.int8)
    df["target_cell"] = np.where(hit, next_to, -1).astype(np.int16)
    df["time_to_ho"] = dt.where(hit).astype(np.float32)
    return df


def assign_splits(df: pd.DataFrame, traj_col: str, strata_col: str | None = None,
                  fractions=(0.70, 0.15, 0.15), seed: int = 0) -> pd.DataFrame:
    """Split whole trajectories (never single rows) into train / val / test.

    With `strata_col`, each stratum (e.g. mobility type) is split separately so every split
    has the same mix.
    """
    rng = np.random.default_rng(seed)
    trajs = df[[traj_col] + ([strata_col] if strata_col else [])].drop_duplicates(traj_col)
    groups = trajs.groupby(strata_col)[traj_col] if strata_col else [(None, trajs[traj_col])]
    split_of = {}
    for _, ids in groups:
        ids = rng.permutation(ids.to_numpy())
        n_train = int(round(fractions[0] * len(ids)))
        n_val = int(round(fractions[1] * len(ids)))
        for i, tid in enumerate(ids):
            split_of[tid] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    df["split"] = df[traj_col].map(split_of)
    return df


def make_windows(df: pd.DataFrame, features: list[str], traj_col: str,
                 steps: int, label_cols=("ho_next",), keep=None):
    """Sliding windows of the last `steps` rows per trajectory, for sequence models.

    Returns X (n, steps, n_features), a dict with one array per label column, and the
    positional row index (into `df`) of the last row of each window. Trajectories shorter than
    `steps` give no windows. `keep`, if given, is a boolean array over `df` rows: only windows
    whose last row is kept are returned (used to subsample training windows).
    """
    xs, idx, ys = [], [], {c: [] for c in label_cols}
    pos = np.arange(len(df))
    keep = np.ones(len(df), bool) if keep is None else np.asarray(keep, bool)
    for _, rows in df.groupby(traj_col, sort=False).indices.items():
        if len(rows) < steps:
            continue
        a = df.iloc[rows][features].to_numpy(np.float32)
        last = rows[steps - 1:]
        k = keep[last]
        w = np.lib.stride_tricks.sliding_window_view(a, steps, axis=0).transpose(0, 2, 1)
        xs.append(w[k])
        idx.append(pos[last][k])
        for c in label_cols:
            ys[c].append(df[c].to_numpy()[last][k])
    if not xs:
        return np.empty((0, steps, len(features)), np.float32), {c: np.empty(0) for c in label_cols}, np.empty(0, int)
    return np.concatenate(xs), {c: np.concatenate(v) for c, v in ys.items()}, np.concatenate(idx)

"""Process the Raca et al. (MMSys 2020) 5G driving traces into a labelled dataset.

  python -m features.real_traces

Each CSV is one drive logged by G-NetTrack Pro about once per second. We keep stretches on
LTE or 5G NSA (LTE-anchored, so the cell is the LTE anchor); a drop to 3G/2G ends a stretch, since
inter-RAT handover is out of scope. A change of RAWCELLID (the full E-UTRAN cell identity,
eNB id × 256 + local cell id) inside a stretch is a handover. CellID alone is only the local
cell id and would miss handovers between eNBs that reuse it. Only the serving cell is logged (no neighbour RSRP), so the feature set is smaller
than in simulation and the horizon is 2 s.

Writes data/real/raca_processed.parquet and results/dataset_summary_real.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features.common import add_future_labels, assign_splits
from features.schema import HORIZON_REAL_S, REAL_FEATURES

ROOT = Path(__file__).parents[1]
RAW = ROOT / "data" / "raw" / "raca5g" / "5Gdataset-master" / "5G-production-dataset"
OUT = ROOT / "data" / "real"
KEEP_MODES = {"LTE", "5G"}
MAX_GAP_S = 5.0                      # a longer gap in logging ends a stretch
RSRP_VALID = (-140.0, -44.0)         # 3GPP reporting range; G-NetTrack logs -200 for "none"


def load_trace(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, na_values=["-"])
    d["ts"] = pd.to_datetime(d["Timestamp"], format="%Y.%m.%d_%H.%M.%S")
    d = d.drop_duplicates("ts", keep="last").sort_values("ts", ignore_index=True)
    out = pd.DataFrame({
        "ts": d["ts"],
        "mode": d["NetworkMode"].astype(str),
        "cell": pd.to_numeric(d["RAWCELLID"], errors="coerce"),   # full ECI: eNB id × 256 + cell
        "rsrp": pd.to_numeric(d["RSRP"], errors="coerce"),
        "rsrq": pd.to_numeric(d["RSRQ"], errors="coerce"),
        "snr": pd.to_numeric(d["SNR"], errors="coerce"),
        "speed": pd.to_numeric(d["Speed"], errors="coerce"),
    })
    out.loc[~out["rsrp"].between(*RSRP_VALID), "rsrp"] = np.nan
    return out


def split_stretches(d: pd.DataFrame, trace_id: int) -> pd.DataFrame:
    """Keep LTE/5G rows with a valid RSRP and cell; number the continuous stretches."""
    ok = d["mode"].isin(KEEP_MODES) & d["rsrp"].notna() & d["cell"].notna()
    gap = d["ts"].diff().dt.total_seconds().fillna(0) > MAX_GAP_S
    new = (ok & (~ok.shift(1, fill_value=False) | gap))
    d = d.assign(stretch=new.cumsum())[ok].copy()
    d["stretch_id"] = trace_id * 1000 + d["stretch"]
    d["t"] = (d["ts"] - d.groupby("stretch_id")["ts"].transform("first")).dt.total_seconds()
    return d.drop(columns="stretch")


def add_real_features(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("stretch_id", sort=False)
    d["rsrq"] = g["rsrq"].ffill()
    d["snr"] = g["snr"].ffill()
    for k in (1, 2, 4):
        d[f"d_rsrp_{k}"] = d["rsrp"] - g["rsrp"].shift(k)
    changed = (d["cell"] != g["cell"].shift(1)).astype(int)
    d["ho_event"] = (d["cell"] != g["cell"].shift(-1)) & g["cell"].shift(-1).notna()
    d["ho_event"] = d["ho_event"].astype(np.int8)     # cell changes after this row
    d["ho_to"] = g["cell"].shift(-1).where(d["ho_event"] == 1, -1)
    stint = changed.groupby(d["stretch_id"]).cumsum()
    d["time_in_cell"] = d.groupby(["stretch_id", stint])["t"].transform(lambda t: t - t.iloc[0])
    # handovers that completed in the previous 60 s (cell changes up to and including this row)
    d["ho_count_60s"] = 0.0
    for _, idx in g.groups.items():
        s = d.loc[idx]
        past = changed.loc[idx].where(s["t"] > 0, 0).astype(float)
        d.loc[idx, "ho_count_60s"] = past.set_axis(s["ts"]).rolling("60s").sum().to_numpy()
    return d


def build(min_stretch_s: float = 30.0) -> tuple[pd.DataFrame, dict]:
    files = sorted(RAW.glob("*/Driving/**/*.csv"))
    if not files:
        raise SystemExit(f"No traces under {RAW}. See README for the download step.")
    parts = []
    for i, f in enumerate(files):
        d = split_stretches(load_trace(f), i)
        d["trace"] = i
        d["app"] = f.relative_to(RAW).parts[0]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    dur = df.groupby("stretch_id")["t"].transform("max")
    df = df[dur >= min_stretch_s].sort_values(["stretch_id", "t"], ignore_index=True)
    df = add_real_features(df)
    df["ho_to"] = df["ho_to"].fillna(-1)
    df = add_future_labels(df, "stretch_id", HORIZON_REAL_S)
    df = df.dropna(subset=["d_rsrp_4"]).reset_index(drop=True)     # first rows of each stretch
    df = assign_splits(df, "trace", seed=0)                         # whole drives per split
    df[REAL_FEATURES] = df[REAL_FEATURES].astype(np.float32)
    meta = {"source": "Raca et al., MMSys 2020 (uccmisl/5Gdataset), Driving traces",
            "kept_modes": sorted(KEEP_MODES), "horizon_s": HORIZON_REAL_S, "features": REAL_FEATURES,
            "summary": {
                "traces": int(df["trace"].nunique()), "stretches": int(df["stretch_id"].nunique()),
                "rows": len(df), "handovers": int(df["ho_event"].sum()),
                "positive_rate": round(float(df["ho_next"].mean()), 4),
                "median_sample_gap_s": float(df.groupby("stretch_id")["t"].diff().median()),
                "by_split": {sp: {"traces": int(g["trace"].nunique()), "rows": len(g),
                                  "handovers": int(g["ho_event"].sum()),
                                  "positive_rate": round(float(g["ho_next"].mean()), 4)}
                             for sp, g in df.groupby("split")}}}
    return df, meta


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter).parse_args()
    df, meta = build()
    OUT.mkdir(parents=True, exist_ok=True)
    keep = ["trace", "app", "stretch_id", "ts", "t", "mode", "cell", *REAL_FEATURES,
            "ho_event", "ho_to", "ho_next", "target_cell", "time_to_ho", "split"]
    df[keep].to_parquet(OUT / "raca_processed.parquet", index=False)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (ROOT / "results" / "dataset_summary_real.json").write_text(json.dumps(meta, indent=2, default=str))
    s = meta["summary"]
    print(f"{s['rows']:,} rows from {s['traces']} drives ({s['stretches']} LTE/5G stretches), "
          f"{s['handovers']} handovers, median sample gap {s['median_sample_gap_s']:g} s")
    print(f"positive rate (HO within {HORIZON_REAL_S:g} s): {100 * s['positive_rate']:.2f} %")
    for sp, v in s["by_split"].items():
        print(f"  {sp:5s}: {v['traces']:2d} drives, {v['rows']:>6,} rows, {v['handovers']:4d} HOs, "
              f"{100 * v['positive_rate']:.2f} % positive")


if __name__ == "__main__":
    main()

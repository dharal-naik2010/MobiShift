"""Train and compare handover predictors (the model ladder).

  python -m models.train_classic --data sim     # simulated dataset (data/generated)
  python -m models.train_classic --data real    # real 5G traces (data/real)

Models: a one-feature rule baseline, Logistic Regression, Random Forest, XGBoost.
Each predicts "handover within the horizon". The decision threshold of every model is the
one that maximises F1 on the validation split; all reported numbers are on the test split.
The model with the best validation F1 is saved as the deployable predictor.
On simulated data a second XGBoost model predicts which neighbour the handover goes to.

Outputs: results/models_{data}.csv / .json, models/saved/{data}_*.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features.schema import HORIZON_REAL_S, HORIZON_S, REAL_FEATURES, SIM_FEATURES

ROOT = Path(__file__).parents[1]
SAVED = ROOT / "models" / "saved"
RESULTS = ROOT / "results"
SEED = 0


# ---------------------------------------------------------------- data
def load(data: str):
    if data == "sim":
        d = ROOT / "data" / "generated"
        parts = {sp: pd.read_parquet(d / f"{sp}.parquet") for sp in ("train", "val", "test")}
        return parts, SIM_FEATURES, "traj_id", HORIZON_S, "margin1"
    df = pd.read_parquet(ROOT / "data" / "real" / "raca_processed.parquet")
    parts = {sp: g.reset_index(drop=True) for sp, g in df.groupby("split")}
    return parts, REAL_FEATURES, "stretch_id", HORIZON_REAL_S, "rsrp"


# ---------------------------------------------------------------- models
class RuleBaseline:
    """Threshold on one feature: best-neighbour margin (sim) or low serving RSRP (real)."""

    def __init__(self, feature: str, sign: float):
        self.feature, self.sign = feature, sign

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        s = self.sign * X[self.feature].to_numpy()
        return np.c_[-s, s]                      # column 1 is the score; threshold tuned later


def make_models(features, y_train, rule_feature):
    pos = y_train.mean()
    sign = 1.0 if rule_feature == "margin1" else -1.0          # high margin / low RSRP -> HO
    return {
        "rule": RuleBaseline(rule_feature, sign),
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEED)),
        "random_forest": RandomForestClassifier(
            n_estimators=150, max_depth=14, min_samples_leaf=50, max_samples=0.3,
            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
        "xgboost": xgb.XGBClassifier(
            n_estimators=600, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=(1 - pos) / pos, tree_method="hist", eval_metric="aucpr",
            early_stopping_rounds=40, n_jobs=-1, random_state=SEED),
    }


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i])


# ---------------------------------------------------------------- metrics
def event_metrics(df: pd.DataFrame, pred: np.ndarray, group: str) -> dict:
    """Per real handover: was it flagged at least once in its horizon window, and how early?"""
    pos = df["ho_next"].to_numpy() == 1
    ev = pd.DataFrame({
        "g": df[group].to_numpy()[pos],
        "ev_t": np.round((df["t"].to_numpy() + df["time_to_ho"].to_numpy())[pos], 1),
        "hit": pred[pos].astype(bool),
        "lead": np.where(pred[pos], df["time_to_ho"].to_numpy()[pos], np.nan),
    })
    per = ev.groupby(["g", "ev_t"]).agg(hit=("hit", "any"), lead=("lead", "max"))
    return {"handovers": len(per), "detection_rate": float(per["hit"].mean()),
            "mean_lead_s": float(per["lead"].mean())}


def evaluate(name, model, parts, features, group, extra_cols=()):
    Xv, yv = parts["val"][features], parts["val"]["ho_next"].to_numpy()
    thr = best_threshold(yv, model.predict_proba(Xv)[:, 1])
    test = parts["test"]
    Xt, yt = test[features], test["ho_next"].to_numpy()
    t0 = time.perf_counter()
    p = model.predict_proba(Xt)[:, 1]
    us = (time.perf_counter() - t0) / len(Xt) * 1e6
    pred = (p >= thr).astype(int)
    row = {"model": name, "threshold": thr,
           "precision": precision_score(yt, pred), "recall": recall_score(yt, pred),
           "f1": f1_score(yt, pred), "val_f1": f1_score(yv, model.predict_proba(Xv)[:, 1] >= thr),
           "pr_auc": average_precision_score(yt, p), "roc_auc": roc_auc_score(yt, p),
           **event_metrics(test, pred, group), "inference_us_per_sample": us}
    for col in extra_cols:                                       # e.g. F1 per mobility type
        for k, g in test.groupby(col, observed=True):
            m = (test[col] == k).to_numpy()
            row[f"f1_{k}"] = f1_score(yt[m], pred[m])
    return row


# ---------------------------------------------------------------- target cell (sim only)
def train_target_model(parts):
    tr = parts["train"][parts["train"]["ho_next"] == 1]
    va = parts["val"][parts["val"]["ho_next"] == 1]
    te = parts["test"][parts["test"]["ho_next"] == 1]
    m = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.8,
                          colsample_bytree=0.8, objective="multi:softprob", num_class=4,
                          tree_method="hist", early_stopping_rounds=30, n_jobs=-1, random_state=SEED)
    m.fit(tr[SIM_FEATURES], tr["target_rank"], eval_set=[(va[SIM_FEATURES], va["target_rank"])], verbose=False)
    pred = m.predict(te[SIM_FEATURES])
    acc = float((pred == te["target_rank"]).mean())
    base = float((te["target_rank"] == 0).mean())                # always "strongest neighbour"
    per = {mob: {"model": float((pred[(te["mobility"] == mob).to_numpy()] == g["target_rank"]).mean()),
                 "strongest_neighbour": float((g["target_rank"] == 0).mean())}
           for mob, g in te.groupby("mobility", observed=True)}
    return m, {"accuracy": acc, "strongest_neighbour_baseline": base, "by_mobility": per}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", choices=["sim", "real"], default="sim")
    a = ap.parse_args()

    parts, features, group, horizon, rule_feature = load(a.data)
    Xtr, ytr = parts["train"][features], parts["train"]["ho_next"].to_numpy()
    extra = ("mobility",) if a.data == "sim" else ()
    SAVED.mkdir(parents=True, exist_ok=True)
    rows, fitted = [], {}
    for name, model in make_models(features, ytr, rule_feature).items():
        t0 = time.time()
        if name == "xgboost":
            model.fit(Xtr, ytr, eval_set=[(parts["val"][features], parts["val"]["ho_next"])], verbose=False)
        else:
            model.fit(Xtr, ytr)
        row = evaluate(name, model, parts, features, group, extra)
        row["train_s"] = time.time() - t0
        rows.append(row)
        fitted[name] = model
        print(f"{name:14s} F1 {row['f1']:.3f}  P {row['precision']:.3f}  R {row['recall']:.3f}  "
              f"PR-AUC {row['pr_auc']:.3f}  detected {100 * row['detection_rate']:.1f} % of HOs, "
              f"lead {row['mean_lead_s']:.2f} s  ({row['train_s']:.0f} s)")

    res = pd.DataFrame(rows)
    res.round(4).to_csv(RESULTS / f"models_{a.data}.csv", index=False)
    best = res.loc[res["val_f1"].idxmax()]                       # chosen on validation, not test
    model = fitted[best["model"]]
    if best["model"] == "xgboost":
        model.save_model(SAVED / f"{a.data}_ho.json")
        path = f"{a.data}_ho.json"
    else:
        joblib.dump(model, SAVED / f"{a.data}_ho.joblib")
        path = f"{a.data}_ho.joblib"
    # test-set probabilities of the deployed model, so models/train_gru.py can compare on the same
    # rows without loading XGBoost next to PyTorch (their OpenMP runtimes clash on macOS)
    np.save(SAVED / f"{a.data}_test_proba.npy",
            model.predict_proba(parts["test"][features])[:, 1].astype(np.float32))
    summary = {"data": a.data, "horizon_s": horizon, "features": features,
               "best_model": best["model"], "threshold": float(best["threshold"]), "model_file": path,
               "results": res.round(4).to_dict(orient="records")}
    if a.data == "sim":
        tm, tinfo = train_target_model(parts)
        tm.save_model(SAVED / "sim_target.json")
        summary["target_model"] = {"model_file": "sim_target.json", **tinfo}
        print(f"target cell: model {100 * tinfo['accuracy']:.1f} % vs strongest neighbour "
              f"{100 * tinfo['strongest_neighbour_baseline']:.1f} %")
    (SAVED / f"{a.data}_meta.json").write_text(json.dumps(summary, indent=2))
    (RESULTS / f"models_{a.data}.json").write_text(json.dumps(summary, indent=2))
    print(f"best on validation: {best['model']} (threshold {best['threshold']:.3f}) -> models/saved/{path}")


if __name__ == "__main__":
    main()

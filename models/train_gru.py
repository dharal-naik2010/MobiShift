"""Train the GRU predictor (the deep rung of the model ladder).

  python -m models.train_gru --data sim     # windows of 20 steps (2 s) of the 17 features
  python -m models.train_gru --data real    # windows of 8 samples (~8 s) of the 9 features

Two GRU layers (64 units) read the window; a small head on the last hidden state gives the
probability of a handover within the horizon. As for the classic models, the threshold is
the F1-optimal one on validation and every reported number is on test. For a fair comparison
the deployed classic model is scored on exactly the same test rows (rows with a full window of
history), using its test probabilities saved by train_classic.py. (Loading XGBoost in this
process would clash with PyTorch's OpenMP runtime on macOS.)

Simulated training uses every positive window and 1 in 8 negative windows (keeps memory
small); validation and test use every window. Outputs: models/saved/{data}_gru.pt,
results/models_{data}_gru.json, and a "gru" row appended to results/models_{data}.csv.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn

from features.common import make_windows
from features.schema import WINDOW_STEPS
from models.train_classic import best_threshold, event_metrics, load

ROOT = Path(__file__).parents[1]
SAVED = ROOT / "models" / "saved"
RESULTS = ROOT / "results"
SEED = 0
STEPS = {"sim": WINDOW_STEPS, "real": 8}
NEG_KEEP = {"sim": 1 / 8, "real": 1.0}


class GRUNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                        # x: (batch, steps, features) -> logits (batch,)
        out, _ = self.gru(x)
        return self.head(out[:, -1]).squeeze(-1)


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def predict(net: GRUNet, X: np.ndarray, mean, std, dev, batch: int = 8192) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy((X[i:i + batch] - mean) / std).to(dev)
        out.append(torch.sigmoid(net(xb)).float().cpu().numpy())
    return np.concatenate(out)


def train(Xtr, ytr, Xva, yva, mean, std, epochs: int, dev) -> tuple[GRUNet, list]:
    torch.manual_seed(SEED)
    net = GRUNet(Xtr.shape[2]).to(dev)
    pos = ytr.mean()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((1 - pos) / pos), dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    Xn = torch.from_numpy((Xtr - mean) / std)
    yt = torch.from_numpy(ytr.astype(np.float32))
    g = torch.Generator().manual_seed(SEED)
    best, best_state, history, patience = -1.0, None, [], 0
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        perm = torch.randperm(len(Xn), generator=g)
        total = 0.0
        for i in range(0, len(perm), 1024):
            b = perm[i:i + 1024]
            xb, yb = Xn[b].to(dev), yt[b].to(dev)
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        ap = average_precision_score(yva, predict(net, Xva, mean, std, dev))
        history.append({"epoch": ep + 1, "train_loss": total / len(perm), "val_pr_auc": ap})
        print(f"  epoch {ep + 1}: loss {total / len(perm):.4f}  val PR-AUC {ap:.4f}  ({time.time() - t0:.0f} s)", flush=True)
        if ap > best:
            best, patience = ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            patience += 1
            if patience >= 2:
                break
    net.load_state_dict(best_state)
    return net, history


def scores(name, y, p, thr, test, idx, group):
    pred = (p >= thr).astype(int)
    return {"model": name, "threshold": float(thr), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            **event_metrics(test.iloc[idx], pred, group)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", choices=["sim", "real"], default="sim")
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    t_start = time.time()
    np.random.seed(SEED)

    parts, features, group, horizon, _ = load(a.data)
    steps, dev = STEPS[a.data], device()
    rng = np.random.default_rng(SEED)
    tr = parts["train"]
    keep = (tr["ho_next"].to_numpy() == 1) | (rng.random(len(tr)) < NEG_KEEP[a.data])
    Xtr, ytr, _ = make_windows(tr, features, group, steps, keep=keep)
    Xva, yva, _ = make_windows(parts["val"], features, group, steps)
    Xte, yte, ite = make_windows(parts["test"], features, group, steps)
    ytr, yva, yte = ytr["ho_next"], yva["ho_next"], yte["ho_next"]
    mean = Xtr.reshape(-1, Xtr.shape[2]).mean(0).astype(np.float32)
    std = (Xtr.reshape(-1, Xtr.shape[2]).std(0) + 1e-6).astype(np.float32)
    print(f"{a.data}: {len(Xtr):,} train / {len(Xva):,} val / {len(Xte):,} test windows of {steps} steps "
          f"({100 * ytr.mean():.1f} % positive in train), device {dev}")

    t0 = time.time()
    net, history = train(Xtr, ytr, Xva, yva, mean, std, a.epochs, dev)
    train_s = time.time() - t0
    thr = best_threshold(yva, predict(net, Xva, mean, std, dev))
    test = parts["test"]
    t0 = time.perf_counter()
    p = predict(net, Xte, mean, std, dev)
    us = (time.perf_counter() - t0) / len(Xte) * 1e6
    gru = scores("gru", yte, p, thr, test, ite, group) | {"inference_us_per_sample": us, "train_s": train_s,
                                                         "val_f1": f1_score(yva, predict(net, Xva, mean, std, dev) >= thr)}
    if a.data == "sim":
        gru |= {f"f1_{m}": f1_score(yte[(test["mobility"].to_numpy()[ite] == m)],
                                    (p >= thr)[(test["mobility"].to_numpy()[ite] == m)])
                for m in test["mobility"].cat.categories}

    # deployed classic model on the same rows, from probabilities saved by train_classic.py
    meta = json.loads((SAVED / f"{a.data}_meta.json").read_text())
    pc = np.load(SAVED / f"{a.data}_test_proba.npy")[ite]
    same_rows = scores(meta["best_model"], yte, pc, meta["threshold"], test, ite, group)

    print(f"GRU            F1 {gru['f1']:.3f}  P {gru['precision']:.3f}  R {gru['recall']:.3f}  PR-AUC {gru['pr_auc']:.3f}  "
          f"detected {100 * gru['detection_rate']:.1f} % of HOs, lead {gru['mean_lead_s']:.2f} s")
    print(f"{meta['best_model']:14s} F1 {same_rows['f1']:.3f}  P {same_rows['precision']:.3f}  R {same_rows['recall']:.3f}  "
          f"PR-AUC {same_rows['pr_auc']:.3f}  detected {100 * same_rows['detection_rate']:.1f} % of HOs, "
          f"lead {same_rows['mean_lead_s']:.2f} s   (same test rows)")

    SAVED.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "mean": mean, "std": std, "features": features,
                "steps": steps, "threshold": thr, "hidden": 64, "layers": 2}, SAVED / f"{a.data}_gru.pt")
    out = {"data": a.data, "horizon_s": horizon, "window_steps": steps, "device": str(dev),
           "train_windows": len(Xtr), "note": "evaluated on test rows with a full window of history",
           "gru": gru, "classic_same_rows": same_rows, "history": history}
    (RESULTS / f"models_{a.data}_gru.json").write_text(json.dumps(out, indent=2, default=float))
    table = pd.read_csv(RESULTS / f"models_{a.data}.csv")
    table = pd.concat([table[table["model"] != "gru"], pd.DataFrame([gru])], ignore_index=True)
    table.round(4).to_csv(RESULTS / f"models_{a.data}.csv", index=False)
    print(f"saved models/saved/{a.data}_gru.pt (threshold {thr:.3f}) in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()

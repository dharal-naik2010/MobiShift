"""Handover policies for controller/engine.py.

Each policy's `decide(state)` returns per-user arrays:
  hys (dB), ttt (s)          A3 parameters for this step
  force_to (cell or -1)      hand over now, before A3 fires (early handover): allowed when
                             P(HO within 1 s) >= threshold and the strongest neighbour beats
                             the serving cell by at least Hys - relief_db (the prediction
                             lowers the A3 bar by relief_db; it does not remove it)
  block_cell, block_margin   extra margin (dB) needed to return to this cell (ping-pong guard)

The four schemes compared in Phase 4 are combinations of three parts:

  scheme       per-class Hys/TTT   early HO from prediction   ping-pong guard
  baseline           -                      -                        -
  speed_only         x                      -                        -
  speed_guard        x                      -                        x
  ml_only            -                      x                        -
  mobishift          x                      x                        x

speed_guard isolates what the prediction adds on top of the other two parts.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from models.predictor import Predictor

RESULTS = Path(__file__).parents[1] / "results"
# speed class boundaries (km/h): pedestrians move at 3-6, city vehicles 20-60, highway 80-120
SPEED_CLASSES = [("pedestrian", 0.0, 10.0), ("vehicular", 10.0, 70.0), ("highway", 70.0, np.inf)]


def sweep_settings(path: Path = RESULTS / "best_settings.json"):
    """Best fixed setting and best setting per mobility type, from the Phase 1 sweep."""
    best = json.loads(path.read_text())
    fixed = (best["best_fixed"]["hys_db"], best["best_fixed"]["ttt_ms"] / 1000)
    per_class = {m: (v["hys_db"], v["ttt_ms"] / 1000) for m, v in best["per_mobility"].items()}
    return fixed, per_class


@dataclass
class Policy:
    fixed: tuple[float, float]                       # (Hys dB, TTT s) used when not speed-aware
    per_class: dict | None = None                    # speed class -> (Hys, TTT); None = fixed
    predictor: Predictor | None = None               # None = no early handover
    threshold: float | None = None                   # P(HO) needed for an early HO (default: model's)
    relief_db: float = 2.0                           # early HO needs margin >= Hys - relief_db
    guard_s: float | None = None                     # None = no ping-pong guard
    guard_margin_db: float = 3.0
    warmup_s: float = 1.0                            # 1 s features are undefined before this

    def reset(self):
        if hasattr(self.predictor, "reset"):
            self.predictor.reset()

    @property
    def needs_features(self) -> bool:
        return self.predictor is not None

    def classify_speed(self, speed_kmh: np.ndarray) -> np.ndarray:
        cls = np.empty(len(speed_kmh), dtype=object)
        for name, lo, hi in SPEED_CLASSES:
            cls[(speed_kmh >= lo) & (speed_kmh < hi)] = name
        return cls

    def decide(self, state: dict) -> dict:
        n = len(state["serving"])
        hys = np.full(n, self.fixed[0], dtype=float)
        ttt = np.full(n, self.fixed[1], dtype=float)
        if self.per_class:
            cls = self.classify_speed(state["speed"])
            for name, (h, tt) in self.per_class.items():
                hys[cls == name], ttt[cls == name] = h, tt
        out = {"hys": hys, "ttt": ttt}

        if self.predictor is not None and state["t"] >= self.warmup_s - 1e-9:
            p = self.predictor.predict_proba(state["features"])
            thr = self.threshold if self.threshold is not None else self.predictor.threshold
            ar = np.arange(n)
            target = state["nbr_ids"][:, 0]                  # strongest neighbour
            margin = state["filt"][ar, target] - state["filt"][ar, state["serving"]]
            out["force_to"] = np.where((p >= thr) & (margin >= hys - self.relief_db), target, -1)

        if self.guard_s is not None:
            recent = state["t"] - state["last_t"] < self.guard_s     # NaN (no HO yet) -> False
            out["block_cell"] = np.where(recent, state["last_from"], -1)
            out["block_margin"] = np.full(n, self.guard_margin_db)
            if "force_to" in out:                                    # no early HO straight back
                out["force_to"] = np.where(out["force_to"] == out["block_cell"], -1, out["force_to"])
        return out


def make_scheme(name: str, predictor: Predictor | None = None, **kw) -> Policy:
    fixed, per_class = sweep_settings()
    if name == "baseline":
        return Policy(fixed)
    if name == "speed_only":
        return Policy(fixed, per_class=per_class)
    if name == "speed_guard":
        return Policy(fixed, per_class=per_class, guard_s=kw.get("guard_s", 2.0),
                      guard_margin_db=kw.get("guard_margin_db", 3.0))
    if name == "ml_only":
        return Policy(fixed, predictor=predictor, **kw)
    if name == "mobishift":
        kw.setdefault("guard_s", 2.0)
        return Policy(fixed, per_class=per_class, predictor=predictor, **kw)
    raise ValueError(name)


SCHEMES = ["baseline", "speed_only", "speed_guard", "ml_only", "mobishift"]

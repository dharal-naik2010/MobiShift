"""Interface between the trained models and the controller.

A predictor maps the current feature rows of all users (n, n_features), in the order of
features.schema.SIM_FEATURES, to the probability of a handover within the next 1 s.
The target cell is the strongest neighbour: the Phase 3 target-cell model was no better
(77.9 % vs 78.0 % accuracy, results/models_sim.json).
"""
import json
import warnings
from pathlib import Path
from typing import Protocol

import numpy as np

SAVED = Path(__file__).parent / "saved"


PRETTY = {"rule": "Rule", "logreg": "Logistic Regression", "random_forest": "Random Forest",
          "xgboost": "XGBoost", "gru": "GRU"}


def deployed_name(data: str = "sim") -> str:
    """Readable name of the classic model chosen on validation (e.g. "XGBoost")."""
    path = SAVED / f"{data}_meta.json"
    return PRETTY.get(json.loads(path.read_text())["best_model"], "classic model") if path.exists() else "classic model"


class Predictor(Protocol):
    threshold: float

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """X: (n_users, n_features). Returns P(handover within the next 1 s), shape (n_users,)."""
        ...


class StubPredictor:
    """Never predicts a handover. With it, MobiShift behaves like its A3 settings alone."""
    threshold = 1.0

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X))


class SavedPredictor:
    """The model chosen on validation by models/train_classic.py (sklearn or XGBoost)."""

    def __init__(self, data: str = "sim"):
        meta = json.loads((SAVED / f"{data}_meta.json").read_text())
        self.name, self.threshold, self.features = meta["best_model"], meta["threshold"], meta["features"]
        path = SAVED / meta["model_file"]
        if path.suffix == ".json":
            import xgboost as xgb
            self.model = xgb.XGBClassifier()
            self.model.load_model(path)
            self.model.set_params(n_jobs=1)              # small batches; also avoids an OpenMP clash with torch
        else:
            import joblib
            self.model = joblib.load(path)
            if hasattr(self.model, "n_jobs"):
                self.model.set_params(n_jobs=1)          # small batches: threads cost more than they save

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # fitted with column names, called with arrays
            return self.model.predict_proba(np.nan_to_num(X))[:, 1]


class GRUPredictor:
    """The GRU from models/train_gru.py, fed one feature row per user per step.

    It runs single-threaded, which also lets it share a process with an XGBoost SavedPredictor
    (their OpenMP runtimes clash on macOS under multi-threading); create the SavedPredictor first.

    It keeps each user's last `steps` rows (2 s) in a buffer, so it must see every step of a
    run in order; call reset() before a new run (controller/engine.py does). Until the buffer
    is full, the first row is repeated as padding.
    """

    def __init__(self, data: str = "sim"):
        import torch
        from models.train_gru import GRUNet
        torch.set_num_threads(1)                         # tiny batches: one thread is fastest
        # trained on a Mac GPU (mps); load onto the CPU so it also works on servers without one
        ck = torch.load(SAVED / f"{data}_gru.pt", weights_only=False, map_location="cpu")
        self.name, self.threshold, self.features = "gru", float(ck["threshold"]), ck["features"]
        self.steps, self.mean, self.std = ck["steps"], ck["mean"], ck["std"]
        self.net = GRUNet(len(self.features), ck["hidden"], ck["layers"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self._torch = torch
        self.reset()

    def reset(self):
        self.buf = None

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        x = (np.nan_to_num(X).astype(np.float32) - self.mean) / self.std
        if self.buf is None or len(self.buf) != len(x):
            self.buf = np.repeat(x[:, None], self.steps, axis=1)
        else:
            self.buf[:, :-1] = self.buf[:, 1:]
            self.buf[:, -1] = x
        with self._torch.no_grad():
            return self._torch.sigmoid(self.net(self._torch.from_numpy(self.buf))).numpy()

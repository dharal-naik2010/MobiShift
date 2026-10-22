"""Interface between the models (Member 2) and the controller (Member 3).

Every trained model is wrapped to expose `predict`. The controller depends only on this,
so Member 3 can build against `StubPredictor` before the real models exist.
"""
from typing import Protocol

import numpy as np


class Predictor(Protocol):
    def predict(self, window: np.ndarray) -> tuple[float, int]:
        """window: (WINDOW_STEPS, n_features) history for one user.

        Returns (probability of a handover within the next 1 s, predicted target cell id).
        """
        ...


class StubPredictor:
    """Never predicts a handover. With it, MobiShift should behave like plain A3."""

    def predict(self, window: np.ndarray) -> tuple[float, int]:
        return 0.0, -1

"""Checks for the model-evaluation code and the GRU predictor."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.train_classic import best_threshold, event_metrics

SAVED = Path(__file__).parents[1] / "models" / "saved"


def test_best_threshold_separates_clean_scores():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    thr = best_threshold(y, p)
    assert 0.3 < thr <= 0.8                                       # F1 = 1 anywhere in this gap


def test_event_metrics_detection_and_lead():
    # one trajectory, two handovers: at t = 1.0 (rows 0.0-1.0) and t = 3.0 (rows 2.0-3.0)
    df = pd.DataFrame({"g": 0, "t": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                       "ho_next": [1, 1, 1, 0, 1, 1, 1],
                       "time_to_ho": [1.0, 0.5, 0.0, np.nan, 1.0, 0.5, 0.0]})
    pred = np.array([0, 1, 1, 0, 0, 0, 0])                        # first HO flagged 0.5 s ahead
    m = event_metrics(df, pred, "g")
    assert m["handovers"] == 2
    assert m["detection_rate"] == 0.5
    assert m["mean_lead_s"] == 0.5


needs_gru = pytest.mark.skipif(not (SAVED / "sim_gru.pt").exists(),
                               reason="train first: python -m models.train_gru --data sim")


@needs_gru
def test_gru_predictor_buffer_and_reset():
    from models.predictor import GRUPredictor
    g = GRUPredictor()
    X = np.random.default_rng(0).normal(size=(4, len(g.features))).astype(np.float32)
    p1 = g.predict_proba(X)
    assert p1.shape == (4,) and ((p1 >= 0) & (p1 <= 1)).all()
    assert g.buf.shape == (4, g.steps, len(g.features))
    g.predict_proba(X + 1)
    assert np.allclose(g.buf[:, -1], (X + 1 - g.mean) / g.std) and np.allclose(g.buf[:, -2], (X - g.mean) / g.std)
    g.reset()
    assert np.allclose(g.predict_proba(X), p1)                     # same input after reset, same output

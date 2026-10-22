"""MobiShift controller (Member 3, Phase 3).

Called every 100 ms for each user. Contract agreed in Phase 0:

    decide(ue_state, predictor) -> {"hys": dB, "ttt": s, "force_ho_to": cell id or None}

Planned logic (see docs/IMPLEMENTATION_PLAN.md, Phase 3):
  1. speed class (pedestrian < 10, vehicular 10-60, high-speed > 60 km/h)
     -> Hys/TTT per class, taken from the Phase 1 sweep results
  2. early preparation: if P(HO in next 1 s) > threshold, hand over to the predicted target
  3. ping-pong guard: block a return to the previous cell for T_guard unless the gap is large
  4. fallback: low confidence -> plain A3 with the class settings
"""
from models.predictor import Predictor


def decide(ue_state: dict, predictor: Predictor) -> dict:
    raise NotImplementedError("Phase 3, Member 3")

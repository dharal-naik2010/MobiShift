"""Data contract between the simulator (Member 1) and the models (Member 2).

The simulator log has one row per user per 100 ms step with these columns. Agree any
change in the team check-in before editing, since both sides depend on it.
"""

LOG_COLUMNS = [
    "ue_id", "t", "x", "y", "speed", "heading",
    "serving_cell", "rsrp_serving", "sinr",
    "nbr1_id", "nbr1_rsrp", "nbr2_id", "nbr2_rsrp", "nbr3_id", "nbr3_rsrp",
    "ho_event",      # 1 if a handover happens at this step
    "rlf_event",     # 1 if a radio link failure happens at this step
]

# Labels, added by features/build_dataset.py by looking ahead in the log
HORIZON_S = 1.0
LABEL_COLUMNS = [
    "ho_next_1s",    # 1 if this user hands over within the next HORIZON_S
    "target_cell",   # the cell it hands over to, or -1
]

WINDOW_STEPS = 20    # 2 s of history per sample for the GRU

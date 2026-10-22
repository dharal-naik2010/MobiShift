"""Data contract between the simulator, the dataset builders and the models.

Simulator log (sim/logger.py): one row per user per 100 ms step.
"""

LOG_COLUMNS = [
    "ue_id", "t", "x", "y", "speed", "heading",
    "serving_cell", "rsrp_serving", "sinr",
    "nbr1_id", "nbr1_rsrp", "nbr2_id", "nbr2_rsrp", "nbr3_id", "nbr3_rsrp",
    "ho_event",      # 1 if a handover executes at the end of this step
    "ho_to",         # its target cell, or -1
    "pingpong",      # 1 if that handover is a ping-pong
    "rlf_event",     # 1 if a radio link failure happens at this step
]

# Labels, added by features/common.py::add_future_labels by looking ahead in time
HORIZON_S = 1.0          # simulator: handover within the next 1 s
HORIZON_REAL_S = 2.0     # real traces: sampled every ~1-2 s, so the horizon is 2 s
LABEL_COLUMNS = [
    "ho_next",       # 1 if this user hands over within the horizon (incl. at the end of this step)
    "target_cell",   # the cell it hands over to, or -1
    "time_to_ho",    # seconds until that handover, NaN if none within the horizon
    "target_rank",   # simulator only: target is nbr1 (0), nbr2 (1), nbr3 (2), another cell (3); -1 if none
]

# Model inputs. Every feature uses only the current and past rows of the same trajectory.
SIM_FEATURES = [
    "rsrp_serving", "sinr", "nbr1_rsrp", "nbr2_rsrp", "nbr3_rsrp",
    "margin1", "margin2", "margin3",            # nbr_k RSRP - serving RSRP
    "d_serving_05", "d_serving_10",             # serving RSRP change over 0.5 s and 1 s
    "d_margin1_05", "d_margin1_10",             # best-neighbour margin change over 0.5 s and 1 s
    "speed", "heading_sin", "heading_cos",
    "time_in_cell",                             # s since the serving cell last changed
    "ho_count_10s",                             # handovers in the previous 10 s
]

REAL_FEATURES = [
    "rsrp", "rsrq", "snr", "speed",
    "d_rsrp_1", "d_rsrp_2", "d_rsrp_4",         # RSRP change over the last 1, 2, 4 samples
    "time_in_cell", "ho_count_60s",
]

WINDOW_STEPS = 20        # 2 s of history per sample for the GRU

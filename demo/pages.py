"""Dashboard pages (imported by demo/app.py; each function renders one page)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from demo import viz
from demo.live import models_ready, run_live, run_manual

RESULTS = ROOT / "results"
SAVED = ROOT / "models" / "saved"
MOBILITY_LABEL = {"pedestrian": "Pedestrian (3–6 km/h)", "vehicular": "Vehicular (20–60 km/h)",
                  "highway": "Highway (80–120 km/h)"}


# ---------------------------------------------------------------- data loading and layout helpers
@st.cache_resource(show_spinner="Loading models…")
def predictors():
    from models.predictor import GRUPredictor, SavedPredictor
    sim = SavedPredictor("sim")          # XGBoost before PyTorch: their OpenMP runtimes clash otherwise
    gru = GRUPredictor("sim")
    real = SavedPredictor("real") if (SAVED / "real_meta.json").exists() else None
    return {"rf": sim, "gru": gru, "real": real}


def read_json(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def read_csv(name):
    p = RESULTS / name
    return pd.read_csv(p) if p.exists() else None


def missing(what, command):
    st.warning(f"{what} not found. Generate it first:")
    st.code(command, language="bash")


@st.cache_data(show_spinner="Simulating… (large runs with 200+ users take up to a minute)")
def simulate(mobility, n_ue, duration, seed, compare):
    return run_live(mobility, n_ue, duration, seed, schemes=("baseline", compare),
                    predictors={k: v for k, v in predictors().items() if k in ("rf", "gru")})


@st.cache_data(show_spinner="Simulating… (large runs with 200+ users take up to a minute)")
def simulate_manual(n_ue, speed, duration, seed, hys, ttt_ms, compare):
    return run_manual(n_ue, speed, duration, seed, hys, ttt_ms / 1000, compare,
                      predictors={k: v for k, v in predictors().items() if k in ("rf", "gru")})


SEED_HELP = ("Decides everything random in the scenario: where users start, which way they move and how the "
             "signal fades (shadowing). The same number always gives the same scenario; a new number gives a new "
             "one. Both maps always use the same scenario.")
MAX_DURATION_S = 120                                 # keeps a 240-user run under about a minute
A3_PRESETS = {"1 dB / 40 ms (Review 1)": (1, 40), "2 dB / 160 ms (Review 1)": (2, 160),
              "3 dB / 320 ms (Review 1)": (3, 320), "4 dB / 640 ms (Review 1)": (4, 640),
              "7 dB / 40 ms (best fixed)": (7, 40), "Custom": None}


def header(title, subtitle):
    st.markdown(f"<div class='ms-header'><div class='ms-title'>{title}</div>"
                f"<div class='ms-sub'>{subtitle}</div></div>", unsafe_allow_html=True)


def section(text):
    st.markdown(f"<div class='ms-section'>{text}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- Overview
def overview():
    st.markdown(
        "<div class='ms-hero'>"
        "<div class='ms-hero-title'>MobiShift</div>"
        "<div class='ms-hero-sub'>AI-based, mobility-aware handover prediction and optimization in cellular networks</div>"
        "<div class='ms-chips'><span>19-cell 3GPP simulator</span><span>3 mobility types</span>"
        "<span>XGBoost + GRU predictors</span><span>Real 5G driving traces</span></div></div>",
        unsafe_allow_html=True)
    section("The problem")
    st.markdown(
        "Standard LTE/5G handover (the 3GPP **A3 event**) uses one fixed margin (**Hys**) and waiting time (**TTT**) "
        "for every user. Fast users then lose the link before the handover completes (**radio link failure, RLF**), "
        "while slow users at a cell edge bounce back and forth between cells (**ping-pong**). MobiShift sets Hys/TTT "
        "per user from their speed, predicts imminent handovers with a learned model, and guards against quick returns.")
    head = read_json("experiment_headline.json")
    if head is None:
        return missing("Experiment results", ".venv/bin/python -m controller.experiment")
    ms, base = head["schemes"]["mobishift"], head["schemes"]["baseline"]
    c = ms["change_vs_baseline_pct"]
    section("Result on unseen test scenarios: MobiShift vs the best fixed A3 setting")
    cols = st.columns(5)
    cols[0].metric("Combined cost", f"{ms['cost']:.3f}", f"{c['cost']:+.1f} %", delta_color="inverse")
    cols[1].metric("RLF / UE-min", f"{ms['rlf_per_min']:.3f}", f"{c['rlf_per_min']:+.1f} %", delta_color="inverse")
    cols[2].metric("Returns <5 s / UE-min", f"{ms['return5s_per_min']:.3f}", f"{c['return5s_per_min']:+.1f} %", delta_color="inverse")
    cols[3].metric("Ping-pong <1 s / UE-min", f"{ms['pingpong_per_min']:.3f}", f"{c['pingpong_per_min']:+.1f} %", delta_color="inverse")
    cols[4].metric("Runs won vs baseline", ms["paired_wins_vs_baseline"])
    st.caption(f"{head['runs_per_scheme']} paired runs per scheme (3 mobility types × 5 test seeds, "
               f"{head['setup']['n_ue']} users × {head['setup']['duration_s']:.0f} s each). "
               "Combined cost = RLF per minute + 0.5 × returns to the previous cell within 5 s per minute. "
               f"Handover rate and throughput are unchanged ({ms['ho_per_min']:.2f} vs {base['ho_per_min']:.2f} HO/min; "
               f"{ms['throughput_mbps']:.1f} vs {base['throughput_mbps']:.1f} Mbit/s).")
    st.info("**Honest reading.** Most of the gain comes from per-speed Hys/TTT plus the ping-pong guard "
            f"(speed + guard alone: {head['schemes']['speed_guard']['change_vs_baseline_pct']['cost']:+.1f} %). "
            "The prediction adds a further ~1.5 points, mainly fewer RLFs, and beats speed + guard in "
            f"{ms['vs_speed_guard']['paired_wins']} paired runs. The GRU performs like XGBoost.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        section("Architecture")
        arch = ROOT / "review1" / "figures" / "architecture.png"
        if arch.exists():
            st.image(str(arch), caption="Four-layer closed-loop architecture", width="stretch")
    with right:
        section("How to use this dashboard")
        st.markdown(
            "| Page | What it is for |\n|---|---|\n"
            "| **Live simulation** | Run baseline A3 and MobiShift on the *same* users and watch handovers happen live |\n"
            "| **Results** | Final comparison of all six schemes on the test scenarios |\n"
            "| **Prediction models** | Rule → logistic regression → random forest → XGBoost → GRU |\n"
            "| **Parameter sweep** | How Hys and TTT trade RLF against back-and-forth handovers |\n"
            "| **Real 5G traces** | The predictor on real driving measurements (Raca et al., MMSys 2020) |")
    with st.expander("How to run the project"):
        st.markdown("**Start this dashboard** (from the project folder):")
        st.code(".venv/bin/streamlit run demo/app.py", language="bash")
        st.markdown("**Rebuild every result from scratch** (about 4 minutes, run in this order):")
        st.code(".venv/bin/python -m sim.sweep                         # best fixed A3 setting\n"
                ".venv/bin/python -m features.build_dataset            # simulated dataset\n"
                ".venv/bin/python -m features.real_traces              # real 5G traces\n"
                ".venv/bin/python -m models.train_classic --data sim   # rule, LR, RF, XGBoost\n"
                ".venv/bin/python -m models.train_classic --data real\n"
                ".venv/bin/python -m models.train_gru --data sim       # GRU\n"
                ".venv/bin/python -m models.train_gru --data real\n"
                ".venv/bin/python -m controller.tune                   # tune MobiShift on validation seeds\n"
                ".venv/bin/python -m controller.experiment             # final test runs", language="bash")
        st.markdown("**Check everything works:** `.venv/bin/python -m pytest -q`")
    with st.expander("Suggested order for presenting (about 8 minutes)"):
        st.markdown(
            "1. **Overview**: the problem, the headline result, the architecture.\n"
            "2. **Parameter sweep**: switch between Pedestrian and Highway. The best Hys differs, so one fixed "
            "setting cannot suit everyone.\n"
            "3. **Live simulation**: press *Run*, then *Play*; point at an orange handover and a red ✕ (RLF).\n"
            "4. **Results**: the table, the RLF chart, and the honest reading.\n"
            "5. **Prediction models** and **Real 5G traces**: the AI part, and where it is weaker.")


# ---------------------------------------------------------------- Live simulation
def live():
    header("Live simulation", "19 hexagonal cells (500 m apart), 3GPP macro path loss, 8 dB correlated shadowing, "
           "interference from all cells, measurements every 100 ms. Both panels use exactly the same users and channel.")
    if not models_ready():
        return missing("Trained models or controller settings",
                       ".venv/bin/python -m models.train_classic --data sim\n"
                       ".venv/bin/python -m models.train_gru --data sim\n.venv/bin/python -m controller.tune")
    compare_options = ["mobishift", "mobishift_gru", "speed_guard", "speed_only"]
    mode = st.segmented_control("Mode", ["Automated scenario", "Manual setup"], default="Automated scenario",
                                help="Automated: realistic paths and speeds from a mobility model. "
                                     "Manual: you set the speed, distance and the baseline's A3 setting.")
    labels = {}
    if mode == "Manual setup":
        with st.form("manual", border=True):
            st.markdown("**Manual setup**: every user moves at the same speed in a random direction "
                        "(as in the Review 1 prototype)")
            c = st.columns(4)
            n_ue = c[0].slider("Users", 1, 240, 60)
            speed = c[1].slider("Speed (km/h)", 1, 150, 60)
            distance = c[2].number_input("Distance each user travels (m)", 10, 10000, 1000, step=50)
            seed = int(c[3].number_input("Scenario number (seed)", 0, 999, 7, help=SEED_HELP))
            c = st.columns(4)
            preset = c[0].selectbox("Baseline A3 setting", list(A3_PRESETS), index=4)
            hys = c[1].slider("Custom Hys (dB)", 0.0, 10.0, 7.0, step=0.5, help="Used when the setting is Custom.")
            ttt_ms = c[2].select_slider("Custom TTT (ms)", [40, 80, 160, 320, 640, 1280], 40,
                                        help="Used when the setting is Custom.")
            compare = c[3].selectbox("Compare baseline with", compare_options, format_func=viz.LABELS.get)
            st.form_submit_button("Run simulation", type="primary")
        if A3_PRESETS[preset]:
            hys, ttt_ms = A3_PRESETS[preset]
        wanted = distance / (speed / 3.6)
        duration = float(np.clip(wanted, 1.0, MAX_DURATION_S))
        st.caption(f"{distance:,} m at {speed} km/h = {wanted:.0f} s of simulated time"
                   + (f"; capped at {MAX_DURATION_S} s, so each user travels {speed / 3.6 * duration:,.0f} m."
                      if wanted > MAX_DURATION_S else "."))
        res = simulate_manual(n_ue, speed, round(duration, 1), seed, hys, ttt_ms, compare)
        labels = {"baseline": f"Baseline A3 ({hys:g} dB / {ttt_ms} ms)"}
    else:
        with st.form("controls", border=True):
            st.markdown("**Automated scenario**: paths and speeds come from the mobility model")
            c = st.columns([1.3, 1, 1, 0.8, 1.4])
            mobility = c[0].selectbox("Mobility", ["vehicular", "highway", "pedestrian"], format_func=MOBILITY_LABEL.get)
            n_ue = c[1].slider("Users", 1, 240, 20)
            duration = c[2].slider("Duration (s)", 30, MAX_DURATION_S, 60, step=30)
            seed = int(c[3].number_input("Scenario number (seed)", 0, 999, 7, help=SEED_HELP))
            compare = c[4].selectbox("Compare baseline with", compare_options, format_func=viz.LABELS.get)
            st.form_submit_button("Run simulation", type="primary")
        res = simulate(mobility, n_ue, duration, seed, compare)
    with st.expander("How are Hys and TTT chosen in this run?"):
        best = read_json("best_settings.json")
        guard = read_json("controller_settings.json")["schemes"].get(compare, {}).get("params", {})
        pm = best["per_mobility"] if best else {}
        if mode == "Manual setup":
            st.markdown(f"- **Baseline:** the setting you chose, **{hys:g} dB / {ttt_ms} ms**, for every user.")
        elif best:
            st.markdown(f"- **Baseline:** one setting for every user, **{best['best_fixed']['hys_db']:g} dB / "
                        f"{best['best_fixed']['ttt_ms']} ms**: the best single fixed setting found by testing all "
                        "66 combinations (Parameter sweep page).")
        if pm and compare != "baseline":
            st.markdown(
                f"- **{viz.LABELS[compare]}:** chooses per user, every 0.1 s, from that user's current speed: "
                f"below 10 km/h **{pm['pedestrian']['hys_db']:g} dB / {pm['pedestrian']['ttt_ms']} ms**, "
                f"10–70 km/h **{pm['vehicular']['hys_db']:g} dB / {pm['vehicular']['ttt_ms']} ms**, above 70 km/h "
                f"**{pm['highway']['hys_db']:g} dB / {pm['highway']['ttt_ms']} ms** (the best setting per user type "
                "from the same sweep).")
            extra = []
            if "threshold" in guard:
                extra.append(f"the AI hands over early when it is at least {100 * guard['threshold']:.0f} % sure and the "
                             f"neighbour is within {guard['relief_db']:g} dB of the A3 margin")
            if "guard_s" in guard:
                extra.append(f"a return to the previous cell within {guard['guard_s']:g} s needs "
                             f"{guard['guard_margin_db']:g} dB extra")
            if extra:
                st.markdown("- On top of that, " + "; ".join(extra) + ". These values were tuned on separate "
                            "validation scenarios, never on the scenarios shown here.")
        st.markdown("- **Scenario number (seed):** " + SEED_HELP)
    base_label = labels.get("baseline", "baseline")
    b, m = res.runs["baseline"].kpi, res.runs[compare].kpi
    section(f"Key metrics: {viz.LABELS[compare]} vs {base_label}")
    k = st.columns(5)
    for col, key, label, fmt in ((k[0], "cost", "Combined cost", "{:.3f}"),
                                 (k[1], "rlf_per_min", "RLF / UE-min", "{:.3f}"),
                                 (k[2], "return5s_per_min", "Returns <5 s / UE-min", "{:.3f}"),
                                 (k[3], "ho_per_min", "Handovers / UE-min", "{:.2f}"),
                                 (k[4], "throughput_mbps", "Throughput (Mbit/s)", "{:.2f}")):
        delta = m[key] - b[key]
        if abs(delta) < 5e-4:
            col.metric(label, fmt.format(m[key]), "same as baseline", delta_color="off", delta_arrow="off")
        else:
            col.metric(label, fmt.format(m[key]), f"{delta:+.3f} vs {fmt.format(b[key])}",
                       delta_color="normal" if key == "throughput_mbps" else "inverse")
    st.caption("Deltas are against the baseline on the same channel. One short run is noisy; the Results page "
               "averages 90 runs.")
    section("Cell map")
    st.plotly_chart(viz.live_map(res, ("baseline", compare), labels=labels), width="stretch",
                    config={"displayModeBar": False})
    st.caption("Grey line = connection to the serving base station (▲). Orange dot = handover in the last second; "
               "red ✕ = radio link failure. Press Play or drag the slider.")

    section("Follow one user")
    run = res.runs[compare]
    busiest = sorted(range(n_ue), key=lambda u: -sum(h[0] == u for h in run.handovers))
    ue = st.selectbox("User (sorted by number of handovers)", busiest,
                      format_func=lambda u: f"UE {u} — {sum(h[0] == u for h in run.handovers)} handovers, "
                                            f"{sum(r[0] == u for r in run.rlfs)} RLF")
    thr = None
    if compare in ("mobishift", "mobishift_gru"):
        thr = read_json("controller_settings.json")["schemes"][compare]["params"].get("threshold")
    st.plotly_chart(viz.user_timeline(res, ue, ("baseline", compare), thr, labels=labels), width="stretch")
    if run.prob is not None:
        st.caption(f"MobiShift triggered **{run.early_ho} early handovers** in this run: the model's probability "
                   "crossed the threshold while the neighbour was already within 1 dB of the user's A3 margin.")


# ---------------------------------------------------------------- Results
def results():
    head, runs = read_json("experiment_headline.json"), read_csv("experiment_runs.csv")
    if head is None or runs is None:
        header("Final results", "")
        return missing("Experiment results", ".venv/bin/python -m controller.experiment")
    header("Final results", f"Test seeds {', '.join(map(str, head['setup']['test_seeds']))}, never used for "
           f"training or tuning. {head['setup']['n_ue']} users × {head['setup']['duration_s']:.0f} s per run; "
           "all schemes on the same channels.")
    section("All schemes")
    rows = [{"Scheme": viz.LABELS[s], "Cost": v["cost"], "Δ cost %": v["change_vs_baseline_pct"]["cost"],
             "RLF/min": v["rlf_per_min"], "Returns <5 s/min": v["return5s_per_min"],
             "Returns <10 s/min": v["return10s_per_min"], "Ping-pong <1 s/min": v["pingpong_per_min"],
             "HO/min": v["ho_per_min"], "Throughput Mbit/s": v["throughput_mbps"],
             "Wins": v["paired_wins_vs_baseline"]} for s, v in head["schemes"].items()]
    num = lambda f: st.column_config.NumberColumn(format=f)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Δ cost %": num("%+.1f %%"), "Cost": num("%.3f"), "RLF/min": num("%.3f"),
                                "Returns <5 s/min": num("%.3f"), "Returns <10 s/min": num("%.3f"),
                                "Ping-pong <1 s/min": num("%.3f"), "HO/min": num("%.2f"),
                                "Throughput Mbit/s": num("%.1f"),
                                "Wins": st.column_config.TextColumn(help="paired runs better than the baseline")})
    st.caption("Wins = paired runs (same users and channel) in which the scheme's cost beats the baseline's.")
    section("Per mobility type")
    metrics = {"rlf_per_min": "Radio link failures per UE-minute", "return5s_per_min": "Returns within 5 s per UE-minute",
               "pingpong_per_min": "Ping-pong (<1 s) per UE-minute", "ho_per_min": "Handovers per UE-minute",
               "throughput_mbps": "Throughput (Mbit/s per UE)", "cost": "Combined cost"}
    c1, c2 = st.columns([1, 1])
    metric = c1.selectbox("Metric", list(metrics), format_func=metrics.get)
    shown = c2.multiselect("Schemes", viz.SCHEMES, default=viz.SCHEMES, format_func=viz.LABELS.get)
    st.plotly_chart(viz.grouped_bars(runs, metric, metrics[metric], [s for s in viz.SCHEMES if s in shown]),
                    width="stretch")
    st.caption("Bars = mean over 5 seeds; error bars = standard deviation.")
    section("Trade-off: dropped connections vs back-and-forth handovers")
    st.plotly_chart(viz.tradeoff(head, runs, [s for s in viz.SCHEMES if s in shown]), width="stretch")
    with st.container(border=True):
        st.markdown(
            "**What the results say**\n"
            "1. MobiShift beats the best fixed A3 setting in every paired run, with the same handover rate and throughput.\n"
            "2. Most of the gain comes from per-speed settings and the ping-pong guard; the prediction adds a smaller, "
            "less consistent improvement (fewer RLFs).\n"
            "3. ML-only equals the baseline: at 7 dB / 40 ms, A3 already fires on the first qualifying report.\n"
            "4. Pedestrians gain most; on highway, MobiShift trades fewer back-and-forth handovers for more RLFs.\n"
            "5. Returns are counted within 5 s (not only the 1 s 3GPP ping-pong) so that a guard cannot hide them by "
            "delaying returns just past 1 s; the 10 s column confirms the gain holds.")


# ---------------------------------------------------------------- Prediction models
def models_page():
    from models.predictor import PRETTY
    header("Prediction models", "Each model predicts whether a handover happens within the horizon. Thresholds "
           "were chosen on validation data; all scores are on the test split.")
    data = st.radio("Dataset", ["sim", "real"], horizontal=True,
                    format_func={"sim": "Simulated (HO within 1 s)", "real": "Real 5G traces (HO within 2 s)"}.get)
    table = read_csv(f"models_{data}.csv")
    if table is None:
        return missing("Model results", f".venv/bin/python -m models.train_classic --data {data}")
    meta = json.loads((SAVED / f"{data}_meta.json").read_text()) if (SAVED / f"{data}_meta.json").exists() else None
    if meta:
        best = table.set_index("model").loc[meta["best_model"]]
        k = st.columns(4)
        k[0].metric("Deployed model", PRETTY[meta["best_model"]])
        k[1].metric("F1", f"{best['f1']:.3f}")
        k[2].metric("Handovers flagged", f"{100 * best['detection_rate']:.0f} %")
        k[3].metric("Mean warning time", f"{best['mean_lead_s']:.2f} s")
    section("Model comparison")
    metric = st.selectbox("Metric", ["f1", "pr_auc", "precision", "recall", "detection_rate", "mean_lead_s"],
                          format_func={"f1": "F1", "pr_auc": "PR-AUC", "precision": "Precision", "recall": "Recall",
                                       "detection_rate": "Share of handovers flagged",
                                       "mean_lead_s": "Mean lead time (s)"}.get)
    st.plotly_chart(viz.model_bars(table, metric), width="stretch")
    show = pd.DataFrame({"Model": table["model"].map(PRETTY), "F1": table["f1"], "Precision": table["precision"],
                         "Recall": table["recall"], "PR-AUC": table["pr_auc"], "ROC-AUC": table["roc_auc"],
                         "Handovers flagged": 100 * table["detection_rate"], "Mean lead (s)": table["mean_lead_s"]})
    num = lambda f: st.column_config.NumberColumn(format=f)
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={**{c: num("%.3f") for c in ("F1", "Precision", "Recall", "PR-AUC", "ROC-AUC")},
                                "Handovers flagged": num("%.1f %%"), "Mean lead (s)": num("%.2f")})
    st.caption("Handovers flagged = share of real handovers the model warned about at least once within the "
               "horizon; mean lead = how early that warning came on average.")
    gru = read_json(f"models_{data}_gru.json")
    if gru:
        cs = gru["classic_same_rows"]
        st.caption(f"GRU scored on rows with a full history window; on the same rows "
                   f"{PRETTY.get(cs['model'], cs['model'])} has F1 {cs['f1']:.3f} vs GRU {gru['gru']['f1']:.3f}.")
    if meta and "target_model" in meta:
        t = meta["target_model"]
        st.info(f"**Target cell:** a dedicated model reaches {100 * t['accuracy']:.1f} % vs "
                f"{100 * t['strongest_neighbour_baseline']:.1f} % for simply picking the strongest neighbour, "
                "so the controller uses the strongest neighbour.")
    if data == "real":
        st.info("The real traces log only the serving cell (no neighbour RSRP), which is the strongest clue in "
                "simulation, so scores are lower, though still about 4× better than chance.")


# ---------------------------------------------------------------- Parameter sweep
def sweep_page():
    summ, best = read_csv("sweep_summary.csv"), read_json("best_settings.json")
    header("A3 parameter sweep", "Every Hys × TTT combination, 3 mobility types × 5 seeds × 100 users × 180 s. "
           "The best fixed setting is the baseline; the best per mobility type feeds MobiShift's speed classes.")
    if summ is None or best is None:
        return missing("Sweep results", ".venv/bin/python -m sim.sweep")
    c1, c2 = st.columns(2)
    mob = c1.selectbox("Mobility", viz.MOBILITY, format_func=MOBILITY_LABEL.get)
    metrics = {"rlf_per_min": "RLF per UE-minute", "return5s_per_min": "Returns within 5 s per UE-minute",
               "pingpong_per_min": "Ping-pong (<1 s) per UE-minute", "ho_per_min": "Handovers per UE-minute",
               "cost": "Combined cost"}
    metric = c2.selectbox("Metric", list(metrics), format_func=metrics.get)
    left, right = st.columns([3, 1], gap="large")
    left.plotly_chart(viz.sweep_heatmap(summ, best, mob, metric, metrics[metric]), width="stretch")
    with right:
        section("Best settings")
        st.metric("Best fixed (baseline)", f"{best['best_fixed']['hys_db']:g} dB / {best['best_fixed']['ttt_ms']} ms")
        for m, v in best["per_mobility"].items():
            st.metric(f"Best for {MOBILITY_LABEL[m].split(' (')[0].lower()}", f"{v['hys_db']:g} dB / {v['ttt_ms']} ms")
    st.info("Fast users prefer a **larger** margin with a short TTT (they cross edges quickly, so the "
            "handover is still on time and the margin filters shadowing); slow users prefer a **smaller** margin "
            "(a large one traps them in a fading cell). One fixed setting cannot suit both.")


# ---------------------------------------------------------------- Real 5G traces
def real_page():
    from models.predictor import PRETTY
    header("Real 5G driving traces", "Raca et al., MMSys 2020: Irish operator, LTE/5G-NSA, logged about once "
           "per second. Showing the test drives (never used for training).")
    path = ROOT / "data" / "real" / "raca_processed.parquet"
    if not path.exists():
        return missing("Processed real traces", ".venv/bin/python -m features.real_traces")
    df = pd.read_parquet(path)
    test = df[df["split"] == "test"]
    k = st.columns(3)
    k[0].metric("Drives", df["trace"].nunique())
    k[1].metric("Handovers", f"{int(df['ho_event'].sum()):,}")
    k[2].metric("Rows (≈ seconds)", f"{len(df):,}")
    stretches = test.groupby("stretch_id").agg(n=("t", "size"), hos=("ho_event", "sum"), app=("app", "first"))
    stretches = stretches[stretches["n"] >= 60].sort_values("hos", ascending=False)
    c1, c2 = st.columns([1, 1])
    sid = c1.selectbox("Drive segment", stretches.index,
                       format_func=lambda s: f"Segment {s} — {stretches.loc[s, 'app']}, "
                                             f"{stretches.loc[s, 'n']} s, {int(stretches.loc[s, 'hos'])} handovers")
    d = test[test["stretch_id"] == sid].sort_values("t")
    pred = predictors().get("real")
    prob = pred.predict_proba(d[pred.features].to_numpy(np.float32)) if pred else None
    t_max = float(d["t"].max())
    if t_max > 300:
        starts = list(range(0, int(t_max - 300) + 1, 30))
        busiest = max(starts, key=lambda a: int(d.loc[(d["t"] >= a) & (d["t"] < a + 300), "ho_event"].sum()))
        start = c2.slider("Window start (s), 5 minutes shown", 0, int(t_max - 300), busiest, step=30)
        keep = ((d["t"] >= start) & (d["t"] < start + 300)).to_numpy()
        d, prob = d[keep], (prob[keep] if prob is not None else None)
    st.plotly_chart(viz.real_trace(d, prob, pred.threshold if pred else None), width="stretch")
    if prob is not None:
        hits = d["ho_next"].to_numpy() == 1
        flagged = prob >= pred.threshold
        st.caption(f"Model: {PRETTY.get(pred.name, pred.name)}. In this window it flags "
                   f"{flagged[hits].mean():.0%} of the rows within 2 s of a handover, and {flagged[~hits].mean():.0%} "
                   "of the other rows.")

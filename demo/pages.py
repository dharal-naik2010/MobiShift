"""Dashboard pages (imported by demo/app.py; each function renders one page).

Robustness: every page is wrapped in safe() by app.py, every results file is read through helpers
that return None on a missing or broken file, and each page explains how to create what is missing.
"""
import functools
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
FIGURES = ROOT / "review1" / "figures"
PAGES = {}                                  # filled by app.py, used for in-page links
PLOT = {"displayModeBar": False}
MOBILITY_LABEL = {"pedestrian": "Pedestrian (3–6 km/h)", "vehicular": "Vehicular (20–60 km/h)",
                  "highway": "Highway (80–120 km/h)"}
SEED_HELP = ("Decides everything random in the scenario: where users start, which way they move and how the "
             "signal fades (shadowing). The same number always gives the same scenario; a new number gives a new "
             "one. Both maps always use the same scenario.")
MAX_DURATION_S = 120
A3_PRESETS = {"1 dB / 40 ms (Review 1)": (1.0, 40), "2 dB / 160 ms (Review 1)": (2.0, 160),
              "3 dB / 320 ms (Review 1)": (3.0, 320), "4 dB / 640 ms (Review 1)": (4.0, 640),
              "7 dB / 40 ms (best fixed)": (7.0, 40), "Custom": None}
COMPARE_OPTIONS = ["mobishift", "mobishift_gru", "speed_guard", "speed_only"]


# ---------------------------------------------------------------- safety and data helpers
def safe(page):
    """Run a page; on any unexpected error show a readable message instead of crashing the app."""
    @functools.wraps(page)
    def wrapper():
        try:
            page()
        except Exception as e:                       # noqa: BLE001 - last line of defence for the UI
            if type(e).__name__ in ("StopException", "RerunException", "RerunData"):
                raise                                # Streamlit's own control flow
            st.error("This page hit an unexpected problem. The rest of the app still works — try another page, "
                     "or rebuild the results with the commands on the Overview page.")
            with st.expander("Technical details"):
                st.code(f"{type(e).__name__}: {e}")
    return wrapper


def read_json(name):
    try:
        return json.loads((RESULTS / name).read_text())
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float):
    return pd.read_csv(path)


def read_csv(name):
    p = RESULTS / name
    try:
        return _read_csv(str(p), p.stat().st_mtime)
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def saved_meta(data):
    try:
        return json.loads((SAVED / f"{data}_meta.json").read_text())
    except (OSError, ValueError):
        return None


@st.cache_resource(show_spinner="Loading the trained models…")
def predictors():
    from models.predictor import GRUPredictor, SavedPredictor
    sim = SavedPredictor("sim")          # XGBoost before PyTorch: their OpenMP runtimes clash otherwise
    gru = GRUPredictor("sim")
    real = SavedPredictor("real") if (SAVED / "real_meta.json").exists() else None
    return {"rf": sim, "gru": gru, "real": real}


@st.cache_data(show_spinner="Simulating… large runs with 200+ users can take a few seconds")
def simulate(mobility, n_ue, duration, seed, compare):
    return run_live(mobility, n_ue, duration, seed, schemes=("baseline", compare),
                    predictors={k: v for k, v in predictors().items() if k in ("rf", "gru")})


@st.cache_data(show_spinner="Simulating… large runs with 200+ users can take a few seconds")
def simulate_manual(n_ue, speed, duration, seed, hys, ttt_ms, compare):
    return run_manual(n_ue, speed, duration, seed, hys, ttt_ms / 1000, compare,
                      predictors={k: v for k, v in predictors().items() if k in ("rf", "gru")})


# ---------------------------------------------------------------- layout helpers
def html(s):
    st.markdown(s, unsafe_allow_html=True)


def page_head(eyebrow, title, lede=""):
    html(f"<div class='eyebrow'>{eyebrow}</div><div class='page-title'>{title}</div>"
         + (f"<div class='lede'>{lede}</div>" if lede else ""))


def h2(title, sub=""):
    html(f"<div class='h2'>{title}</div>" + (f"<div class='h2-sub'>{sub}</div>" if sub else ""))


def stats(items):
    """items: (value, label, sub, css class of value) tuples, shown as one hairline-separated row."""
    cells = "".join(f"<div class='stat'><div class='v {c}'>{v}</div><div class='l'>{l}</div>"
                    f"<div class='s'>{s}</div></div>" for v, l, s, c in items)
    html(f"<div class='stats'>{cells}</div>")


def note(text):
    html(f"<div class='note'>{text}</div>")


def missing(what, command):
    note(f"<b>{what} is not available yet.</b> Create it from the project folder:")
    st.code(command, language="bash")


def link(key, label):
    if key in PAGES:
        st.page_link(PAGES[key], label=label, icon=":material/arrow_forward:")


def pct(x):
    return f"{x:+.0f}%".replace("-", "−")


# ---------------------------------------------------------------- Overview
def overview():
    head = read_json("experiment_headline.json")
    best = read_json("best_settings.json")
    html("<div class='eyebrow'>Wireless Mobile Communication · Review 2</div>"
         "<div class='hero-title'>Handovers that know <em>how fast you're moving.</em></div>"
         "<div class='hero-lede'>Every few seconds, a phone on the move asks the network the same question: "
         "<i>should I switch to the next tower now?</i> Today the network answers it the same way for someone "
         "strolling down the street and for a car doing 120 km/h. So fast users lose the connection before the "
         "switch completes, and slow users bounce back and forth between towers. "
         "<b>MobiShift gives every user the answer that fits how they move.</b></div>")
    c = st.columns([1, 1, 3])
    with c[0]:
        link("live", "Watch it live")
    with c[1]:
        link("results", "See the evidence")

    if head:
        ms = head["schemes"]["mobishift"]
        ch = ms["change_vs_baseline_pct"]
        stats([(pct(ch["rlf_per_min"]), "dropped connections", "radio link failures per user-minute", "good"),
               (pct(ch["return5s_per_min"]), "back-and-forth handovers", "returns to the old cell within 5 s", "good"),
               (pct(ch["cost"]), "combined cost", "the score MobiShift was tuned for", "good"),
               (ms["paired_wins_vs_baseline"].replace("/", " of "), "test scenarios won",
                "never seen during development", ""),
               (f"{ms['throughput_mbps']:.1f}", "Mbit/s per user", f"baseline {head['schemes']['baseline']['throughput_mbps']:.1f}: no speed lost", "")])
        st.caption(f"Compared with the best single fixed setting of today's standard (3GPP A3), on "
                   f"{head['runs_per_scheme']} paired test runs: 3 user types × 5 unseen scenarios, "
                   f"{head['setup']['n_ue']} users × {head['setup']['duration_s']:.0f} s each.")
    else:
        missing("The final results", ".venv/bin/python -m controller.experiment")

    h2("The problem", "One fixed rule, two opposite failures.")
    left, right = st.columns([3, 2], gap="large")
    if (FIGURES / "problem.png").exists():
        left.image(str(FIGURES / "problem.png"), width="stretch")
    right.markdown(
        "Handover today follows the 3GPP **A3 rule**: switch when the neighbouring tower is stronger by a "
        "margin (**Hys**) for a short waiting time (**TTT**). Both are fixed, network-wide.\n\n"
        "- **Left — a fast car.** The signal collapses while the phone is still waiting out the rule: "
        "the link drops (**radio link failure**).\n"
        "- **Right — a pedestrian at a cell edge.** The two towers keep swapping places: the phone "
        "bounces between them (**ping-pong**).\n\n"
        "Make the rule stricter and cars drop more; make it looser and walkers bounce more.")
    if best:
        pm = best["per_mobility"]
        note(f"Testing all 66 combinations proves it: the best margin is <b>{pm['pedestrian']['hys_db']:g} dB</b> for "
             f"walkers, <b>{pm['vehicular']['hys_db']:g} dB</b> for city cars and <b>{pm['highway']['hys_db']:g} dB</b> "
             f"on the highway. A single fixed value can't be right for all three.")

    h2("How MobiShift works", "Three additions on top of the standard rule, decided per user every 0.1 seconds.")
    pm = best["per_mobility"] if best else None
    guard = (read_json("controller_settings.json") or {}).get("schemes", {}).get("mobishift", {}).get("params", {})
    speeds = (f"{pm['pedestrian']['hys_db']:g} / {pm['vehicular']['hys_db']:g} / {pm['highway']['hys_db']:g} dB "
              "for walking / city / highway") if pm else "per user type"
    html("<div class='steps'>"
         "<div class='step'><div class='n'>01</div><div class='t'>Read the speed</div>"
         "<div class='d'>Each user gets the margin that suits how fast they move, instead of one value for "
         f"everyone.</div><div class='k'>{speeds}</div></div>"
         "<div class='step'><div class='n'>02</div><div class='t'>Predict the handover</div>"
         "<div class='d'>An AI model reads the last two seconds of signal and spots a handover coming about "
         "two-thirds of a second early, so the switch happens before the link weakens.</div>"
         "<div class='k'>XGBoost, compared against 4 other models including a GRU network</div></div>"
         "<div class='step'><div class='n'>03</div><div class='t'>Stop the bounce</div>"
         "<div class='d'>Right after a switch, going back to the old tower needs a clearly better signal, so a "
         "momentary fade can't pull the phone back.</div>"
         f"<div class='k'>{guard.get('guard_s', 3):g} s guard, +{guard.get('guard_margin_db', 2):g} dB</div></div>"
         "</div>")

    h2("What we found", "Including the parts that did not work as hoped.")
    items = []
    if head:
        sc = head["schemes"]
        items.append(f"<b>It works across the board.</b> MobiShift beat the standard in "
                     f"{sc['mobishift']['paired_wins_vs_baseline'].replace('/', ' of ')} test scenarios, with the same "
                     "number of handovers and the same data speed.")
        items.append(f"<b>Knowing the speed matters most.</b> Speed-based settings alone cut the cost by "
                     f"{-sc['speed_only']['change_vs_baseline_pct']['cost']:.0f}%; adding the bounce guard reaches "
                     f"{-sc['speed_guard']['change_vs_baseline_pct']['cost']:.0f}%. The AI prediction adds the last "
                     f"step to {-sc['mobishift']['change_vs_baseline_pct']['cost']:.0f}%, mainly by preventing dropped "
                     "connections — a real but smaller effect.")
    sim_meta = saved_meta("sim")
    if sim_meta:
        items.append("<b>Simple beats deep.</b> A GRU neural network predicts handovers no better than XGBoost "
                     "(F1 0.60 for both), so the lighter model is the one deployed.")
    real = read_csv("models_real.csv")
    if real is not None and "random_forest" in set(real["model"]):
        r = real.set_index("model").loc["random_forest"]
        items.append(f"<b>Real 5G data is harder.</b> On real driving measurements the predictor catches "
                     f"{100 * r['detection_rate']:.0f}% of handovers about {r['mean_lead_s']:.1f} s early — weaker than "
                     "in simulation, because the real logs do not record the neighbouring towers.")
    items.append("<b>Pedestrians gain most; highways trade.</b> Walkers lose most of their dropped connections; on "
                 "the highway MobiShift removes bounce-backs but drops slightly more often.")
    html("<ul class='findings'>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")

    h2("Under the hood")
    left, right = st.columns([3, 2], gap="large")
    if (FIGURES / "architecture.png").exists():
        left.image(str(FIGURES / "architecture.png"), width="stretch")
    right.markdown(
        "- **Simulator:** 19 hexagonal cells, 3GPP path loss and shadowing, three mobility models\n"
        "- **Data:** 1.8 million labelled measurements + 82,836 real 5G samples\n"
        "- **Models:** rule, logistic regression, random forest, XGBoost, GRU\n"
        "- **Evaluation:** 90 paired test runs on scenarios never used for tuning\n"
        "- **Quality:** 40+ automated tests; every result rebuilds with one command")
    with st.expander("How to run the project"):
        st.markdown("Start this dashboard from the project folder:")
        st.code(".venv/bin/streamlit run demo/app.py", language="bash")
        st.markdown("Rebuild every result from scratch (about 4 minutes, in this order):")
        st.code(".venv/bin/python -m sim.sweep\n.venv/bin/python -m features.build_dataset\n"
                ".venv/bin/python -m features.real_traces\n.venv/bin/python -m models.train_classic --data sim\n"
                ".venv/bin/python -m models.train_classic --data real\n.venv/bin/python -m models.train_gru --data sim\n"
                ".venv/bin/python -m models.train_gru --data real\n.venv/bin/python -m controller.tune\n"
                ".venv/bin/python -m controller.experiment", language="bash")
        st.markdown("Check everything works: `.venv/bin/python -m pytest -q`")
    with st.expander("Suggested order for presenting (about 8 minutes)"):
        st.markdown(
            "1. **Overview** — the story, the headline numbers, how it works.\n"
            "2. **Parameter sweep** — switch between Pedestrian and Highway: the best margin moves.\n"
            "3. **Live simulation** — Manual setup, 60 km/h, 4 dB / 640 ms, 240 users; press Run, then Play, "
            "and watch the dropped-connection counters.\n"
            "4. **Results** — the table, the per-type chart, and what each part contributes.\n"
            "5. **Prediction models** and **Real 5G traces** — the AI part, and where it is weaker.")


# ---------------------------------------------------------------- Live simulation
def _kpi_strip(b, m):
    rows = []
    for key, label, fmt, lower_better in (("cost", "combined cost", "{:.3f}", True),
                                          ("rlf_per_min", "dropped connections / user-min", "{:.3f}", True),
                                          ("return5s_per_min", "returns within 5 s / user-min", "{:.3f}", True),
                                          ("ho_per_min", "handovers / user-min", "{:.2f}", True),
                                          ("throughput_mbps", "Mbit/s per user", "{:.2f}", False)):
        d = m[key] - b[key]
        if abs(d) < 5e-4:
            sub, cls = f"baseline {fmt.format(b[key])} · same", ""
        else:
            better = (d < 0) == lower_better
            sub = f"baseline {fmt.format(b[key])} · {'+' if d > 0 else '−'}{fmt.format(abs(d))}"
            cls = "good" if better else "bad"
        rows.append((fmt.format(m[key]), label, sub, cls))
    stats(rows)


def live():
    page_head("Live demo", "Live simulation",
              "A city of 19 cell towers, 500 m apart. The same users move along the same paths in both maps — only "
              "the handover method differs. Change the scenario, press <b>Run simulation</b>, then <b>Play</b>.")
    if not models_ready():
        return missing("The trained models and controller settings",
                       ".venv/bin/python -m models.train_classic --data sim\n"
                       ".venv/bin/python -m models.train_gru --data sim\n.venv/bin/python -m controller.tune")
    mode = st.segmented_control("Mode", ["Automated scenario", "Manual setup"], default="Automated scenario",
                                help="Automated: realistic paths and speeds from a mobility model. "
                                     "Manual: you choose the speed, the distance and the baseline's A3 setting.")
    mode = mode or "Automated scenario"              # clicking the active option deselects it
    labels, hys, ttt_ms = {}, None, None
    if mode == "Manual setup":
        with st.form("manual"):
            html("<div class='h2-sub'>Every user moves at the same speed in a random direction, as in the "
                 "Review 1 prototype. You choose the setting today's standard uses.</div>")
            c = st.columns(4)
            n_ue = c[0].slider("Users", 1, 240, 60)
            speed = c[1].slider("Speed (km/h)", 1, 150, 60)
            distance = c[2].number_input("Distance each user travels (m)", 10, 10000, 1000, step=50)
            seed = int(c[3].number_input("Scenario number (seed)", 0, 999, 7, help=SEED_HELP))
            c = st.columns(4)
            preset = c[0].selectbox("Baseline A3 setting", list(A3_PRESETS), index=4)
            hys_c = c[1].slider("Custom Hys (dB)", 0.0, 10.0, 7.0, step=0.5, help="Used when the setting is Custom.")
            ttt_c = c[2].select_slider("Custom TTT (ms)", [40, 80, 160, 320, 640, 1280], 40,
                                       help="Used when the setting is Custom.")
            compare = c[3].selectbox("Compare with", COMPARE_OPTIONS, format_func=viz.LABELS.get)
            st.form_submit_button("Run simulation", type="primary")
        hys, ttt_ms = A3_PRESETS.get(preset) or (float(hys_c), int(ttt_c))
        wanted = float(distance) / (max(speed, 1) / 3.6)
        duration = round(float(np.clip(wanted, 1.0, MAX_DURATION_S)), 1)
        st.caption(f"{distance:,} m at {speed} km/h = {wanted:,.1f} s of simulated time"
                   + (f" — capped at {MAX_DURATION_S} s, so each user travels {speed / 3.6 * duration:,.0f} m."
                      if wanted > MAX_DURATION_S else "")
                   + (" — raised to the 1 s minimum." if wanted < 1.0 else ""))
        res = simulate_manual(int(n_ue), int(speed), duration, seed, float(hys), int(ttt_ms), compare)
        labels = {"baseline": f"Baseline A3 ({hys:g} dB / {ttt_ms} ms)"}
    else:
        with st.form("auto"):
            html("<div class='h2-sub'>Paths and speeds come from a mobility model: random walking for "
                 "pedestrians, a street grid for city cars, smooth fast driving for the highway.</div>")
            c = st.columns([1.3, 1, 1, 0.9, 1.3])
            mobility = c[0].selectbox("User type", ["vehicular", "highway", "pedestrian"], format_func=MOBILITY_LABEL.get)
            n_ue = c[1].slider("Users", 1, 240, 20)
            duration = c[2].slider("Duration (s)", 30, MAX_DURATION_S, 60, step=30)
            seed = int(c[3].number_input("Scenario number (seed)", 0, 999, 7, help=SEED_HELP))
            compare = c[4].selectbox("Compare with", COMPARE_OPTIONS, format_func=viz.LABELS.get)
            st.form_submit_button("Run simulation", type="primary")
        res = simulate(mobility, int(n_ue), int(duration), seed, compare)

    base_label = labels.get("baseline", "today's standard")
    h2(f"{viz.LABELS[compare]} vs {base_label}",
       "Big number = the compared method; underneath, the baseline and the difference (green = better).")
    _kpi_strip(res.runs["baseline"].kpi, res.runs[compare].kpi)
    st.caption("One short run is noisy; the Results page averages 90 runs.")

    with st.expander("How are Hys and TTT chosen in this run?"):
        best = read_json("best_settings.json")
        params = (read_json("controller_settings.json") or {}).get("schemes", {}).get(compare, {}).get("params", {})
        if mode == "Manual setup":
            st.markdown(f"- **Baseline:** the setting you chose, **{hys:g} dB / {ttt_ms} ms**, for every user.")
        elif best:
            st.markdown(f"- **Baseline:** one setting for every user, **{best['best_fixed']['hys_db']:g} dB / "
                        f"{best['best_fixed']['ttt_ms']} ms** — the best single fixed setting out of all 66 tested "
                        "(Parameter sweep page).")
        if best:
            pm = best["per_mobility"]
            st.markdown(f"- **{viz.LABELS[compare]}:** chooses per user, every 0.1 s, from that user's current speed: "
                        f"below 10 km/h **{pm['pedestrian']['hys_db']:g} dB**, 10–70 km/h **{pm['vehicular']['hys_db']:g} dB**, "
                        f"above 70 km/h **{pm['highway']['hys_db']:g} dB** (TTT {pm['vehicular']['ttt_ms']} ms) — the "
                        "best setting per user type from the same sweep.")
        extra = []
        if "threshold" in params:
            extra.append(f"the AI hands over early when it is at least {100 * params['threshold']:.0f}% sure and the "
                         f"neighbour is within {params.get('relief_db', 0):g} dB of the A3 margin")
        if "guard_s" in params:
            extra.append(f"returning to the previous cell within {params['guard_s']:g} s needs "
                         f"{params['guard_margin_db']:g} dB extra")
        if extra:
            st.markdown("- On top of that, " + "; ".join(extra) + ". Tuned on separate validation scenarios.")
        st.markdown("- **Scenario number (seed):** " + SEED_HELP)

    h2("Cell map", "Press Play: the scoreboards and the running totals count up as the users move.")
    st.plotly_chart(viz.live_map(res, ("baseline", compare), labels=labels), width="stretch", config=PLOT)
    st.caption("Grey line = connection to the serving tower (▲). Orange dot = handover in the last second; "
               "red ✕ = radio link failure.")

    h2("Follow one user", "Signal strength, serving tower and the AI's prediction for a single user.")
    run = res.runs[compare]
    n = res.traj.shape[0]
    busiest = sorted(range(n), key=lambda u: -sum(h[0] == u for h in run.handovers))
    ue = st.selectbox("User (busiest first)", busiest,
                      format_func=lambda u: f"User {u} — {sum(h[0] == u for h in run.handovers)} handovers, "
                                            f"{sum(r[0] == u for r in run.rlfs)} dropped connections")
    thr = params.get("threshold") if compare in ("mobishift", "mobishift_gru") else None
    st.plotly_chart(viz.user_timeline(res, int(ue), ("baseline", compare), thr, labels=labels), width="stretch",
                    config=PLOT)
    if run.prob is not None:
        st.caption(f"MobiShift handed over early {run.early_ho} times in this run.")
    elif compare in ("mobishift", "mobishift_gru"):
        st.caption("The run is shorter than the 1 s the AI needs before it can predict, so no prediction is shown.")


# ---------------------------------------------------------------- Results
def results():
    head, runs = read_json("experiment_headline.json"), read_csv("experiment_runs.csv")
    page_head("Evidence", "Results",
              "Six handover methods, each run on the same 15 test scenarios that were never used to build or tune "
              "anything. Lower is better for every number except throughput.")
    if head is None or runs is None:
        return missing("The final results", ".venv/bin/python -m controller.experiment")
    sc = head["schemes"]
    stats([(pct(sc[s]["change_vs_baseline_pct"]["cost"]), viz.LABELS[s], f"cost {sc[s]['cost']:.3f} · won "
            f"{sc[s]['paired_wins_vs_baseline']}", "good" if sc[s]["change_vs_baseline_pct"]["cost"] < 0 else "")
           for s in ("speed_only", "speed_guard", "mobishift", "mobishift_gru") if s in sc])
    st.caption(f"Change in combined cost versus {viz.LABELS['baseline']} (cost = dropped connections + 0.5 × "
               "returns within 5 s, per user-minute). Won = paired test runs beating the baseline.")

    h2("All methods", "Speed-only = per-speed settings. Speed + guard = adds the bounce guard. ML-only = AI "
                      "prediction alone. MobiShift = all three parts.")
    rows = [{"Method": viz.LABELS.get(s, s), "Cost": v["cost"], "Δ cost %": v["change_vs_baseline_pct"]["cost"],
             "RLF/min": v["rlf_per_min"], "Returns <5 s/min": v["return5s_per_min"],
             "Returns <10 s/min": v["return10s_per_min"], "Ping-pong <1 s/min": v["pingpong_per_min"],
             "HO/min": v["ho_per_min"], "Mbit/s": v["throughput_mbps"], "Won": v["paired_wins_vs_baseline"]}
            for s, v in sc.items()]
    num = lambda f: st.column_config.NumberColumn(format=f)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Δ cost %": num("%+.1f %%"), "Cost": num("%.3f"), "RLF/min": num("%.3f"),
                                "Returns <5 s/min": num("%.3f"), "Returns <10 s/min": num("%.3f"),
                                "Ping-pong <1 s/min": num("%.3f"), "HO/min": num("%.2f"), "Mbit/s": num("%.1f")})

    h2("By user type", "Mean over 5 test scenarios; error bars show the spread.")
    metrics = {"rlf_per_min": "Dropped connections per user-minute", "return5s_per_min": "Returns within 5 s per user-minute",
               "pingpong_per_min": "Ping-pong (<1 s) per user-minute", "ho_per_min": "Handovers per user-minute",
               "throughput_mbps": "Throughput (Mbit/s per user)", "cost": "Combined cost"}
    c1, c2 = st.columns([1, 1])
    metric = c1.selectbox("Metric", list(metrics), format_func=metrics.get)
    shown = c2.multiselect("Methods", viz.SCHEMES, default=viz.SCHEMES, format_func=viz.LABELS.get)
    shown = [s for s in viz.SCHEMES if s in shown] or ["baseline", "mobishift"]
    st.plotly_chart(viz.grouped_bars(runs, metric, metrics[metric], shown), width="stretch", config=PLOT)

    h2("The trade-off", "Bottom-left is best: fewer dropped connections and fewer back-and-forth handovers.")
    st.plotly_chart(viz.tradeoff(head, runs, shown), width="stretch", config=PLOT)
    html("<ul class='findings'>"
         "<li><b>MobiShift wins every paired run</b>, with the same handover rate and throughput as the baseline.</li>"
         "<li><b>Most of the gain comes from per-speed settings and the bounce guard;</b> the AI prediction adds a "
         "smaller, less consistent improvement (fewer dropped connections).</li>"
         "<li><b>ML-only equals the baseline:</b> at 7 dB / 40 ms the standard rule already fires on the first "
         "qualifying measurement, so there is nothing for a prediction to bring forward.</li>"
         "<li><b>Walkers gain most;</b> on the highway MobiShift trades fewer bounce-backs for more dropped "
         "connections.</li>"
         "<li><b>Bounce-backs are counted within 5 s, not only 1 s,</b> so the guard cannot hide them by delaying "
         "returns; the 10 s column confirms the result.</li></ul>")


# ---------------------------------------------------------------- Prediction models
def models_page():
    from models.predictor import PRETTY
    page_head("Evidence", "Prediction models",
              "The AI's job: from the last two seconds of measurements, say whether a handover is coming within "
              "the next second. Five approaches compared, from a one-line rule to a neural network.")
    data = st.segmented_control("Dataset", ["sim", "real"], default="sim",
                                format_func={"sim": "Simulated (within 1 s)", "real": "Real 5G (within 2 s)"}.get)
    data = data or "sim"
    table = read_csv(f"models_{data}.csv")
    meta = saved_meta(data)
    if table is None:
        return missing("The model results", f".venv/bin/python -m models.train_classic --data {data}")
    if meta and meta["best_model"] in set(table["model"]):
        b = table.set_index("model").loc[meta["best_model"]]
        stats([(PRETTY.get(meta["best_model"], meta["best_model"]), "deployed model", "best validation F1", ""),
               (f"{b['f1']:.2f}", "F1 score", "balance of hits and false alarms", ""),
               (f"{100 * b['detection_rate']:.0f}%", "handovers predicted", "warned at least once", ""),
               (f"{b['mean_lead_s']:.2f} s", "warning time", "on average, before the handover", ""),
               (f"{100 * b['precision']:.0f}%", "warnings correct", "precision", "")])
    h2("Model comparison")
    metric = st.selectbox("Metric", ["f1", "pr_auc", "precision", "recall", "detection_rate", "mean_lead_s"],
                          format_func={"f1": "F1", "pr_auc": "PR-AUC", "precision": "Precision", "recall": "Recall",
                                       "detection_rate": "Share of handovers predicted",
                                       "mean_lead_s": "Mean warning time (s)"}.get)
    st.plotly_chart(viz.model_bars(table, metric), width="stretch", config=PLOT)
    show = pd.DataFrame({"Model": table["model"].map(lambda m: PRETTY.get(m, m)), "F1": table["f1"],
                         "Precision": table["precision"], "Recall": table["recall"], "PR-AUC": table["pr_auc"],
                         "ROC-AUC": table["roc_auc"], "Handovers predicted": 100 * table["detection_rate"],
                         "Warning time (s)": table["mean_lead_s"]})
    num = lambda f: st.column_config.NumberColumn(format=f)
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={**{c: num("%.3f") for c in ("F1", "Precision", "Recall", "PR-AUC", "ROC-AUC")},
                                "Handovers predicted": num("%.1f %%"), "Warning time (s)": num("%.2f")})
    notes = []
    gru = read_json(f"models_{data}_gru.json")
    if gru:
        cs = gru["classic_same_rows"]
        notes.append(f"<b>GRU vs {PRETTY.get(cs['model'], cs['model'])}:</b> on the same test rows, F1 "
                     f"{gru['gru']['f1']:.3f} vs {cs['f1']:.3f}. The neural network brings no advantage here.")
    if meta and "target_model" in meta:
        t = meta["target_model"]
        notes.append(f"<b>Which tower?</b> A dedicated model picks the right target {100 * t['accuracy']:.1f}% of the "
                     f"time — the same as simply choosing the strongest neighbour "
                     f"({100 * t['strongest_neighbour_baseline']:.1f}%), so the controller does the simple thing.")
    if data == "real":
        notes.append("<b>Why real data scores lower:</b> the real logs record only the phone's own tower, not its "
                     "neighbours — the strongest clue in simulation. Still about 4× better than guessing.")
    for n_ in notes:
        note(n_)


# ---------------------------------------------------------------- Parameter sweep
def sweep_page():
    summ, best = read_csv("sweep_summary.csv"), read_json("best_settings.json")
    page_head("Evidence", "Parameter sweep",
              "Every combination of margin (Hys) and waiting time (TTT) — 66 in all — tested on every user type: "
              "5 scenarios × 100 users × 3 minutes each. This is where the baseline and MobiShift's speed settings come from.")
    if summ is None or best is None:
        return missing("The sweep results", ".venv/bin/python -m sim.sweep")
    c1, c2 = st.columns(2)
    mob = c1.segmented_control("User type", viz.MOBILITY, default="pedestrian",
                               format_func=lambda m: MOBILITY_LABEL[m].split(" (")[0]) or "pedestrian"
    metrics = {"rlf_per_min": "Dropped connections per user-minute", "return5s_per_min": "Returns within 5 s per user-minute",
               "pingpong_per_min": "Ping-pong (<1 s) per user-minute", "ho_per_min": "Handovers per user-minute",
               "cost": "Combined cost"}
    metric = c2.selectbox("Metric", list(metrics), format_func=metrics.get)
    order = [m for m in viz.MOBILITY if m in best["per_mobility"]]
    stats([(f"{best['best_fixed']['hys_db']:g} dB", "best fixed setting", f"TTT {best['best_fixed']['ttt_ms']} ms · "
            "the baseline", "")] +
          [(f"{best['per_mobility'][m]['hys_db']:g} dB", f"best for {MOBILITY_LABEL[m].split(' (')[0].lower()}",
            f"TTT {best['per_mobility'][m]['ttt_ms']} ms · used by MobiShift", "") for m in order])
    st.plotly_chart(viz.sweep_heatmap(summ, best, mob, metric, "per user-min"), width="stretch", config=PLOT)
    note("<b>Reading the heatmap:</b> fast users want a <b>larger</b> margin with a short TTT — they cross cell edges "
         "quickly, so the handover is still on time and the margin filters out signal fades. Slow users want a "
         "<b>smaller</b> margin — a large one traps them in a fading cell. One fixed setting cannot suit both.")


# ---------------------------------------------------------------- Real 5G traces
def real_page():
    from models.predictor import PRETTY
    page_head("Evidence", "Real 5G driving traces",
              "Measurements logged once per second by phones in cars on a commercial Irish LTE/5G network "
              "(Raca et al., ACM MMSys 2020). Shown: the test drives, never used for training.")
    path = ROOT / "data" / "real" / "raca_processed.parquet"
    try:
        df = pd.read_parquet(path)
    except (OSError, ValueError):
        return missing("The processed real traces", ".venv/bin/python -m features.real_traces")
    stats([(f"{df['trace'].nunique()}", "drives", "LTE / 5G-NSA", ""),
           (f"{int(df['ho_event'].sum()):,}", "real handovers", "cell identity changes", ""),
           (f"{len(df):,}", "measurements", "about one per second", "")])
    test = df[df["split"] == "test"]
    stretches = test.groupby("stretch_id").agg(n=("t", "size"), hos=("ho_event", "sum"), app=("app", "first"))
    stretches = stretches[stretches["n"] >= 60].sort_values("hos", ascending=False)
    if stretches.empty:
        return note("No test drive is long enough to show.")
    c1, c2 = st.columns([1, 1])
    sid = c1.selectbox("Drive segment", stretches.index,
                       format_func=lambda s: f"Segment {s} — {stretches.loc[s, 'app']}, "
                                             f"{stretches.loc[s, 'n']} s, {int(stretches.loc[s, 'hos'])} handovers")
    d = test[test["stretch_id"] == sid].sort_values("t")
    try:
        pred = predictors().get("real")
    except Exception:                                # noqa: BLE001 - models are optional on this page
        pred = None
    prob = pred.predict_proba(d[pred.features].to_numpy(np.float32)) if pred else None
    t_max = float(d["t"].max())
    if t_max > 300:
        starts = list(range(0, int(t_max - 300) + 1, 30))
        busiest = max(starts, key=lambda a: int(d.loc[(d["t"] >= a) & (d["t"] < a + 300), "ho_event"].sum()))
        start = c2.slider("Window start (s) — 5 minutes shown", 0, int(t_max - 300), busiest, step=30)
        keep = ((d["t"] >= start) & (d["t"] < start + 300)).to_numpy()
        d, prob = d[keep], (prob[keep] if prob is not None else None)
    st.plotly_chart(viz.real_trace(d, prob, pred.threshold if pred else None), width="stretch", config=PLOT)
    if prob is None:
        note("The real-data model is not trained yet, so only the measurements are shown: "
             "<code>.venv/bin/python -m models.train_classic --data real</code>")
    elif len(d):
        hits = d["ho_next"].to_numpy() == 1
        flagged = prob >= pred.threshold
        rate = lambda m: f"{flagged[m].mean():.0%}" if m.any() else "n/a"
        st.caption(f"Model: {PRETTY.get(pred.name, pred.name)}. In this window it warns on {rate(hits)} of the "
                   f"seconds just before a handover, and on {rate(~hits)} of the others.")

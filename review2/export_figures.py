"""Export the Review 2 deck figures (same Plotly style as the dashboard).

  .venv/bin/python review2/export_figures.py  -> review2/figures/*.png
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go

from demo import viz
from demo.live import run_manual

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
R = ROOT / "results"
head = json.loads((R / "experiment_headline.json").read_text())
best = json.loads((R / "best_settings.json").read_text())
runs = pd.read_csv(R / "experiment_runs.csv")
summ = pd.read_csv(R / "sweep_summary.csv")


def save(fig, name, w, h, **layout):
    fig.update_layout(font=dict(family="Arial", size=15), **layout)
    fig.write_image(OUT / name, width=w, height=h, scale=2)
    print("wrote", name)


for mob in ("pedestrian", "highway"):
    f = viz.sweep_heatmap(summ, best, mob, "rlf_per_min", "RLF / user-min")
    save(f, f"sweep_{mob}.png", 640, 480, title=dict(text=mob.capitalize(), x=0.02, font=dict(size=18)),
         margin=dict(l=60, r=20, t=50, b=80))
save(viz.model_bars(pd.read_csv(R / "models_sim.csv"), "f1"), "models_sim.png", 760, 420,
     margin=dict(l=60, r=20, t=20, b=50))
save(viz.model_bars(pd.read_csv(R / "models_real.csv"), "f1"), "models_real.png", 760, 420,
     margin=dict(l=60, r=20, t=20, b=50))
for metric, label in (("rlf_per_min", "Dropped connections (RLF) per user-min"),
                      ("return5s_per_min", "Returns within 5 s per user-min")):
    f = viz.grouped_bars(runs, metric, label, ["baseline", "mobishift"])
    save(f, f"by_type_{metric.split('_')[0]}.png", 700, 430, margin=dict(l=70, r=20, t=20, b=60),
         legend=dict(orientation="h", y=1.08, x=0, yanchor="bottom"))
save(viz.tradeoff(head, runs), "tradeoff.png", 900, 520, margin=dict(l=70, r=20, t=20, b=60))

# ablation: score per method, same names and order as the deck's results table
names = {"baseline": "Baseline A3 (best fixed)", "speed_only": "Speed-only", "speed_guard": "Speed + guard",
         "ml_only": "AI-only", "mobishift": "MobiShift (XGBoost)", "mobishift_gru": "MobiShift (GRU)"}
cost = [head["schemes"][k]["cost"] for k in names]
f = go.Figure(go.Bar(y=list(names.values()), x=cost, orientation="h", marker_color=viz.PALETTE[0],
                     text=[f"{v:.3f}" for v in cost], textposition="outside", textfont_color=viz.INK))
f.update_yaxes(autorange="reversed")
f.update_xaxes(visible=False, range=[0, max(cost) * 1.18])
viz._style(f, showlegend=False)
f.update_yaxes(showgrid=False)
save(f, "ablation_score.png", 760, 560, margin=dict(l=10, r=20, t=50, b=10),
     title=dict(text="Score per method (lower is better)", x=0.02, font=dict(size=16, color=viz.MUTED)))

# live-demo map: manual setup, 60 km/h, baseline 4 dB / 640 ms, 240 users, last frame
res = run_manual(240, 60, 60.0, 7, 4.0, 0.64, "mobishift")
f = viz.live_map(res, ("baseline", "mobishift"), labels={"baseline": "Baseline A3 (4 dB / 640 ms)"})
last = f.frames[-1]
for idx, fr in zip(last.traces, last.data):
    f.data[idx].update(x=fr.x, y=fr.y)
f.layout.annotations = last.layout.annotations
f.layout.updatemenus, f.layout.sliders = [], []
f.update_layout(margin=dict(l=10, r=10, t=140, b=20))
save(f, "live_demo.png", 1300, 900)
k = res.runs
print("live demo RLF/min:", round(k["baseline"].kpi["rlf_per_min"], 3), "vs", round(k["mobishift"].kpi["rlf_per_min"], 3))
counts = {s: {"handovers": len(k[s].handovers), "rlf": len(k[s].rlfs)} for s in ("baseline", "mobishift")}
(OUT / "live_demo.json").write_text(json.dumps({"setup": {"users": 240, "speed_kmh": 60, "distance_m": 1000,
                                                          "duration_s": 60, "baseline": "4 dB / 640 ms", "seed": 7},
                                                **counts}, indent=2))
print(counts)

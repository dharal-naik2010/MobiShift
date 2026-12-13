"""Plotly figures for the dashboard (pure functions: data in, figure out)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# validated categorical palette (dataviz check), fixed order; text never uses series colours
SCHEMES = ["baseline", "speed_only", "speed_guard", "ml_only", "mobishift", "mobishift_gru"]
from models.predictor import deployed_name  # noqa: E402

_CLASSIC = deployed_name("sim")
LABELS = {"baseline": "Baseline A3 (best fixed)", "speed_only": "Speed-only", "speed_guard": "Speed + guard",
          "ml_only": f"ML-only ({_CLASSIC})", "mobishift": f"MobiShift ({_CLASSIC})", "mobishift_gru": "MobiShift (GRU)"}
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
COLOR = dict(zip(SCHEMES, PALETTE))
INK, MUTED, GRID = "#1f2328", "#5f6b73", "#e6e6e6"
HO_COLOR, RLF_COLOR, UE_COLOR = "#eb6834", "#c62828", "#2a78d6"
MOBILITY = ["pedestrian", "vehicular", "highway"]

BASE_LAYOUT = dict(template="plotly_white", font=dict(family="Inter, Arial, sans-serif", size=13, color=INK),
                   margin=dict(l=60, r=20, t=60, b=50), hoverlabel=dict(font_size=12),
                   legend=dict(orientation="h", yanchor="top", y=-0.15, x=0))


def _style(fig, **kw):
    fig.update_layout(**{**BASE_LAYOUT, **kw})
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#999")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#999")
    return fig


# ---------------------------------------------------------------- live map
def _hex_outline(sites, isd):
    r = isd / np.sqrt(3)
    ang = np.deg2rad(np.arange(0, 361, 60))
    xs, ys = [], []
    for cx, cy in sites:
        xs += list(cx + r * np.cos(ang)) + [None]
        ys += list(cy + r * np.sin(ang)) + [None]
    return xs, ys


def _frame_traces(res, run, k, stride):
    """Dynamic traces for one scheme at step k: association lines, users, recent HO, recent RLF."""
    pos = res.traj[:, k]
    serv = run.serving[:, k]
    site = res.sites[serv]
    lx = np.c_[pos[:, 0], site[:, 0], np.full(len(pos), np.nan)].ravel()
    ly = np.c_[pos[:, 1], site[:, 1], np.full(len(pos), np.nan)].ravel()
    t_now = k * res.dt
    recent_ho = {u for u, t, *_ in run.handovers if t_now - 1.0 < t <= t_now}
    recent_rlf = {u for u, t, *_ in run.rlfs if t_now - 1.0 < t <= t_now}
    many = len(pos) > 60                              # keep large runs light: no per-user hover text
    hover = None if many else [f"UE {u} · serving cell {serv[u]} · SINR {run.sinr[u, k]:.1f} dB"
                               for u in range(len(pos))]
    ho = sorted(recent_ho)
    rl = sorted(recent_rlf)
    return [
        go.Scatter(x=lx, y=ly, mode="lines", line=dict(color="#b8c2c8", width=0.6 if many else 1), hoverinfo="skip"),
        go.Scatter(x=pos[:, 0], y=pos[:, 1], mode="markers", marker=dict(size=5 if many else 8, color=UE_COLOR,
                   line=dict(color="white", width=0.5 if many else 1)), text=hover,
                   hoverinfo="skip" if many else "text"),
        go.Scatter(x=pos[ho, 0] if ho else [], y=pos[ho, 1] if ho else [], mode="markers",
                   marker=dict(size=15, color=HO_COLOR, line=dict(color="white", width=2)),
                   text=[f"UE {u}: handover" for u in ho], hoverinfo="text"),
        go.Scatter(x=pos[rl, 0] if rl else [], y=pos[rl, 1] if rl else [], mode="markers",
                   marker=dict(size=16, color=RLF_COLOR, symbol="x", line=dict(width=0)),
                   text=[f"UE {u}: radio link failure" for u in rl], hoverinfo="text"),
    ]


def _event_times(run, return_window_s=5.0):
    """Sorted times of handovers, radio link failures and bounce-backs (return within 5 s)."""
    ho = np.sort([h[1] for h in run.handovers])
    rlf = np.sort([r[1] for r in run.rlfs])
    last, ret = {}, []
    for u, t, src, dst, _ in sorted(run.handovers, key=lambda h: (h[0], h[1])):
        if u in last and last[u][2] == src and last[u][1] == dst and t - last[u][0] < return_window_s:
            ret.append(t)
        last[u] = (t, src, dst)
    return ho, rlf, np.sort(ret)


def _scoreboard(label, color, n_ho, n_rlf, n_ret):
    num = "font-weight:700"                                  # base size comes from the annotation font (22)
    small = f"font-size:12px;color:{MUTED}"
    return (f"<span style='font-size:14px'><b>{label}</b></span><br>"
            f"<span style='{num}'>{n_ho}</span> <span style='{small}'>handovers</span>"
            f"&nbsp;&nbsp;&nbsp;<span style='{num};color:{RLF_COLOR}'>{n_rlf}</span> "
            f"<span style='{small}'>dropped (RLF)</span>"
            f"&nbsp;&nbsp;&nbsp;<span style='{num};color:{HO_COLOR}'>{n_ret}</span> "
            f"<span style='{small}'>bounce-backs</span>")


def _difference(base, other, label):
    parts = []
    for name, d in (("handovers", other[0] - base[0]), ("dropped connections", other[1] - base[1]),
                    ("bounce-backs", other[2] - base[2])):
        parts.append(f"same {name}" if d == 0 else f"{abs(d)} {'fewer' if d < 0 else 'more'} {name}")
    return f"<b>So far, {label} vs baseline:</b> " + " · ".join(parts)


def live_map(res, schemes=("baseline", "mobishift"), isd=500.0, stride=None, labels=None):
    """Side-by-side animated cell maps with live scoreboards, plus running totals underneath.

    stride: steps per animation frame (default 0.5 s, coarser for long runs so there are at most
    ~120 frames). labels: optional overrides of the panel titles, e.g. a custom baseline setting.
    """
    L = {**LABELS, **(labels or {})}
    n = len(schemes)
    fig = make_subplots(rows=2, cols=n, horizontal_spacing=0.04, vertical_spacing=0.13, row_heights=[0.74, 0.26],
                        specs=[[{} for _ in range(n)], [{"colspan": n}] + [None] * (n - 1)])
    hx, hy = _hex_outline(res.sites, isd)
    steps = res.traj.shape[1]
    stride = stride or max(5, 5 * int(np.ceil(steps / 120 / 5)))
    keys = list(range(0, steps, stride))
    if keys[-1] != steps - 1:
        keys.append(steps - 1)                       # always end on the final moment, so totals match the run
    times = np.array(keys) * res.dt
    for c, s in enumerate(schemes, start=1):
        fig.add_trace(go.Scatter(x=hx, y=hy, mode="lines", line=dict(color="#c9d1d6", width=1),
                                 hoverinfo="skip", showlegend=False), 1, c)
        fig.add_trace(go.Scatter(x=res.sites[:, 0], y=res.sites[:, 1], mode="markers+text",
                                 marker=dict(symbol="triangle-up", size=10, color="#3c4a52"),
                                 text=[str(i) for i in range(len(res.sites))], textposition="top center",
                                 textfont=dict(size=9, color=MUTED), hoverinfo="text",
                                 hovertext=[f"Cell {i}" for i in range(len(res.sites))], showlegend=False), 1, c)
        for tr in _frame_traces(res, res.runs[s], 0, stride):
            tr.update(showlegend=False)
            fig.add_trace(tr, 1, c)
    dyn = [i for i in range(len(fig.data)) if i % 6 >= 2]          # 4 dynamic traces per map panel

    # running totals: one solid line (handovers) and one dotted line (RLF) per scheme, growing per frame
    events = {s: _event_times(res.runs[s]) for s in schemes}
    cum = {s: [np.searchsorted(ev, times, side="right") for ev in events[s]] for s in schemes}
    for s in schemes:
        for j, dash in ((0, "solid"), (1, "dot")):
            dyn.append(len(fig.data))
            fig.add_trace(go.Scatter(x=times[:1], y=cum[s][j][:1], mode="lines", showlegend=False,
                                     line=dict(color=COLOR.get(s, PALETTE[0]), width=3 if j == 0 else 2, dash=dash),
                                     hovertemplate=("handovers" if j == 0 else "RLF") + ": %{y}<extra>" + L[s] + "</extra>"),
                          2, 1)
    ymax = max(int(cum[s][0][-1]) for s in schemes)
    fig.update_xaxes(range=[0, times[-1] + res.dt], ticksuffix=" s", row=2, col=1)
    fig.update_yaxes(range=[0, max(ymax, 1) * 1.12], title_text="running total", row=2, col=1)

    # legend-only entries, so every symbol is explained even before the first event happens
    for name, marker, mode, line in (
            ("connection to serving cell", None, "lines", dict(color="#b8c2c8", width=2)),
            ("user", dict(size=8, color=UE_COLOR), "markers", None),
            ("handover (last 1 s)", dict(size=13, color=HO_COLOR), "markers", None),
            ("radio link failure (last 1 s)", dict(size=13, color=RLF_COLOR, symbol="x"), "markers", None),
            ("base station / cell id", dict(size=10, color="#3c4a52", symbol="triangle-up"), "markers", None)):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode=mode, marker=marker, line=line, name=name,
                                 hoverinfo="skip"), 1, 1)

    row2_top = fig.layout.yaxis3.domain[1] if n == 2 else fig.layout[f"yaxis{n + 1}"].domain[1]

    def annotations(i):
        t = times[i]
        counts = {s: tuple(int(c[i]) for c in cum[s]) for s in schemes}
        ann = [dict(text=_scoreboard(L[s], COLOR.get(s), *counts[s]), xref=f"x{'' if c == 0 else c + 1} domain",
                    yref="paper", x=0.5, y=1.0, yanchor="bottom", yshift=10, showarrow=False, align="center",
                    font=dict(size=22, color=INK), bgcolor="#f7f9fb", bordercolor=COLOR.get(s, "#ccc"),
                    borderwidth=2, borderpad=8)
               for c, s in enumerate(schemes)]
        base = counts[schemes[0]]
        lines = [_difference(base, counts[s], L[s]) for s in schemes[1:]]
        ann.append(dict(text=f"<span style='color:{MUTED}'>t = {t:.1f} s</span> · " + " | ".join(lines)
                         + f"<br><span style='font-size:11px;color:{MUTED}'>Running totals below: solid = handovers, "
                           f"dotted = radio link failures</span>",
                        xref="paper", yref="paper", x=0.5, y=row2_top + 0.015, yanchor="bottom", showarrow=False,
                        font=dict(size=13)))
        return ann

    frames = []
    for i, k in enumerate(keys):
        data = [tr for s in schemes for tr in _frame_traces(res, res.runs[s], k, stride)]
        data += [go.Scatter(x=times[:i + 1], y=cum[s][j][:i + 1]) for s in schemes for j in (0, 1)]
        frames.append(go.Frame(data=data, traces=dyn, name=str(k), layout=dict(annotations=annotations(i))))
    fig.frames = frames
    fig.layout.annotations = annotations(0)
    lim = 1.8 * isd
    for c in range(1, n + 1):
        fig.update_xaxes(range=[-lim, lim], visible=False, row=1, col=c)
        fig.update_yaxes(range=[-lim, lim], visible=False, scaleanchor=f"x{'' if c == 1 else c}", row=1, col=c)
    fig.update_xaxes(gridcolor=GRID, row=2, col=1)
    fig.update_yaxes(gridcolor=GRID, row=2, col=1)
    fig.update_layout(
        template="plotly_white", height=920, margin=dict(l=10, r=10, t=150, b=130),
        font=dict(family="Inter, Arial, sans-serif", color=INK),
        legend=dict(orientation="h", y=1.16, x=0.5, xanchor="center", yanchor="bottom"),
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.09, xanchor="left", yanchor="top",
                          showactive=False,
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=150, redraw=True), fromcurrent=True,
                                                         transition=dict(duration=0))]),
                                   dict(label="❚❚ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.16, len=0.84, y=-0.09, yanchor="top", currentvalue=dict(visible=False),
                      pad=dict(t=0, b=0),
                      steps=[dict(label=f"{k * res.dt:.0f} s" if round(k * res.dt * 10) % 50 == 0 else "",
                                  method="animate",
                                  args=[[str(k)], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for k in keys])])
    return fig


# ---------------------------------------------------------------- one user over time
def user_timeline(res, ue, schemes=("baseline", "mobishift"), threshold=None, labels=None):
    LABELS = {**globals()["LABELS"], **(labels or {})}
    t = np.arange(res.traj.shape[1]) * res.dt
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.45, 0.25, 0.3],
                        subplot_titles=["Serving-cell RSRP (L3-filtered)", "Serving cell", "MobiShift: P(handover within 1 s)"])
    for s in schemes:
        run = res.runs[s]
        rsrp = res.filt[ue, np.arange(len(t)), run.serving[ue]]
        fig.add_trace(go.Scatter(x=t, y=rsrp, name=LABELS[s], line=dict(color=COLOR[s], width=2),
                                 legendgroup=s, hovertemplate="%{y:.1f} dBm<extra>" + LABELS[s] + "</extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=t, y=run.serving[ue], name=LABELS[s], line=dict(color=COLOR[s], width=2, shape="hv"),
                                 legendgroup=s, showlegend=False,
                                 hovertemplate="cell %{y}<extra>" + LABELS[s] + "</extra>"), 2, 1)
        hos = [h for h in run.handovers if h[0] == ue]
        if hos:
            fig.add_trace(go.Scatter(x=[h[1] for h in hos], y=[res.filt[ue, int(round(h[1] / res.dt)), h[2]] for h in hos],
                                     mode="markers", marker=dict(symbol="diamond", size=9, color=COLOR[s],
                                                                 line=dict(color="white", width=1)),
                                     name=f"{LABELS[s]}: handover", legendgroup=s, showlegend=False,
                                     hovertemplate="handover %{x:.1f} s<extra>" + LABELS[s] + "</extra>"), 1, 1)
        rl = [r for r in run.rlfs if r[0] == ue]
        if rl:
            fig.add_trace(go.Scatter(x=[r[1] for r in rl], y=[res.filt[ue, int(round(r[1] / res.dt)), r[2]] for r in rl],
                                     mode="markers", marker=dict(symbol="x", size=11, color=RLF_COLOR),
                                     name="radio link failure", showlegend=False,
                                     hovertemplate="RLF %{x:.1f} s<extra>" + LABELS[s] + "</extra>"), 1, 1)
    best_other = np.sort(res.filt[ue], axis=1)[:, -1]
    fig.add_trace(go.Scatter(x=t, y=best_other, name="Strongest cell", line=dict(color="#9aa5ab", width=1, dash="dot"),
                             hovertemplate="%{y:.1f} dBm<extra>strongest cell</extra>"), 1, 1)
    ms = next((res.runs[s] for s in schemes if res.runs[s].prob is not None), None)
    if ms is not None:
        fig.add_trace(go.Scatter(x=t, y=ms.prob[ue], name="P(HO within 1 s)", line=dict(color=COLOR["mobishift"], width=2),
                                 showlegend=False, hovertemplate="%{y:.2f}<extra>P(HO)</extra>"), 3, 1)
        if threshold is not None:
            fig.add_hline(y=threshold, line=dict(color=MUTED, dash="dash", width=1), row=3, col=1,
                          annotation_text=f"threshold {threshold:.2f}", annotation_font_color=MUTED)
    fig.update_yaxes(title_text="dBm", row=1, col=1)
    fig.update_yaxes(title_text="cell id", row=2, col=1)
    fig.update_yaxes(title_text="probability", range=[0, 1.02], row=3, col=1)
    fig.update_xaxes(title_text="time (s)", row=3, col=1)
    return _style(fig, height=680, hovermode="x unified", margin=dict(l=60, r=20, t=100, b=50),
                  legend=dict(orientation="h", y=1.12, yanchor="bottom", x=0))


# ---------------------------------------------------------------- results
def grouped_bars(runs: pd.DataFrame, metric: str, ylabel: str, schemes=SCHEMES):
    fig = go.Figure()
    for s in schemes:
        g = runs[runs["scheme"] == s].groupby("mobility")[metric]
        mean, std = g.mean().reindex(MOBILITY), g.std().reindex(MOBILITY)
        fig.add_trace(go.Bar(x=[m.capitalize() for m in MOBILITY], y=mean, name=LABELS[s], marker_color=COLOR[s],
                             error_y=dict(type="data", array=std, thickness=1, width=3, color="#555"),
                             hovertemplate="%{x}: %{y:.3f}<extra>" + LABELS[s] + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.18, bargroupgap=0.06)
    fig.update_yaxes(title_text=ylabel, rangemode="tozero")
    return _style(fig, height=430)


def tradeoff(head: dict, runs: pd.DataFrame, schemes=SCHEMES):
    fig = go.Figure()
    seen = []
    for s in schemes:
        v = head["schemes"][s]
        g = runs[runs["scheme"] == s].groupby("seed")
        xy = (round(v["return5s_per_min"], 6), round(v["rlf_per_min"], 6))
        ring = xy in seen                                 # same point as an earlier scheme: draw a ring around it
        seen.append(xy)
        fig.add_trace(go.Scatter(
            x=[v["return5s_per_min"]], y=[v["rlf_per_min"]], mode="markers", name=LABELS[s],
            marker=dict(size=26 if ring else 15, color=COLOR[s], symbol="circle-open" if ring else "circle",
                        line=dict(color=COLOR[s] if ring else "white", width=3 if ring else 2)),
            error_x=dict(type="data", array=[g["return5s_per_min"].mean().std()], color=COLOR[s], thickness=1),
            error_y=dict(type="data", array=[g["rlf_per_min"].mean().std()], color=COLOR[s], thickness=1),
            hovertemplate=f"<b>{LABELS[s]}</b><br>returns <5 s: %{{x:.3f}}/min<br>RLF: %{{y:.3f}}/min"
                          f"<br>cost {v['cost']:.3f} ({v['change_vs_baseline_pct']['cost']:+.1f} %)<extra></extra>"))
    fig.update_xaxes(title_text="Returns to previous cell within 5 s, per UE-minute (lower is better)")
    fig.update_yaxes(title_text="RLF per UE-minute (lower is better)")
    return _style(fig, height=470)


def model_bars(table: pd.DataFrame, metric: str = "f1"):
    from models.predictor import PRETTY as names
    t = table.set_index("model").reindex([m for m in names if m in set(table["model"])])
    fig = go.Figure(go.Bar(x=[names[m] for m in t.index], y=t[metric], marker_color=PALETTE[0],
                           text=[f"{v:.2f}" for v in t[metric]], textposition="outside", textfont_color=INK,
                           hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
    fig.update_yaxes(title_text=metric.upper().replace("_", "-"), range=[0, max(0.8, float(t[metric].max()) * 1.18)])
    return _style(fig, height=380, showlegend=False)


def sweep_heatmap(summary: pd.DataFrame, best: dict, mobility: str, metric: str, label: str):
    g = summary[summary["mobility"] == mobility]
    grid = g.pivot(index="ttt_ms", columns="hys_db", values=f"{metric}_mean").sort_index()
    fig = go.Figure(go.Heatmap(z=grid.values, x=[f"{h:g}" for h in grid.columns], y=[str(t) for t in grid.index],
                               colorscale="Blues", colorbar=dict(title=label), text=np.round(grid.values, 2),
                               texttemplate="%{text}", textfont=dict(size=10),
                               hovertemplate="Hys %{x} dB · TTT %{y} ms<br>" + label + ": %{z:.3f}<extra></extra>"))
    pm, bf = best["per_mobility"][mobility], best["best_fixed"]
    for (h, t), col, dash, nm in (((pm["hys_db"], pm["ttt_ms"]), INK, "solid", f"best for {mobility}"),
                                  ((bf["hys_db"], bf["ttt_ms"]), RLF_COLOR, "dash", "best fixed (baseline)")):
        xi, yi = list(grid.columns).index(h), list(grid.index).index(t)
        fig.add_shape(type="rect", x0=xi - 0.5, x1=xi + 0.5, y0=yi - 0.5, y1=yi + 0.5,
                      line=dict(color=col, width=3, dash=dash))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=col, width=3, dash=dash), name=nm))
    fig.update_xaxes(title_text="Hys (dB)", type="category")
    fig.update_yaxes(title_text="TTT (ms)", type="category")
    return _style(fig, height=470, legend=dict(orientation="h", y=-0.2, x=0))


def real_trace(d: pd.DataFrame, prob: np.ndarray | None, threshold: float | None):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.6, 0.4],
                        subplot_titles=["Serving LTE cell RSRP (real measurement)", "Model: P(handover within 2 s)"])
    fig.add_trace(go.Scatter(x=d["t"], y=d["rsrp"], name="RSRP", line=dict(color=PALETTE[0], width=1.8),
                             hovertemplate="%{y:.0f} dBm<extra>RSRP</extra>"), 1, 1)
    ho = d[d["ho_event"] == 1]
    fig.add_trace(go.Scatter(x=ho["t"], y=ho["rsrp"], mode="markers", name="actual handover",
                             marker=dict(symbol="diamond", size=10, color=HO_COLOR, line=dict(color="white", width=1)),
                             hovertemplate="handover at %{x:.0f} s<extra></extra>"), 1, 1)
    if prob is not None:
        fig.add_trace(go.Scatter(x=d["t"], y=prob, name="P(HO)", line=dict(color=PALETTE[2], width=1.8),
                                 hovertemplate="%{y:.2f}<extra>P(HO)</extra>"), 2, 1)
        if threshold is not None:
            fig.add_hline(y=threshold, line=dict(color=MUTED, dash="dash", width=1), row=2, col=1,
                          annotation_text=f"threshold {threshold:.2f}", annotation_font_color=MUTED)
        for t in ho["t"]:
            fig.add_vline(x=t, line=dict(color=HO_COLOR, width=1, dash="dot"), row=2, col=1)
    fig.update_yaxes(title_text="dBm", row=1, col=1)
    fig.update_yaxes(title_text="probability", range=[0, 1.02], row=2, col=1)
    fig.update_xaxes(title_text="time in stretch (s)", row=2, col=1)
    return _style(fig, height=580, hovermode="x unified", margin=dict(l=60, r=20, t=100, b=50),
                  legend=dict(orientation="h", y=1.12, yanchor="bottom", x=0))
import os  # unused on purpose: Jenkins should fail the Lint stage

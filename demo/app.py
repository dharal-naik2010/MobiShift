"""MobiShift dashboard for evaluators.

  .venv/bin/streamlit run demo/app.py

Pages live in demo/pages.py. Every page is wrapped in pages.safe(), so a missing file or an
unexpected error shows a readable message instead of crashing the app.
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

import streamlit as st

from demo import pages as P

st.set_page_config(page_title="MobiShift", page_icon=str(HERE / "assets" / "icon.svg"), layout="wide",
                   initial_sidebar_state="expanded")
st.logo(str(HERE / "assets" / "logo.svg"), size="large", icon_image=str(HERE / "assets" / "icon.svg"))

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
  html, body, [class*="st-"], .stMarkdown, button, input, textarea, select {
    font-family: 'Inter', -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif;
  }
  /* keep Streamlit's icon font on icons, or their names show as text */
  [data-testid="stIconMaterial"], .material-symbols-rounded, [class*="material-symbols"] {
    font-family: 'Material Symbols Rounded' !important;
  }
  :root { --ink:#1f2328; --muted:#5f6b73; --line:#e7ebef; --tint:#f5f8fb; --blue:#2a78d6; --orange:#eb6834;
          --good:#127a4a; --bad:#b42318; }

  /* chrome */
  [data-testid="stHeader"] {background: transparent;}
  [data-testid="stDecoration"] {display: none;}
  .block-container {padding-top: 2.4rem; padding-bottom: 4rem; max-width: 1240px;}

  /* sidebar */
  [data-testid="stSidebar"] {background: #fbfcfd; border-right: 1px solid var(--line);}
  [data-testid="stSidebarNav"] a span {font-size: 0.93rem;}
  .side-foot {color: var(--muted); font-size: 0.8rem; line-height: 1.55; margin-top: 0.8rem;}
  .side-foot {color: var(--ink); line-height: 1.9;}
  .side-head {font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
              color: var(--muted); margin-bottom: 0.3rem;}

  /* typography */
  .eyebrow {font-size: 0.75rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
            color: var(--blue); margin-bottom: 0.35rem;}
  .page-title {font-size: 2.15rem; font-weight: 750; letter-spacing: -0.02em; line-height: 1.15; color: var(--ink);}
  .lede {font-size: 1.06rem; color: #3c4750; line-height: 1.6; max-width: 820px; margin: 0.6rem 0 0.4rem;}
  .h2 {font-size: 1.28rem; font-weight: 700; letter-spacing: -0.01em; margin: 2.4rem 0 0.25rem; color: var(--ink);}
  .h2-sub {color: var(--muted); font-size: 0.93rem; margin-bottom: 0.9rem; max-width: 860px;}

  /* hero */
  .hero-title {font-size: clamp(1.6rem, 2.9vw, 2.75rem); font-weight: 800; letter-spacing: -0.035em; line-height: 1.1;
               color: var(--ink); white-space: nowrap;}
  @media (max-width: 760px) { .hero-title {white-space: normal;} }
  .hero-title em {font-style: normal; color: var(--blue);}
  .hero-lede {font-size: 1.18rem; line-height: 1.6; color: #3c4750; max-width: 760px; margin: 1.1rem 0 1.2rem;}

  /* stat strip: numbers separated by hairlines, no cards */
  .stats {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); margin: 1.4rem 0 0.4rem;
          border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);}
  .stat {padding: 1.05rem 1.2rem 1rem;}
  .stat + .stat {border-left: 1px solid var(--line);}
  .stat .v {font-size: 2.05rem; font-weight: 750; letter-spacing: -0.03em; line-height: 1.1; color: var(--ink);}
  .stat .l {font-size: 0.86rem; color: var(--ink); margin-top: 0.3rem; font-weight: 500;}
  .stat .s {font-size: 0.78rem; color: var(--muted); margin-top: 0.15rem;}
  .stat .good {color: var(--good);} .stat .bad {color: var(--bad);}

  /* numbered steps */
  .steps {display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 2.2rem; margin-top: 0.6rem;}
  .step .n {font-size: 0.85rem; font-weight: 700; color: var(--orange); letter-spacing: 0.06em;}
  .step .t {font-size: 1.08rem; font-weight: 700; margin: 0.25rem 0 0.35rem; color: var(--ink);}
  .step .d {font-size: 0.95rem; color: #3c4750; line-height: 1.55;}
  .step .k {font-size: 0.85rem; color: var(--muted); margin-top: 0.45rem;}

  /* notes, findings, key-value lists */
  .note {background: var(--tint); border-radius: 10px; padding: 0.9rem 1.15rem; color: #2f3a42; font-size: 0.94rem;
         line-height: 1.55; margin: 0.8rem 0;}
  .note b {color: var(--ink);}
  .findings {list-style: none; padding: 0; margin: 0.4rem 0;}
  .findings li {padding: 0.75rem 0; border-bottom: 1px solid var(--line); font-size: 0.97rem; line-height: 1.55;
                color: #2f3a42;}
  .findings li b {color: var(--ink);}
  .kv {width: 100%; border-collapse: collapse; font-size: 0.93rem;}
  .kv td {padding: 0.6rem 0; border-bottom: 1px solid var(--line); color: #2f3a42;}
  .kv td:last-child {text-align: right; font-weight: 600; color: var(--ink);}

  /* widgets: lighter, less boxy */
  [data-testid="stForm"] {border: none; padding: 0; background: transparent;}
  [data-testid="stExpander"] details {border: none; border-top: 1px solid var(--line); border-radius: 0;}
  [data-testid="stExpander"] summary {padding-left: 0; font-weight: 600;}
  [data-testid="stPageLink"] a {border: 1px solid var(--line); border-radius: 8px; padding: 0.35rem 0.95rem;}
  [data-testid="stPageLink"] a:hover {background: var(--tint);}
  [data-testid="stCaptionContainer"] {color: var(--muted);}
</style>
""", unsafe_allow_html=True)

pages = {
    "Explore": [st.Page(P.safe(P.overview), title="Overview", icon=":material/home:", default=True)],
    "Live demo": [st.Page(P.safe(P.live), title="Live simulation", icon=":material/play_circle:", url_path="live")],
    "Evidence": [st.Page(P.safe(P.results), title="Results", icon=":material/leaderboard:", url_path="results"),
                 st.Page(P.safe(P.models_page), title="Prediction models", icon=":material/psychology:",
                         url_path="models"),
                 st.Page(P.safe(P.sweep_page), title="Parameter sweep", icon=":material/tune:", url_path="sweep"),
                 st.Page(P.safe(P.real_page), title="Real 5G traces", icon=":material/route:", url_path="real")],
}
P.PAGES.update({(p.url_path or "overview"): p for group in pages.values() for p in group})
nav = st.navigation(pages)
with st.sidebar:
    st.markdown("<div class='side-foot'><div class='side-head'>Project submitted by</div>"
                "1. Javin Trivedi<br>2. Sania Tanweer<br>3. Dharal Naik</div>", unsafe_allow_html=True)
nav.run()

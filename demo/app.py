"""MobiShift dashboard for evaluators.

  .venv/bin/streamlit run demo/app.py

Pages (demo/pages.py): overview, live simulation (baseline vs MobiShift on the same channel),
final results, prediction models, parameter sweep and real 5G traces. Everything is read from
results/ or computed live by the project's own simulator and models.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import streamlit as st

from demo import pages as P

st.set_page_config(page_title="MobiShift", layout="wide")

st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1380px;}
  /*page header */
  .ms-header {margin: 0 0 1.1rem 0;}
  .ms-title {font-size: 2rem; font-weight: 700; letter-spacing: -0.01em; line-height: 1.15;}
  .ms-sub {color: #5f6b73; font-size: 0.95rem; margin-top: 4px; max-width: 980px;}
  /*section titles */
  .ms-section {font-size: 1.12rem; font-weight: 650; margin: 1.4rem 0 0.6rem 0; padding-bottom: 6px;
               border-bottom: 1px solid #e6eaee;}
  /*overview banner */
  .ms-hero {background: #f4f7fb; border: 1px solid #e1e8f0; border-radius: 16px; padding: 26px 30px 22px;
            margin-bottom: 0.4rem;}
  .ms-hero-title {font-size: 2.5rem; font-weight: 750; letter-spacing: -0.02em;}
  .ms-hero-sub {font-size: 1.1rem; color: #3c4a52; margin-top: 4px;}
  .ms-chips {margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px;}
  .ms-chips span {background: #ffffff; border: 1px solid #dbe3eb; border-radius: 999px; padding: 4px 12px;
                  font-size: 0.85rem; color: #1f2328;}
  /*metric cards */
  [data-testid="stMetric"] {background: #ffffff; border: 1px solid #e3e8ec; border-radius: 12px;
                            padding: 14px 16px 10px; box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);}
  [data-testid="stMetricLabel"] p {color: #5f6b73; font-size: 0.86rem;}
  [data-testid="stMetricValue"] {font-size: 1.75rem;}
  /*sidebar */
  [data-testid="stSidebar"] {background: #f7f9fb; border-right: 1px solid #e6eaee;}
  .ms-brand {font-size: 1.25rem; font-weight: 700; margin-bottom: 2px;}
  .ms-brand-sub {color: #5f6b73; font-size: 0.85rem; line-height: 1.45;}
</style>
""", unsafe_allow_html=True)

pages = [st.Page(P.overview, title="Overview", default=True),
         st.Page(P.live, title="Live simulation", url_path="live"),
         st.Page(P.results, title="Results", url_path="results"),
         st.Page(P.models_page, title="Prediction models", url_path="models"),
         st.Page(P.sweep_page, title="Parameter sweep", url_path="sweep"),
         st.Page(P.real_page, title="Real 5G traces", url_path="real")]
with st.sidebar:
    st.markdown("<div class='ms-brand'>MobiShift</div>"
                "<div class='ms-brand-sub'>Mobility-aware handover prediction &amp; optimization<br><br>"
                "Wireless Mobile Communication · Review 2<br>"
                "Javin Trivedi · Sania Tanweer · Dharal Naik</div>", unsafe_allow_html=True)
    st.divider()
st.navigation(pages).run()

"""Every dashboard page renders without an exception (Streamlit's headless test harness)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = ["overview", "live", "results", "models_page", "sweep_page", "real_page"]


def _render(root, page):
    import sys
    sys.path.insert(0, root)
    from demo import pages
    getattr(pages, page)()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_function(_render, args=(str(ROOT), page), default_timeout=300).run()
    assert not at.exception, [e.message for e in at.exception]


def test_manual_run_single_user_and_custom_setting():
    from demo.live import run_manual
    res = run_manual(1, 120, 20, 3, 4.0, 0.64, "mobishift")
    assert res.traj.shape[0] == 1 and set(res.runs) == {"baseline", "mobishift"}
    speed = ((res.traj[0, 1:] - res.traj[0, :-1]) ** 2).sum(-1) ** 0.5 / res.dt * 3.6
    assert abs(speed.mean() - 120) < 1                     # every user moves at the chosen speed


def test_manual_mode_renders():
    def render(root):
        import sys
        sys.path.insert(0, root)
        import streamlit as st
        st.session_state.setdefault("init", True)
        from demo import pages
        pages.live()
    at = AppTest.from_function(render, args=(str(ROOT),), default_timeout=300).run()
    at.segmented_control[0].set_value("Manual setup").run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(at.slider) >= 3                             # users, speed and custom Hys controls are shown


# ---------------------------------------------------------------- robustness
def _render_empty(root, page, empty):
    """Render a page as if no results, models or data existed."""
    import sys
    from pathlib import Path
    sys.path.insert(0, root)
    from demo import live, pages
    saved = (pages.RESULTS, pages.SAVED, pages.ROOT, pages.FIGURES, live.ROOT, live.RESULTS)
    pages.RESULTS = pages.SAVED = pages.ROOT = pages.FIGURES = live.ROOT = live.RESULTS = Path(empty)
    try:
        getattr(pages, page)()
    finally:                                                 # tests share one process: put the paths back
        pages.RESULTS, pages.SAVED, pages.ROOT, pages.FIGURES, live.ROOT, live.RESULTS = saved


@pytest.mark.parametrize("page", PAGES)
def test_page_survives_missing_files(page, tmp_path):
    at = AppTest.from_function(_render_empty, args=(str(ROOT), page, str(tmp_path)), default_timeout=300).run()
    assert not at.exception, [e.message for e in at.exception]


def test_extreme_manual_runs_and_maps():
    from demo import viz
    from demo.live import run_manual
    for n_ue, speed, duration in ((1, 150, 1.0), (240, 1, 2.0), (240, 150, 3.0)):
        res = run_manual(n_ue, speed, duration, 0, 0.0, 1.28, "mobishift_gru")
        fig = viz.live_map(res, ("baseline", "mobishift_gru"))
        assert len(fig.frames) >= 1
        viz.user_timeline(res, 0, ("baseline", "mobishift_gru"), threshold=0.5)


def test_mode_switch_deselected():
    def render(root):
        import sys
        sys.path.insert(0, root)
        from demo import pages
        pages.live()
    at = AppTest.from_function(render, args=(str(ROOT),), default_timeout=300).run()
    at.segmented_control[0].set_value(None).run()            # clicking the active option deselects it
    assert not at.exception, [e.message for e in at.exception]

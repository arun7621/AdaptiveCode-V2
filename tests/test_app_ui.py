from __future__ import annotations

import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

ALL_PAGES = [
    "Dashboard",
    "Diagnostic Assessment",
    "Adaptive Practice",
    "Learning Analytics",
    "Model Comparison",
    "Research Overview",
    "Dataset Explorer",
    "Research Lab",
    "Benchmark Results",
    "Cross-Cohort Analysis",
    "Statistical Analysis",
    "Ablation Study",
    "Computational Efficiency",
    "Research Figures",
    "Profile",
    "About Project",
]


def test_streamlit_apptest_navigation_across_all_pages(tmp_path, monkeypatch):
    """
    End-to-end Streamlit AppTest smoke check on an isolated temporary DB:
      1. One-click demo login
      2. Click through every LEARNING, RESEARCH, and ACCOUNT sidebar view
      3. Verify zero unhandled exceptions on every page
    """
    monkeypatch.setenv("ADAPTIVECODE_DB_PATH", str(tmp_path / "apptest.db"))
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")

    at = AppTest.from_file(app_path, default_timeout=25)
    at.run()
    assert not at.exception

    # Click One-Click Examiner Demo Login button on auth screen
    login_btn = [b for b in at.button if "One-Click Examiner Demo Login" in (b.label or "")][0]
    login_btn.click()
    at.run()
    assert not at.exception

    # Visit every sidebar page in sequence
    for page_name in ALL_PAGES:
        nav_btns = [b for b in at.sidebar.button if b.label == page_name]
        assert nav_btns, f"Sidebar button for '{page_name}' not found!"
        nav_btns[0].click()
        at.run()
        assert not at.exception, f"Exception on page '{page_name}': {at.exception}"

from __future__ import annotations

import secrets

import streamlit as st

from database.db import init_db
from services.authentication import (
    authenticate_student,
    create_or_get_session_demo_student,
    get_student_active_model,
    get_student_by_id,
    register_student,
)
from services.live_models import LIVE_MODEL_INFO
from views.ablation_view import render_ablation_view
from views.about import render_about_view
from views.analytics_view import render_analytics_view
from views.benchmark_results import render_benchmark_results_view
from views.comparison import render_comparison_view
from views.cross_cohort import render_cross_cohort_view
from views.dashboard import render_dashboard
from views.dataset_explorer import render_dataset_explorer_view
from views.diagnostic_view import render_diagnostic_view
from views.efficiency_view import render_computational_efficiency_view
from views.figures_gallery import render_figures_gallery_view
from views.practice import render_practice_view
from views.profile import render_profile_view
from views.research_lab import render_research_lab_view
from views.research_overview import render_research_overview_view
from views.statistical_view import render_statistical_analysis_view
from views.ui_components import CLOUD_STORAGE_DISCLOSURE, inject_custom_css, render_page_header

st.set_page_config(
    page_title="AdaptiveCode V2 — Adaptive Programming & Research Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _bootstrap_database() -> bool:
    init_db()
    return True


NAV_SECTIONS: list[tuple[str, list[str]]] = [
    (
        "LEARNING",
        [
            "Dashboard",
            "Diagnostic Assessment",
            "Adaptive Practice",
            "Learning Analytics",
            "Model Comparison",
        ],
    ),
    (
        "RESEARCH",
        [
            "Research Overview",
            "Dataset Explorer",
            "Research Lab",
            "Benchmark Results",
            "Cross-Cohort Analysis",
            "Statistical Analysis",
            "Ablation Study",
            "Computational Efficiency",
            "Research Figures",
        ],
    ),
    (
        "ACCOUNT",
        [
            "Profile",
            "About Project",
            "Logout",
        ],
    ),
]

ALL_NAV_OPTIONS = [item for _, items in NAV_SECTIONS for item in items]


def _render_auth_screen() -> None:
    render_page_header(
        "AdaptiveCode V2",
        "An Adaptive Learning Framework Using Diagnostic-Initialized Knowledge Tracing for Personalized Programming Education",
        badge_text="Project ID: BT0932 • Galgotias University • Session 2026–27",
    )

    col_left, col_right = st.columns([1.25, 1.0], gap="large")

    with col_left:
        tab_login, tab_register = st.tabs(["Student Login", "Create Student Account"])

        with tab_login:
            with st.form("login_form"):
                identifier = st.text_input("Username or Email", placeholder="e.g., demo_student")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submit_login = st.form_submit_button("Sign In", type="primary", use_container_width=True)
                if submit_login:
                    student = authenticate_student(identifier, password)
                    if student is None:
                        st.error("Invalid username/email or password.")
                    else:
                        st.session_state["student_id"] = student["id"]
                        st.session_state["nav_page"] = "Dashboard"
                        st.rerun()

        with tab_register:
            with st.form("register_form"):
                reg_name = st.text_input("Full Name", placeholder="e.g., Kumar Arun")
                reg_user = st.text_input("Username", placeholder="letters, numbers, underscore (min 3 chars)")
                reg_email = st.text_input("Email Address", placeholder="student@university.edu")
                reg_pass = st.text_input("Password (min 6 characters)", type="password")
                reg_pass2 = st.text_input("Confirm Password", type="password")
                submit_reg = st.form_submit_button("Register Account", type="primary", use_container_width=True)

                if submit_reg:
                    if reg_pass != reg_pass2:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            new_student = register_student(
                                username=reg_user,
                                full_name=reg_name,
                                email=reg_email,
                                password=reg_pass,
                            )
                            st.session_state["student_id"] = new_student["id"]
                            st.session_state["nav_page"] = "Dashboard"
                            st.success("Account created! Signing you in...")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

    with col_right:
        st.markdown(
            """
            <div class="ac-card">
                <h3 style="margin-top:0;">Examiner Demonstration Access</h3>
                <p style="font-size:0.93rem; color:#475569;">
                    Launch a dedicated, visitor-isolated demo account with one click. Each browser session receives its own private demo record so concurrent examiners never overwrite or reset one another.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("One-Click Examiner Demo Login", type="primary", use_container_width=True):
            token = st.session_state.get("demo_visitor_token")
            if not token:
                token = secrets.token_hex(6)
                st.session_state["demo_visitor_token"] = token
            demo = create_or_get_session_demo_student(token)
            st.session_state["student_id"] = demo["id"]
            st.session_state["nav_page"] = "Dashboard"
            st.rerun()

        st.info(CLOUD_STORAGE_DISCLOSURE)

        st.markdown(
            """
            <div class="ac-card">
                <h4 style="margin-top:0;">Academic Capstone Team</h4>
                <p style="margin-bottom:0.2rem;"><strong>Students:</strong> Kumar Arun (23SCSE1010434) & Jayesh Kumar (24SCSE1010130)</p>
                <p style="margin-bottom:0.2rem;"><strong>Project Guide:</strong> Mr. Gazy Abbas, Assistant Professor</p>
                <p style="margin-bottom:0.2rem;"><strong>Project ID:</strong> BT0932 • Session 2026–27</p>
                <p style="margin-bottom:0;"><strong>Institution:</strong> School of Computer Science & Engineering, Galgotias University</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    _bootstrap_database()
    inject_custom_css()

    student_id = st.session_state.get("student_id")
    student = get_student_by_id(int(student_id)) if student_id is not None else None

    if student is None:
        st.session_state.pop("student_id", None)
        _render_auth_screen()
        return

    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in ALL_NAV_OPTIONS:
        st.session_state["nav_page"] = "Dashboard"

    active_page = st.session_state["nav_page"]
    active_model_key = get_student_active_model(int(student["id"]))
    active_model_short = LIVE_MODEL_INFO[active_model_key]["short"].split(":")[0]

    with st.sidebar:
        st.markdown("### AdaptiveCode V2")
        st.caption(f"Signed in as **{student['full_name']}**")
        badge_line = f"Active KT: **{active_model_short}**"
        if student["is_demo"]:
            badge_line += " • Examiner Demo"
        st.caption(badge_line)
        st.divider()

        for section_title, items in NAV_SECTIONS:
            st.markdown(f'<div class="ac-nav-section">{section_title}</div>', unsafe_allow_html=True)
            for item in items:
                btn_type = "primary" if active_page == item else "secondary"
                if st.button(item, key=f"nav_btn_{item}", type=btn_type, use_container_width=True):
                    st.session_state["nav_page"] = item
                    st.rerun()

        st.divider()
        st.caption("Capstone Project BT0932\nGalgotias University (2026–27)\n\nCloud SQLite storage is session-container ephemeral.")

    page = st.session_state["nav_page"]

    if page == "Logout":
        st.session_state.pop("student_id", None)
        st.session_state.pop("last_practice_feedback", None)
        st.session_state["nav_page"] = "Dashboard"
        st.rerun()
    elif page == "Dashboard":
        render_dashboard(student)
    elif page == "Diagnostic Assessment":
        render_diagnostic_view(student)
    elif page == "Adaptive Practice":
        render_practice_view(student)
    elif page == "Learning Analytics":
        render_analytics_view(student)
    elif page == "Model Comparison":
        render_comparison_view(student)
    elif page == "Research Overview":
        render_research_overview_view(student)
    elif page == "Dataset Explorer":
        render_dataset_explorer_view(student)
    elif page == "Research Lab":
        render_research_lab_view(student)
    elif page == "Benchmark Results":
        render_benchmark_results_view(student)
    elif page == "Cross-Cohort Analysis":
        render_cross_cohort_view(student)
    elif page == "Statistical Analysis":
        render_statistical_analysis_view(student)
    elif page == "Ablation Study":
        render_ablation_view(student)
    elif page == "Computational Efficiency":
        render_computational_efficiency_view(student)
    elif page == "Research Figures":
        render_figures_gallery_view(student)
    elif page == "Profile":
        render_profile_view(student)
    elif page == "About Project":
        render_about_view()


if __name__ == "__main__":
    main()

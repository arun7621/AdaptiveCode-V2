from __future__ import annotations

import streamlit as st

from services.analytics import get_dashboard_summary
from services.assessment import seed_demo_scripted_profile
from services.authentication import reset_demo_student_data, set_student_active_model
from services.live_models import LIVE_MODEL_INFO, LIVE_MODEL_KEYS
from views.ui_components import CLOUD_STORAGE_DISCLOSURE, render_kpi_card, render_page_header


def render_profile_view(student: dict) -> None:
    student_id = int(student["id"])
    render_page_header(
        "Student Profile & Examiner Controls",
        "Manage your AdaptiveCode V2 student profile, persisted knowledge-tracing model preference, and safe demo controls.",
        badge_text="Account & Preferences",
    )

    summary = get_dashboard_summary(student_id)
    active_model = summary["active_model"]

    c1, c2 = st.columns([1.2, 1.0], gap="large")
    with c1:
        st.subheader("Account Details")
        st.markdown(
            f"""
            <div class="ac-card">
                <p><strong>Full Name:</strong> {student['full_name']}</p>
                <p><strong>Username:</strong> <code>{student['username']}</code></p>
                <p><strong>Email:</strong> {student['email']}</p>
                <p><strong>Account Type:</strong> {'Examiner Demo Account' if student['is_demo'] else 'Standard Student Account'}</p>
                <p><strong>Active Knowledge-Tracing Model:</strong> {LIVE_MODEL_INFO[active_model]['short']}</p>
                <p><strong>Registered (UTC):</strong> {student['created_at']}</p>
                <p><strong>Last Login (UTC):</strong> {student['last_login_at'] or 'Current session'}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Active Model Preference")
        chosen = st.selectbox(
            "Default Model for Dashboard & Adaptive Practice:",
            options=list(LIVE_MODEL_KEYS),
            index=list(LIVE_MODEL_KEYS).index(active_model),
            format_func=lambda k: f"{LIVE_MODEL_INFO[k]['short']} ({LIVE_MODEL_INFO[k]['tag']})",
            key="profile_active_model_select",
        )
        if chosen != active_model:
            set_student_active_model(student_id, chosen)
            st.success(f"Active model updated to {LIVE_MODEL_INFO[chosen]['short']}.")
            st.rerun()

    with c2:
        st.subheader("Persistent Learning Summary")
        render_kpi_card(
            "Overall Estimated Mastery",
            f"{summary['overall_mastery'] * 100:.1f}%",
            f"Active: {LIVE_MODEL_INFO[active_model]['short']}",
        )
        render_kpi_card(
            "Diagnostic Status",
            summary["diagnostic_status"]["status"].replace("_", " ").title(),
            f"Recorded Responses: {summary['total_attempts']} (SQLite persistent)",
        )

    if student["is_demo"]:
        st.divider()
        st.subheader("Examiner Demonstration Mode Controls")
        st.info(
            f"Session-Isolated Demo Account (`{student['username']}`): Scripted Demonstration Profile runs "
            "15 diagnostic items + 6 practice questions through the normal assessment pipeline so examiners "
            "can immediately inspect Models A–E divergence. Actions here affect only your current browser demo account "
            "and never modify other visitors' sessions or registered accounts."
        )
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            if st.button("Initialize Scripted Demo Learning Profile", type="primary", use_container_width=True):
                seed_demo_scripted_profile(student_id, active_model=active_model)
                st.session_state.pop("last_practice_feedback", None)
                st.success("Scripted demonstration learning profile generated (15 diagnostic + 6 practice records).")
                st.rerun()
        with col_d2:
            confirm = st.checkbox("Confirm reset of this isolated Demo Session's data only")
            if st.button("Safe Reset Demo Data", type="secondary", disabled=not confirm, use_container_width=True):
                reset_demo_student_data(student_id)
                st.session_state.pop("last_practice_feedback", None)
                st.success("Demo Student data has been safely reset.")
                st.rerun()

    st.divider()
    st.caption(CLOUD_STORAGE_DISCLOSURE)

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from services.analytics import get_analytics_data, get_dashboard_summary
from services.assessment import seed_demo_scripted_profile
from services.authentication import reset_demo_student_data, set_student_active_model
from services.live_models import LIVE_MODEL_INFO, LIVE_MODEL_KEYS
from views.ui_components import (
    render_empty_state,
    render_kpi_card,
    render_mastery_bar,
    render_page_header,
)


def render_dashboard(student: dict) -> None:
    student_id = int(student["id"])
    render_page_header(
        f"Welcome back, {student['full_name']}",
        "Personalized overview of your Java programming mastery, active knowledge-tracing model, and next recommended exercise.",
        badge_text="AdaptiveCode V2 • Student Learning Dashboard",
    )

    if student.get("is_demo"):
        with st.container():
            st.info(
                "**Examiner Demonstration Mode:** You are signed into the isolated `demo_student` account. "
                "Use the quick actions below to initialize a scripted profile, reset demo data, or inspect research results."
            )
            d1, d2, d3, d4, d5 = st.columns(5)
            if d1.button("Seed Demo Profile", use_container_width=True):
                seed_demo_scripted_profile(student_id)
                st.session_state.pop("last_practice_feedback", None)
                st.success("Scripted demonstration diagnostic + 6 practice interactions recorded (labelled Demo Data).")
                st.rerun()
            if d2.button("Reset Demo Data", use_container_width=True):
                reset_demo_student_data(student_id)
                st.session_state.pop("last_practice_feedback", None)
                st.success("Demo student data safely reset.")
                st.rerun()
            if d3.button("Diagnostic", use_container_width=True):
                st.session_state["nav_page"] = "Diagnostic Assessment"
                st.rerun()
            if d4.button("Practice", use_container_width=True):
                st.session_state["nav_page"] = "Adaptive Practice"
                st.rerun()
            if d5.button("Benchmark", use_container_width=True):
                st.session_state["nav_page"] = "Benchmark Results"
                st.rerun()

    summary = get_dashboard_summary(student_id)
    active_model = summary["active_model"]
    analytics = get_analytics_data(student_id, model_name=active_model)

    # Active Model Switcher Bar
    mcol1, mcol2 = st.columns([1.4, 1.0])
    with mcol1:
        chosen_model = st.selectbox(
            "Active Knowledge-Tracing Model (Drives Mastery Display & Practice Recommendation):",
            options=list(LIVE_MODEL_KEYS),
            index=list(LIVE_MODEL_KEYS).index(active_model),
            format_func=lambda k: f"{LIVE_MODEL_INFO[k]['short']} — {LIVE_MODEL_INFO[k]['tag']}",
            key="dashboard_active_model_select",
        )
        if chosen_model != active_model:
            set_student_active_model(student_id, chosen_model)
            st.rerun()
    with mcol2:
        st.caption(
            f"**Selected Policy Info:** {LIVE_MODEL_INFO[active_model]['description']} "
            "(Switching models preserves all diagnostic & practice history without double-counting.)"
        )

    diag_status = summary["diagnostic_status"]
    diag_label = {
        "completed": "Completed (15/15)",
        "in_progress": f"In Progress ({diag_status['answered_count']}/{diag_status['total_questions']})",
        "not_started": "Not Started",
    }.get(diag_status["status"], "Not Started")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Estimated Overall Mastery",
            f"{summary['overall_mastery'] * 100:.1f}%",
            f"Active: {LIVE_MODEL_INFO[active_model]['short']}",
        )
    with c2:
        render_kpi_card(
            "Total Questions Attempted",
            str(summary["total_attempts"]),
            f"Diagnostic: {summary['diagnostic_attempts']} | Practice: {summary['practice_attempts']}",
        )
    with c3:
        acc_str = f"{summary['observed_accuracy'] * 100:.1f}%" if summary["total_attempts"] > 0 else "—"
        render_kpi_card(
            "Observed Answer Accuracy",
            acc_str,
            f"{summary['total_correct']}/{summary['total_attempts']} correct (distinct from latent mastery)",
        )
    with c4:
        render_kpi_card(
            "Diagnostic Status",
            diag_label,
            "5 Java topics × 3 items",
        )

    if diag_status["status"] != "completed":
        st.warning(
            "Your 15-question Diagnostic Assessment is not yet completed. Complete it to calibrate initial topic mastery."
        )
        if st.button("Start / Resume Diagnostic Assessment", type="primary"):
            st.session_state["nav_page"] = "Diagnostic Assessment"
            st.rerun()

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        st.subheader(f"Topic Mastery Profile ({LIVE_MODEL_INFO[active_model]['short']})")
        for t in summary["topic_stats"]:
            render_mastery_bar(
                topic=t["topic"],
                mastery=t["mastery_active"],
                diagnostic_initial=t["diagnostic_initial"],
                attempts=t["total_attempts"],
            )

        topic_chart_df = pd.DataFrame(
            [
                {
                    "Topic": t["topic"],
                    "Estimated Mastery (%)": t["mastery_active"] * 100.0,
                    "Observed Accuracy (%)": (t["observed_accuracy"] * 100.0) if t["observed_accuracy"] is not None else 0.0,
                }
                for t in summary["topic_stats"]
            ]
        ).melt(id_vars="Topic", var_name="Measure", value_name="Percentage")
        fig_bar = px.bar(
            topic_chart_df,
            x="Topic",
            y="Percentage",
            color="Measure",
            barmode="group",
            title="Estimated Latent Mastery vs. Observed Response Accuracy",
        )
        fig_bar.update_layout(yaxis_range=[0, 105], template="plotly_white", height=320)
        st.plotly_chart(fig_bar, use_container_width=True)

    with right_col:
        st.subheader("Focus Areas & Next Recommendation")
        weak = summary["weakest_topic"]
        strong = summary["strongest_topic"]

        s1, s2 = st.columns(2)
        with s1:
            render_kpi_card(
                "Strongest Topic",
                strong["topic"],
                f"Estimated Mastery: {strong['mastery_active'] * 100:.1f}%",
            )
        with s2:
            render_kpi_card(
                "Weakest Topic",
                weak["topic"],
                f"Estimated Mastery: {weak['mastery_active'] * 100:.1f}%",
            )

        rec = summary["recommended_next"]
        st.markdown(
            f"""
            <div class="ac-reason-box">
                <strong>Recommended Next Exercise ({LIVE_MODEL_INFO[active_model]['short']}):</strong>
                {rec.selected_topic} ({rec.selected_difficulty})<br/>
                <span style="font-size:0.88rem;">{rec.reason}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b_col1, b_col2 = st.columns(2)
        if b_col1.button("Practice Recommended Question", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "Adaptive Practice"
            st.rerun()
        if b_col2.button("Compare Models A–E Live", type="secondary", use_container_width=True):
            st.session_state["nav_page"] = "Model Comparison"
            st.rerun()

        st.subheader("Learning Progress Overview")
        st.progress(min(summary["diagnostic_attempts"] / 15.0, 1.0), text=f"Diagnostic Completion: {summary['diagnostic_attempts']}/15")
        prac_goal = 25
        st.progress(min(summary["practice_attempts"] / prac_goal, 1.0), text=f"Practice Milestone: {summary['practice_attempts']}/{prac_goal} exercises")

    st.divider()
    st.subheader(f"Mastery Progression Over Time ({LIVE_MODEL_INFO[active_model]['short']})")
    hist_df = analytics["history_df"]
    active_hist = hist_df[hist_df["model_name"] == active_model].copy() if not hist_df.empty else pd.DataFrame()
    if active_hist.empty or len(active_hist) <= len(summary["topic_stats"]):
        render_empty_state(
            "No Mastery Progression Yet",
            "Complete the Diagnostic Assessment or submit practice answers to visualize topic mastery trajectories.",
        )
    else:
        active_hist["Mastery (%)"] = active_hist["mastery_after"] * 100.0
        fig = px.line(
            active_hist,
            x="interaction_order",
            y="Mastery (%)",
            color="topic",
            markers=True,
            title=f"Estimated Topic Mastery Trajectory — {LIVE_MODEL_INFO[active_model]['short']}",
            labels={"interaction_order": "Topic Step Index", "topic": "Programming Topic"},
        )
        fig.update_layout(yaxis_range=[0, 105], template="plotly_white", height=350)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recent Learning Activity")
    if not summary["recent_activities"]:
        render_empty_state(
            "No Recorded Activities",
            "Your recent diagnostic and practice responses will appear here once you start answering questions.",
        )
    else:
        act_df = pd.DataFrame(summary["recent_activities"])
        act_df["Result"] = act_df["is_correct"].map({1: "Correct", 0: "Incorrect"})
        act_df = act_df.rename(
            columns={
                "source": "Module",
                "question_id": "Question ID",
                "topic": "Topic",
                "difficulty": "Difficulty",
                "answered_at": "Timestamp (UTC)",
            }
        )[["Module", "Question ID", "Topic", "Difficulty", "Result", "Timestamp (UTC)"]]
        st.dataframe(act_df, use_container_width=True, hide_index=True)

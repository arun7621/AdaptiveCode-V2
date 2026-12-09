from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from services.analytics import get_analytics_data
from services.live_models import LIVE_MODEL_INFO
from views.ui_components import render_empty_state, render_page_header


def render_analytics_view(student: dict) -> None:
    student_id = int(student["id"])
    render_page_header(
        "Learning Analytics",
        "Interactive visualizations computed strictly from your stored diagnostic and practice database records.",
        badge_text="Student Performance Analytics",
    )

    data = get_analytics_data(student_id)
    summary = data["summary"]
    active_model = summary["active_model"]
    active_short = LIVE_MODEL_INFO[active_model]["short"]

    topic_df = data["topic_df"]
    history_df = data["history_df"]
    practice_df = data["practice_df"]
    all_resp_df = data["all_responses_df"]

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"1. Topic-Wise Current Mastery ({active_short})")
        plot_m = topic_df.copy()
        plot_m["Mastery (%)"] = plot_m["mastery_active"] * 100.0
        fig1 = px.bar(
            plot_m,
            x="topic",
            y="Mastery (%)",
            color="Mastery (%)",
            color_continuous_scale="Blues",
            text_auto=".1f",
        )
        fig1.update_layout(yaxis_range=[0, 105], template="plotly_white", coloraxis_showscale=False, height=340)
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        st.subheader("2. Diagnostic Initial vs. Current Mastery")
        diag_init_available = topic_df["diagnostic_initial"].notna().any()
        if not diag_init_available:
            render_empty_state(
                "Diagnostic Mastery Not Initialized",
                "Complete the Diagnostic Assessment to compare your initial calibrated mastery against current practice mastery.",
            )
        else:
            comp_df = topic_df[["topic", "diagnostic_initial", "mastery_active"]].copy()
            comp_df["Diagnostic Initial (%)"] = comp_df["diagnostic_initial"].fillna(0.25) * 100.0
            comp_df["Current Mastery (%)"] = comp_df["mastery_active"] * 100.0
            melted = comp_df.melt(
                id_vars="topic",
                value_vars=["Diagnostic Initial (%)", "Current Mastery (%)"],
                var_name="Stage",
                value_name="Mastery (%)",
            )
            fig2 = px.bar(melted, x="topic", y="Mastery (%)", color="Stage", barmode="group")
            fig2.update_layout(yaxis_range=[0, 105], template="plotly_white", height=340)
            st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("3. Correct vs. Incorrect Responses")
        if all_resp_df.empty:
            render_empty_state(
                "No Responses Recorded",
                "Answer diagnostic or practice questions to inspect your observed response distribution.",
            )
        else:
            counts = all_resp_df["is_correct"].map({1: "Correct", 0: "Incorrect"}).value_counts().reset_index()
            counts.columns = ["Outcome", "Count"]
            fig3 = px.pie(
                counts,
                names="Outcome",
                values="Count",
                hole=0.45,
                color="Outcome",
                color_discrete_map={"Correct": "#16A34A", "Incorrect": "#DC2626"},
            )
            fig3.update_layout(template="plotly_white", height=340)
            st.plotly_chart(fig3, use_container_width=True)

    with c4:
        st.subheader("4. Topic-Wise Observed Accuracy")
        acc_df = topic_df[topic_df["observed_accuracy"].notna()].copy()
        if acc_df.empty:
            render_empty_state(
                "No Topic Accuracy Data",
                "Observed accuracy per topic will appear once you submit at least one response.",
            )
        else:
            acc_df["Accuracy (%)"] = acc_df["observed_accuracy"] * 100.0
            fig4 = px.bar(
                acc_df,
                x="topic",
                y="Accuracy (%)",
                text_auto=".1f",
                color_discrete_sequence=["#4F46E5"],
            )
            fig4.update_layout(yaxis_range=[0, 105], template="plotly_white", height=340)
            st.plotly_chart(fig4, use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        st.subheader(f"5. Knowledge Mastery Progression ({active_short})")
        act_hist = history_df[history_df["model_name"] == active_model].copy() if not history_df.empty else pd.DataFrame()
        if act_hist.empty or (act_hist["phase"] == "initial").all():
            render_empty_state(
                "Insufficient Progression History",
                "Complete the Diagnostic Assessment and practice exercises to view topic mastery curves.",
            )
        else:
            act_hist["Mastery (%)"] = act_hist["mastery_after"] * 100.0
            fig5 = px.line(
                act_hist,
                x="interaction_order",
                y="Mastery (%)",
                color="topic",
                markers=True,
                labels={"interaction_order": "Step Index"},
            )
            fig5.update_layout(yaxis_range=[0, 105], template="plotly_white", height=340)
            st.plotly_chart(fig5, use_container_width=True)

    with c6:
        st.subheader("6. Difficulty-Wise Observed Performance")
        if all_resp_df.empty:
            render_empty_state(
                "No Difficulty Performance Data",
                "Submit questions across Easy, Medium, and Hard levels to inspect accuracy by difficulty.",
            )
        else:
            diff_summary = (
                all_resp_df.groupby("difficulty", as_index=False)
                .agg(Attempts=("is_correct", "count"), Accuracy=("is_correct", "mean"))
            )
            diff_summary["Accuracy (%)"] = diff_summary["Accuracy"] * 100.0
            fig6 = px.bar(
                diff_summary,
                x="difficulty",
                y="Accuracy (%)",
                text="Attempts",
                category_orders={"difficulty": ["Easy", "Medium", "Hard"]},
                color="difficulty",
                color_discrete_map={"Easy": "#16A34A", "Medium": "#D97706", "Hard": "#DC2626"},
            )
            fig6.update_layout(yaxis_range=[0, 105], template="plotly_white", showlegend=False, height=340)
            st.plotly_chart(fig6, use_container_width=True)

    st.subheader("7. Five-Model BKT Mastery Trajectories (Models A–E)")
    if history_df.empty or (history_df["phase"] == "initial").all():
        render_empty_state(
            "No Trajectory Comparison Yet",
            "Complete the diagnostic and practice at least one question to compare Models A–E.",
        )
    else:
        selected_topic = st.selectbox(
            "Select Topic to Inspect Five-Model BKT Trajectories:",
            options=topic_df["topic"].tolist(),
        )
        t_hist = history_df[history_df["topic"] == selected_topic].copy()
        t_hist["Mastery (%)"] = t_hist["mastery_after"] * 100.0
        fig7 = px.line(
            t_hist,
            x="interaction_order",
            y="Mastery (%)",
            color="model_label",
            markers=True,
            title=f"BKT Trajectory Comparison (Models A–E) — {selected_topic}",
            labels={"interaction_order": "Model Step Index", "model_label": "BKT Variant"},
        )
        fig7.update_layout(yaxis_range=[0, 105], template="plotly_white", height=370)
        st.plotly_chart(fig7, use_container_width=True)

    st.subheader("8. Practice Activity History")
    if practice_df.empty:
        render_empty_state(
            "No Practice Activity Yet",
            "Head over to Adaptive Practice to begin building your personalized practice log.",
        )
    else:
        disp = practice_df.sort_values("id", ascending=False).copy()
        disp["Result"] = disp["is_correct"].map({1: "Correct", 0: "Incorrect"})
        disp["Recommended By"] = disp["recommended_model"].map(lambda k: LIVE_MODEL_INFO.get(k, {}).get("short", k))
        disp = disp.rename(
            columns={
                "question_id": "Question ID",
                "topic": "Topic",
                "difficulty": "Difficulty",
                "selected_option": "Choice",
                "attempt_number": "Attempt #",
                "answered_at": "Timestamp (UTC)",
                "recommended_reason": "Recommendation Rationale",
            }
        )[["Question ID", "Topic", "Difficulty", "Choice", "Result", "Recommended By", "Attempt #", "Timestamp (UTC)", "Recommendation Rationale"]]
        st.dataframe(disp, use_container_width=True, hide_index=True)

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from models.diagnostic import HEURISTIC_DISCLOSURE
from services.assessment import (
    DuplicateSubmissionError,
    get_diagnostic_results,
    get_next_diagnostic_question,
    get_or_start_diagnostic,
    submit_diagnostic_answer,
)
from services.live_models import JAVA_TOPIC_VALIDATION_DISCLOSURE, LIVE_MODEL_INFO, LIVE_MODEL_KEYS
from views.ui_components import (
    render_disclosure_box,
    render_kpi_card,
    render_mastery_bar,
    render_page_header,
    render_question_card,
)


def render_diagnostic_view(student: dict) -> None:
    student_id = int(student["id"])
    render_page_header(
        "Initial Diagnostic Assessment",
        "15-question Java assessment (3 questions per topic) to initialize your personalized knowledge mastery profile across Models A–E.",
        badge_text="Diagnostic Calibration",
    )

    assess = get_or_start_diagnostic(student_id)

    if assess["status"] == "in_progress":
        next_item = get_next_diagnostic_question(assess["assessment_id"], student_id)
        if next_item is not None:
            q = next_item["question"]
            curr = next_item["current_number"]
            total = next_item["total_questions"]

            st.progress(
                (curr - 1) / total,
                text=f"Question {curr} of {total} • Topic: {q['topic']} — Answers are revealed only upon completion.",
            )
            st.caption(
                "Duplicate submission safeguard active: responses are saved immediately and locked once submitted."
            )

            render_question_card(q, show_meta=True)

            options_map = {
                "A": f"A. {q['option_a']}",
                "B": f"B. {q['option_b']}",
                "C": f"C. {q['option_c']}",
                "D": f"D. {q['option_d']}",
            }

            with st.form(key=f"diag_form_{q['question_id']}", clear_on_submit=True):
                selected = st.radio(
                    "Select your answer:",
                    options=list(options_map.keys()),
                    format_func=lambda k: options_map[k],
                    index=None,
                )
                submitted = st.form_submit_button("Save & Continue", type="primary", use_container_width=True)

                if submitted:
                    if selected is None:
                        st.warning("Please select an option before submitting.")
                    else:
                        try:
                            submit_diagnostic_answer(
                                assessment_id=assess["assessment_id"],
                                student_id=student_id,
                                question_id=q["question_id"],
                                selected_option=selected,
                            )
                            st.rerun()
                        except DuplicateSubmissionError:
                            st.info("This question was already recorded. Advancing to the next item...")
                            st.rerun()
            return

    # Completed state
    results = get_diagnostic_results(student_id)
    if results is None:
        st.error("Diagnostic results could not be loaded.")
        return

    profile = results["profile"]
    init_all = results.get("initial_masteries_all_models", {})
    st.success("Diagnostic Assessment Completed! Initial knowledge mastery profiles across Models A–E are ready.")

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "Total Diagnostic Score",
            f"{profile.total_correct} / {profile.total_questions}",
            f"Observed Accuracy: {profile.overall_accuracy * 100:.1f}%",
        )
    with c2:
        render_kpi_card(
            "Initial Mean Mastery (Model C)",
            f"{profile.overall_initial_mastery * 100:.1f}%",
            "Laplace heuristic across 5 Java topics",
        )
    with c3:
        render_kpi_card(
            "Recommended Starting Topic",
            profile.recommended_topics[0] if profile.recommended_topics else "—",
            "Lowest initial diagnostic mastery",
        )

    render_disclosure_box("Heuristic & Parameter Disclosure", f"{HEURISTIC_DISCLOSURE} {JAVA_TOPIC_VALIDATION_DISCLOSURE}")

    col_l, col_r = st.columns([1.1, 1.0], gap="large")
    with col_l:
        st.subheader("Model C (Laplace) Topic Mastery Profile")
        for topic, ts in profile.topic_summaries.items():
            render_mastery_bar(topic=topic, mastery=ts.initial_mastery, attempts=ts.total)

    with col_r:
        st.subheader("Topic-Wise Diagnostic Performance")
        rows = [
            {
                "Topic": ts.topic,
                "Score": f"{ts.correct}/{ts.total}",
                "Accuracy": f"{ts.accuracy * 100:.0f}%",
                "Classification": ts.classification,
            }
            for ts in profile.topic_summaries.values()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.markdown("**Strengths:** " + (", ".join(profile.strengths) if profile.strengths else "Developing across all topics"))
        st.markdown("**Weaknesses:** " + (", ".join(profile.weaknesses) if profile.weaknesses else "None flagged"))
        st.markdown("**Recommended Learning Order:** " + " → ".join(profile.recommended_topics))

    st.subheader("Comparative Initial Mastery Estimates Across Models A–E")
    if init_all:
        comp_rows = []
        for t in profile.topic_summaries.keys():
            row_d = {"Topic": t, "Diag Score": f"{profile.topic_summaries[t].correct}/{profile.topic_summaries[t].total}"}
            for mk in LIVE_MODEL_KEYS:
                row_d[LIVE_MODEL_INFO[mk]["short"]] = round(init_all[mk][t] * 100.0, 1)
            comp_rows.append(row_d)
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        melted = comp_df.melt(
            id_vars=["Topic", "Diag Score"],
            var_name="Model",
            value_name="Initial Mastery (%)",
        )
        fig = px.bar(
            melted,
            x="Topic",
            y="Initial Mastery (%)",
            color="Model",
            barmode="group",
            title="Initial Topic Mastery Estimates by Initialization Method (Models A–E)",
        )
        fig.update_layout(yaxis_range=[0, 105], template="plotly_white", height=380)
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Why do Models A–E produce different initial mastery estimates?"):
            for mk in LIVE_MODEL_KEYS:
                info = LIVE_MODEL_INFO[mk]
                st.markdown(f"- **{info['short']}** (*{info['tag']}*): {info['description']}")

    b1, b2 = st.columns(2)
    if b1.button("Proceed to Adaptive Practice", type="primary", use_container_width=True):
        st.session_state["nav_page"] = "Adaptive Practice"
        st.rerun()
    if b2.button("Inspect Live Model Comparison", type="secondary", use_container_width=True):
        st.session_state["nav_page"] = "Model Comparison"
        st.rerun()

    with st.expander("Review Diagnostic Questions & Explanations"):
        for r in results["responses"]:
            status_icon = "✅ Correct" if int(r["is_correct"]) == 1 else "❌ Incorrect"
            st.markdown(f"**Q{r['sequence_index']} ({r['topic']} • {r['difficulty']}) — {status_icon}**")
            st.write(r["question_text"])
            if str(r.get("code_snippet") or "").strip():
                st.code(r["code_snippet"], language="java")
            st.write(f"Your Answer: **{r['selected_option']}** | Correct Answer: **{r['correct_option']}**")
            st.caption(f"Explanation: {r['explanation']}")
            st.divider()

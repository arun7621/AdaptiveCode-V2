from __future__ import annotations

import pandas as pd
import streamlit as st

from models.bkt import BKTParams
from models.recommendation import DifficultyPolicy, POLICY_DISTINCTION_NOTE
from services.assessment import (
    get_all_models_masteries,
    get_diagnostic_status,
    get_recommended_practice_question,
    start_or_get_practice_session,
    submit_practice_answer,
)
from services.authentication import get_student_active_model, set_student_active_model
from services.live_models import (
    JAVA_TOPIC_VALIDATION_DISCLOSURE,
    LIVE_MODEL_INFO,
    LIVE_MODEL_KEYS,
    LiveModelConfig,
    get_live_config_by_key,
)
from views.ui_components import (
    render_disclosure_box,
    render_kpi_card,
    render_mastery_bar,
    render_page_header,
    render_question_card,
)


def render_practice_view(student: dict) -> None:
    student_id = int(student["id"])
    render_page_header(
        "Adaptive Practice Arena",
        "Interactive Java exercises driven by selectable BKT knowledge tracing (Models A–E) and rule-based difficulty selection.",
        badge_text="Adaptive Practice Engine",
    )

    diag_status = get_diagnostic_status(student_id)
    if diag_status["status"] != "completed":
        st.warning(
            "You have not completed the 15-question Diagnostic Assessment yet. "
            "Practicing now uses baseline P(L0), or complete the Diagnostic first for personalized initialization."
        )

    active_model = get_student_active_model(student_id)

    # Selectable Active Model + Global Parameter Preset
    cfg_col1, cfg_col2 = st.columns([1.25, 1.0], gap="large")
    with cfg_col1:
        selected_model = st.selectbox(
            "Select Active Knowledge-Tracing Model:",
            options=list(LIVE_MODEL_KEYS),
            index=list(LIVE_MODEL_KEYS).index(active_model),
            format_func=lambda k: f"{LIVE_MODEL_INFO[k]['short']} — [{LIVE_MODEL_INFO[k]['tag']}]",
            key="practice_model_selector",
        )
        if selected_model != active_model:
            set_student_active_model(student_id, selected_model)
            st.rerun()

    with cfg_col2:
        preset_key = st.selectbox(
            "Global BKT Parameter Source:",
            options=["demo_global", "f19_global_ref"],
            format_func=lambda k: (
                "Demonstration Global Defaults (Explicit Heuristic Config)"
                if k == "demo_global"
                else "Global CodeWorkout F19 Reference (Global Fallback Only)"
            ),
            key="practice_param_preset",
        )

    base_cfg = get_live_config_by_key(preset_key)
    sel_info = LIVE_MODEL_INFO[active_model]

    render_disclosure_box(
        f"Active Model: {sel_info['short']} ({sel_info['tag']})",
        f"{sel_info['description']} | Parameter Source: {base_cfg.parameter_source_note} | {JAVA_TOPIC_VALIDATION_DISCLOSURE}",
    )

    with st.expander("Customize Demonstration Parameters & Rule-Based Difficulty Thresholds"):
        st.caption(
            f"{POLICY_DISTINCTION_NOTE} Note: Difficulty selection uses explicit thresholds rather than a learned policy."
        )
        c1, c2, c3, c4 = st.columns(4)
        p_t = c1.number_input("Learning P(T)", min_value=0.01, max_value=0.95, value=float(base_cfg.bkt_params.p_t), step=0.01)
        p_g = c2.number_input("Guess P(G)", min_value=0.01, max_value=0.49, value=float(base_cfg.bkt_params.p_g), step=0.01)
        p_s = c3.number_input("Slip P(S)", min_value=0.01, max_value=0.49, value=float(base_cfg.bkt_params.p_s), step=0.01)
        easy_th = c4.number_input("Easy Threshold (< Easy)", min_value=0.10, max_value=0.60, value=0.40, step=0.05)
        med_th = st.slider(
            "Hard Threshold (>= Hard)",
            min_value=float(easy_th),
            max_value=0.95,
            value=0.75,
            step=0.05,
        )
        bkt_params = BKTParams(p_l0=base_cfg.bkt_params.p_l0, p_t=float(p_t), p_g=float(p_g), p_s=float(p_s))
        live_cfg = LiveModelConfig(
            preset_key=base_cfg.preset_key,
            preset_label=base_cfg.preset_label,
            parameter_source_note=base_cfg.parameter_source_note,
            bkt_params=bkt_params,
            mu_global=base_cfg.mu_global,
            mu_q_global=base_cfg.mu_q_global,
            kappa_d=base_cfg.kappa_d,
            kappa_e=base_cfg.kappa_e,
            weight_e=base_cfg.weight_e,
        )
        policy = DifficultyPolicy(easy_threshold=float(easy_th), medium_threshold=float(med_th))

    session_id = start_or_get_practice_session(student_id)
    feedback = st.session_state.get("last_practice_feedback")

    all_masteries = get_all_models_masteries(student_id)
    active_masteries = all_masteries[active_model]

    col_main, col_side = st.columns([1.65, 1.0], gap="large")

    with col_side:
        st.subheader(f"Live Topic Mastery ({sel_info['short']})")
        for topic, m in active_masteries.items():
            render_mastery_bar(topic, m)
        st.caption(
            "Rule-based difficulty mapping: `<40%` → Easy | `40%–74%` → Medium | `>=75%` → Hard (deterministic policy)."
        )

    with col_main:
        if feedback is not None and feedback.get("student_id") == student_id:
            if feedback["is_correct"]:
                st.success(f"Correct! Option {feedback['selected_option']} is right.")
            else:
                st.error(
                    f"Incorrect. You selected {feedback['selected_option']}, while the correct answer is {feedback['correct_option']}."
                )

            st.markdown(f"**Explanation:** {feedback['explanation']}")

            rec_m = feedback.get("active_model", active_model)
            act_up = feedback["model_updates"][rec_m]

            k1, k2, k3 = st.columns(3)
            with k1:
                render_kpi_card(
                    f"Updated Mastery ({LIVE_MODEL_INFO[rec_m]['short'].split(':')[0]})",
                    f"{act_up['mastery_after'] * 100:.1f}%",
                    f"Before: {act_up['mastery_before'] * 100:.1f}% → After: {act_up['mastery_after'] * 100:.1f}%",
                )
            with k2:
                render_kpi_card(
                    "Pre-Observation Prediction",
                    f"{act_up['predicted_correct'] * 100:.1f}%",
                    "P(Correct) computed before observing answer",
                )
            with k3:
                render_kpi_card(
                    "Topic & Difficulty",
                    f"{feedback['topic']}",
                    f"Difficulty: {feedback['difficulty']} | Attempt #{feedback['attempt_number']}",
                )

            st.markdown("**Parallel State Updates Across All Five BKT Variants (A–E):**")
            up_rows = [
                {
                    "Model": LIVE_MODEL_INFO[mk]["short"],
                    "Mastery Before": f"{feedback['model_updates'][mk]['mastery_before'] * 100:.1f}%",
                    "Predicted P(Correct)": f"{feedback['model_updates'][mk]['predicted_correct'] * 100:.1f}%",
                    "Mastery After": f"{feedback['model_updates'][mk]['mastery_after'] * 100:.1f}%",
                    "Active": "Yes" if mk == rec_m else "—",
                }
                for mk in LIVE_MODEL_KEYS
            ]
            st.dataframe(pd.DataFrame(up_rows), use_container_width=True, hide_index=True)

            if st.button("Load Next Recommended Question", type="primary", use_container_width=True):
                st.session_state.pop("last_practice_feedback", None)
                st.rerun()
            return

        rec = get_recommended_practice_question(student_id, policy=policy, model_name=active_model)
        q = rec.question

        st.markdown(
            f"""
            <div class="ac-reason-box">
                <strong>Recommendation Rationale ({sel_info['short']} — Rule-Based Policy):</strong><br/>
                {rec.reason}<br/>
                <span style="font-size:0.83rem; color:#4338CA;">
                    Estimated mastery in {rec.selected_topic}: {rec.topic_mastery * 100:.1f}% | Target Difficulty: {rec.selected_difficulty}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if rec.exhaustion_note:
            st.info(rec.exhaustion_note)

        render_question_card(q, show_meta=True)

        options_map = {
            "A": f"A. {q['option_a']}",
            "B": f"B. {q['option_b']}",
            "C": f"C. {q['option_c']}",
            "D": f"D. {q['option_d']}",
        }

        with st.form(key=f"prac_form_{q['question_id']}", clear_on_submit=True):
            selected = st.radio(
                "Choose the correct option:",
                options=list(options_map.keys()),
                format_func=lambda k: options_map[k],
                index=None,
            )
            submitted = st.form_submit_button("Submit Practice Answer", type="primary", use_container_width=True)
            if submitted:
                if selected is None:
                    st.warning("Please select an option before submitting.")
                else:
                    res = submit_practice_answer(
                        student_id=student_id,
                        question_id=str(q["question_id"]),
                        selected_option=selected,
                        recommended_reason=rec.reason,
                        recommended_model=active_model,
                        session_id=session_id,
                        params=bkt_params,
                        live_config=live_cfg,
                    )
                    res["student_id"] = student_id
                    st.session_state["last_practice_feedback"] = res
                    st.rerun()

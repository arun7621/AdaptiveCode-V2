from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from research.metrics import compute_classification_metrics
from services.analytics import get_analytics_data
from services.live_models import LIVE_MODEL_INFO, LIVE_MODEL_KEYS
from views.ui_components import render_disclosure_box, render_empty_state, render_kpi_card, render_page_header


def render_comparison_view(student: dict) -> None:
    student_id = int(student["id"])
    render_page_header(
        "Live BKT Model Comparison (Models A–E)",
        "Interactive side-by-side comparison of all five live BKT variants using your stored diagnostic and practice responses.",
        badge_text="Live Student Model Comparison",
    )

    data = get_analytics_data(student_id)
    summary = data["summary"]
    topic_df = data["topic_df"]
    history_df = data["history_df"]
    preds_df = data["predictions_df"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Active Model", LIVE_MODEL_INFO[summary["active_model"]]["short"], LIVE_MODEL_INFO[summary["active_model"]]["tag"])
    with c2:
        render_kpi_card("Diagnostic Responses Used", str(summary["diagnostic_attempts"]), "Out of 15 diagnostic items")
    with c3:
        render_kpi_card("Practice Responses Used", str(summary["practice_attempts"]), "Sequential updates across A–E")
    with c4:
        render_kpi_card("Total Observations", str(summary["total_attempts"]), f"Observed Accuracy: {summary['observed_accuracy'] * 100:.1f}%" if summary["total_attempts"] > 0 else "No attempts yet")

    render_disclosure_box(
        "Live BKT vs. Offline Research Models (PFA / DKT / SAKT)",
        "Models A–E maintain Bayesian latent mastery states updated from your live Java responses. "
        "Note: Model E showed NO statistically significant log-loss improvement over Model B in the offline CodeWorkout benchmark. "
        "Established baselines PFA (F), DKT (G), and SAKT (H) predict response correctness probabilities rather than interpretable BKT latent mastery and remain offline research models.",
    )

    st.subheader("Mathematical Comparison of Live BKT Variants (Models A–E)")
    spec_df = pd.DataFrame(
        [
            {
                "Model": LIVE_MODEL_INFO[mk]["short"],
                "Status / Role": LIVE_MODEL_INFO[mk]["tag"],
                "Mechanism": LIVE_MODEL_INFO[mk]["description"],
            }
            for mk in LIVE_MODEL_KEYS
        ]
    )
    st.dataframe(spec_df, use_container_width=True, hide_index=True)

    # Initial vs Current Mastery Table
    st.subheader("Initial Post-Diagnostic vs. Current Topic Mastery")
    tab_cur, tab_init = st.tabs(["Current Estimated Mastery", "Post-Diagnostic Initial Mastery"])
    with tab_cur:
        melted_cur = topic_df.melt(
            id_vars="topic",
            value_vars=[f"mastery_{mk.replace('model_', '')}" for mk in LIVE_MODEL_KEYS],
            var_name="Model",
            value_name="Mastery",
        )
        cur_map = {f"mastery_{mk.replace('model_', '')}": LIVE_MODEL_INFO[mk]["short"] for mk in LIVE_MODEL_KEYS}
        melted_cur["Model"] = melted_cur["Model"].map(cur_map)
        melted_cur["Mastery (%)"] = melted_cur["Mastery"] * 100.0
        fig_cur = px.bar(
            melted_cur,
            x="topic",
            y="Mastery (%)",
            color="Model",
            barmode="group",
            title="Current Topic Mastery Estimates Across Models A–E",
        )
        fig_cur.update_layout(yaxis_range=[0, 105], template="plotly_white", height=380)
        st.plotly_chart(fig_cur, use_container_width=True)

    with tab_init:
        init_cols = [f"diag_init_{mk.replace('model_', '')}" for mk in LIVE_MODEL_KEYS]
        if topic_df[init_cols].isna().all().all():
            render_empty_state(
                "Diagnostic Initial Estimates Not Yet Recorded",
                "Complete the 15-question Diagnostic Assessment to compare post-diagnostic initialization across Models A–E.",
            )
        else:
            melted_init = topic_df.copy()
            for col in init_cols:
                melted_init[col] = melted_init[col].fillna(0.25)
            melted_init = melted_init.melt(
                id_vars="topic",
                value_vars=init_cols,
                var_name="Model",
                value_name="Initial Mastery",
            )
            init_map = {f"diag_init_{mk.replace('model_', '')}": LIVE_MODEL_INFO[mk]["short"] for mk in LIVE_MODEL_KEYS}
            melted_init["Model"] = melted_init["Model"].map(init_map)
            melted_init["Initial Mastery (%)"] = melted_init["Initial Mastery"] * 100.0
            fig_init = px.bar(
                melted_init,
                x="topic",
                y="Initial Mastery (%)",
                color="Model",
                barmode="group",
                title="Post-Diagnostic Initial Topic Mastery Across Models A–E",
            )
            fig_init.update_layout(yaxis_range=[0, 105], template="plotly_white", height=380)
            st.plotly_chart(fig_init, use_container_width=True)

    st.subheader("Step-by-Step Mastery Trajectories")
    if history_df.empty or (history_df["phase"] == "initial").all():
        render_empty_state(
            "Insufficient Trajectory Data",
            "Complete the diagnostic assessment and answer practice questions to inspect model divergence.",
        )
    else:
        topic_choice = st.selectbox("Select Topic:", options=topic_df["topic"].tolist(), key="cmp_topic_select")
        t_hist = history_df[history_df["topic"] == topic_choice].copy()
        t_hist["Mastery (%)"] = t_hist["mastery_after"] * 100.0
        fig_line = px.line(
            t_hist,
            x="interaction_order",
            y="Mastery (%)",
            color="model_label",
            markers=True,
            hover_data=["phase", "question_id", "observed_correct"],
            labels={"interaction_order": "Chronological Step Index", "model_label": "Model"},
            title=f"Mastery Divergence Over Time — {topic_choice}",
        )
        fig_line.update_layout(yaxis_range=[0, 105], template="plotly_white", height=380)
        st.plotly_chart(fig_line, use_container_width=True)

    st.subheader("Pre-Observation Predicted Correctness & Live Accuracy Metrics")
    prac_preds = preds_df[preds_df["phase"] == "practice"].copy() if not preds_df.empty else pd.DataFrame()
    if prac_preds.empty or len(prac_preds["question_id"].unique()) < 2:
        render_empty_state(
            "Practice Prediction Metrics Unavailable",
            "Submit at least 2 practice responses to evaluate pre-observation P(Correct) predictions across Models A–E.",
        )
    else:
        metric_rows = []
        for m in LIVE_MODEL_KEYS:
            sub = prac_preds[prac_preds["model_name"] == m]
            if sub.empty:
                continue
            res = compute_classification_metrics(
                sub["actual_correct"].astype(int).tolist(),
                sub["predicted_correct_prob"].astype(float).tolist(),
            )
            metric_rows.append(
                {
                    "Model": LIVE_MODEL_INFO[m]["short"],
                    "Practice Samples": res["n_samples"],
                    "Accuracy": f"{res['accuracy']:.3f}" if res["accuracy"] is not None else "N/A",
                    "Precision": f"{res['precision']:.3f}" if res["precision"] is not None else "N/A",
                    "Recall": f"{res['recall']:.3f}" if res["recall"] is not None else "N/A",
                    "F1": f"{res['f1_score']:.3f}" if res["f1_score"] is not None else "N/A",
                    "ROC-AUC": f"{res['roc_auc']:.3f}" if res["roc_auc"] is not None else "N/A (Single class)",
                    "Brier Score": f"{res['brier_score']:.4f}" if res["brier_score"] is not None else "N/A",
                    "Log Loss": f"{res['log_loss']:.4f}" if res["log_loss"] is not None else "N/A",
                }
            )
        st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

        prac_preds["Model"] = prac_preds["model_name"].map(lambda k: LIVE_MODEL_INFO.get(k, {}).get("short", k))
        prac_preds["Step"] = prac_preds.groupby("model_name").cumcount() + 1
        fig_p = px.line(
            prac_preds,
            x="Step",
            y="predicted_correct_prob",
            color="Model",
            markers=True,
            hover_data=["topic", "question_id", "actual_correct"],
            title="Pre-Observation P(Correct) Trajectory Across Practice Responses",
            labels={"predicted_correct_prob": "Predicted P(Correct)"},
        )
        fig_p.update_layout(yaxis_range=[0, 1.05], template="plotly_white", height=320)
        st.plotly_chart(fig_p, use_container_width=True)

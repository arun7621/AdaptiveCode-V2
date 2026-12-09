from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from services.research_loader import (
    EXPERIMENT_DISPLAY_NAMES,
    get_benchmark_csv,
    get_v2_dataset_summary,
)
from views.ui_components import render_disclosure_box, render_empty_state, render_kpi_card, render_page_header


def render_cross_cohort_view(student: dict | None = None) -> None:
    render_page_header(
        "Cross-Cohort Generalization & Temporal Shift Analysis",
        "Within-semester vs. cross-semester transfer evaluation between Spring 2019 and Fall 2019 CodeWorkout cohorts.",
        badge_text="Cross-Cohort & Cold-Start Analysis",
    )

    render_disclosure_box(
        "Same-Institution Transfer Scope",
        "Cross-semester evaluation tests whether parameters fitted in one academic term (Spring 2019) generalize to a later term (Fall 2019) "
        "and vice versa without accessing target-cohort labels. Both cohorts originate from the same university; therefore, cross-institution "
        "generalizability is NOT claimed.",
    )

    within_df = get_benchmark_csv("within_cohort_comparison.csv")
    cross_df = get_benchmark_csv("cross_cohort_comparison.csv")
    diag_df = get_benchmark_csv("diagnostic_length_comparison.csv")
    cold_df = get_benchmark_csv("cold_start_comparison.csv")
    rob_df = get_benchmark_csv("robustness_comparison.csv")
    v2_sum = get_v2_dataset_summary() or {}

    if within_df is None or cross_df is None:
        render_empty_state(
            "Cross-Cohort Benchmark Files Missing",
            "Expected CSV artifacts under `results/v2/final_benchmark/` were not found.",
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Exp A: S19 → S19", "Within-Cohort", "351 dev → 62 test (V1 continuity)")
    with c2:
        render_kpi_card("Exp B: F19 → F19", "Confirmatory Cohort", "430 dev → 76 untouched test")
    with c3:
        render_kpi_card("Exp C: S19 → F19", "Forward Cross-Cohort", "Train S19 dev → Eval 76 F19 test")
    with c4:
        render_kpi_card("Exp D: F19 → S19", "Reverse Cross-Cohort", "Train F19 dev → Eval 62 S19 test")

    h_choice = st.radio(
        "Select Evaluation Horizon:",
        options=["immediate_post_diag", "common_horizon"],
        format_func=lambda h: "Immediate Post-Diagnostic (N = 3, eval_start = 3)" if h == "immediate_post_diag" else "Common Horizon (N = 3, eval_start = 4)",
        horizontal=True,
        key="cc_horizon",
    )

    combined = pd.concat([within_df, cross_df], ignore_index=True)
    primary_4 = combined[
        (combined["experiment_id"].isin(["EXP_B_F19_WITHIN", "EXP_C_S19_TO_F19", "EXP_A_S19_WITHIN", "EXP_D_F19_TO_S19"]))
        & (combined["horizon_mode"] == h_choice)
        & (combined["diagnostic_length"] == 3)
    ].copy()
    primary_4["Experiment Label"] = primary_4["experiment_id"].map(
        {
            "EXP_B_F19_WITHIN": "Exp B: F19 Within",
            "EXP_C_S19_TO_F19": "Exp C: S19→F19",
            "EXP_A_S19_WITHIN": "Exp A: S19 Within",
            "EXP_D_F19_TO_S19": "Exp D: F19→S19",
        }
    )
    primary_4["Short Model"] = primary_4["model_key"].str.replace("model_", "Model ", regex=False).str.upper()

    st.subheader("Within-Cohort vs. Cross-Cohort Generalization (N = 3)")
    col_l, col_r = st.columns(2)
    with col_l:
        fig_ll = px.bar(
            primary_4,
            x="Experiment Label",
            y="log_loss_mean",
            color="Short Model",
            barmode="group",
            title="Log Loss (Lower = Better)",
            labels={"log_loss_mean": "Mean Log Loss", "Experiment Label": ""},
        )
        fig_ll.update_layout(
            yaxis_range=[0.48, 0.62],
            template="plotly_white",
            height=430,
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, title=None),
            margin=dict(b=90),
        )
        st.plotly_chart(fig_ll, use_container_width=True)
    with col_r:
        fig_auc = px.bar(
            primary_4,
            x="Experiment Label",
            y="roc_auc_mean",
            color="Short Model",
            barmode="group",
            title="ROC-AUC (Higher = Better)",
            labels={"roc_auc_mean": "Mean ROC-AUC", "Experiment Label": ""},
        )
        fig_auc.update_layout(
            yaxis_range=[0.70, 0.83],
            template="plotly_white",
            height=430,
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, title=None),
            margin=dict(b=90),
        )
        st.plotly_chart(fig_auc, use_container_width=True)

    # Diagnostic Length, Cold Start, Robustness & Distribution Shift
    t_diag, t_cold, t_rob, t_shift = st.tabs(
        ["Diagnostic Length (N = 1..4)", "Early Cold-Start Windows", "First vs. All Attempts Robustness", "Cohort Distribution Shift"]
    )

    with t_diag:
        if diag_df is not None and not diag_df.empty:
            exp_d_pick = st.selectbox(
                "Experiment for Diagnostic Length Curve:",
                options=["EXP_B_F19_WITHIN", "EXP_A_S19_WITHIN", "EXP_C_S19_TO_F19", "EXP_D_F19_TO_S19"],
                format_func=lambda e: EXPERIMENT_DISPLAY_NAMES.get(e, e),
                key="cc_diag_exp",
            )
            sub_d = diag_df[(diag_df["experiment_id"] == exp_d_pick) & (diag_df["horizon_mode"] == h_choice)]
            fig_dl = px.line(
                sub_d,
                x="diagnostic_length",
                y="log_loss_mean",
                color="model_name",
                markers=True,
                title=f"Log Loss vs. Diagnostic Length N ({exp_d_pick}, {h_choice})",
                labels={"diagnostic_length": "Diagnostic Length N", "log_loss_mean": "Mean Log Loss"},
            )
            fig_dl.update_xaxes(dtick=1)
            fig_dl.update_layout(template="plotly_white", height=370)
            st.plotly_chart(fig_dl, use_container_width=True)

    with t_cold:
        if cold_df is not None and not cold_df.empty:
            c_exp_pick = st.selectbox(
                "Experiment for Cold-Start Window Curve:",
                options=["EXP_B_F19_WITHIN", "EXP_A_S19_WITHIN", "EXP_C_S19_TO_F19", "EXP_D_F19_TO_S19"],
                format_func=lambda e: EXPERIMENT_DISPLAY_NAMES.get(e, e),
                key="cc_cold_exp",
            )
            sub_c = (
                cold_df[
                    (cold_df["experiment_id"] == c_exp_pick)
                    & (cold_df["horizon_mode"] == "immediate_post_diag")
                    & (cold_df["diagnostic_length"] == 3)
                ]
                .groupby(["cold_start_window", "model_name"], as_index=False)["log_loss"]
                .mean()
            )
            fig_cs = px.line(
                sub_c,
                x="cold_start_window",
                y="log_loss",
                color="model_name",
                markers=True,
                category_orders={"cold_start_window": ["first_1", "first_3", "first_5", "full_horizon"]},
                title=f"Immediate Cold-Start Horizon Log Loss ({c_exp_pick}, N=3)",
            )
            fig_cs.update_layout(template="plotly_white", height=370)
            st.plotly_chart(fig_cs, use_container_width=True)

    with t_rob:
        if rob_df is not None and not rob_df.empty:
            fig_rb = px.bar(
                rob_df,
                x="model_key",
                y="log_loss",
                color="dataset_variant",
                facet_col="cohort",
                barmode="group",
                title="First-Attempt vs. All-Attempt Robustness Comparison (N=3 Immediate)",
            )
            fig_rb.update_layout(template="plotly_white", height=370)
            st.plotly_chart(fig_rb, use_container_width=True)
            st.caption("Note: Secondary `all_attempts` runs used `seed = 42` on CPU due to long trajectories (up to 422 steps).")

    with t_shift:
        shift = v2_sum.get("compatibility", {}).get("assignment_level_distribution_shift", {})
        if shift:
            s_rows = [
                {
                    "Assignment Proxy": f"AssignmentGroup_{k}",
                    "S19 First-Attempt Rate (%)": round(v["s19_first_attempt_rate"] * 100.0, 2),
                    "F19 First-Attempt Rate (%)": round(v["f19_first_attempt_rate"] * 100.0, 2),
                }
                for k, v in sorted(shift.items())
            ]
            s_melt = pd.DataFrame(s_rows).melt(id_vars="Assignment Proxy", var_name="Cohort", value_name="Correct Rate (%)")
            fig_sh = px.bar(
                s_melt,
                x="Assignment Proxy",
                y="Correct Rate (%)",
                color="Cohort",
                barmode="group",
                title="Between-Cohort First-Attempt Difficulty Shift (All Assignment Groups Harder in F19)",
            )
            fig_sh.update_layout(template="plotly_white", height=360)
            st.plotly_chart(fig_sh, use_container_width=True)

    with st.expander("View Supplementary Full-Opposite-Cohort Transfer Results"):
        supp = cross_df[(cross_df["experiment_type"] == "supplementary_full_target_transfer") & (cross_df["diagnostic_length"] == 3)]
        if not supp.empty:
            st.caption(
                "Disclosed as non-primary supplementary analysis: evaluates on entire opposite cohort (`506` F19 or `413` S19), "
                "whose development partitions were used in earlier V2 stages."
            )
            st.dataframe(supp, use_container_width=True, hide_index=True)

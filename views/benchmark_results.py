from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from services.research_loader import (
    EXPERIMENT_DISPLAY_NAMES,
    filter_benchmark_metrics,
    get_benchmark_csv,
    get_benchmark_json,
    get_benchmark_text,
)
from views.ui_components import render_disclosure_box, render_empty_state, render_kpi_card, render_page_header


def render_benchmark_results_view(student: dict | None = None) -> None:
    render_page_header(
        "Eight-Model Final Benchmark Results",
        "Precomputed Phase 4 held-out evaluation across BKT (A–E), PFA (F), DKT (G), and SAKT (H). Loads saved frozen artifacts directly without rerunning.",
        badge_text="Frozen Benchmark Dashboard",
    )

    agg_df = get_benchmark_csv("aggregated_metrics.csv")
    rob_df = get_benchmark_csv("robustness_comparison.csv")
    protocol = get_benchmark_json("frozen_protocol.json")

    if agg_df is None or agg_df.empty:
        render_empty_state(
            "Benchmark Results Not Found",
            "Missing `results/v2/final_benchmark/aggregated_metrics.csv`. Please verify that Phase 4 benchmark outputs exist.",
        )
        return

    render_disclosure_box(
        "Objective Benchmark Interpretation",
        "In the principal Fall 2019 confirmatory benchmark (N = 3, immediate post-diagnostic), deep baselines DKT (Model G) and SAKT (Model H) "
        "achieved the strongest overall predictive log loss and ROC-AUC, while PFA (Model F) outperformed BKT variants on log loss. "
        "Among BKT variants, Model E and Model B performed nearly identically and both improved strongly over Model A and Model C.",
    )

    exp_options = list(agg_df["experiment_id"].unique())
    default_exp_idx = exp_options.index("EXP_B_F19_WITHIN") if "EXP_B_F19_WITHIN" in exp_options else 0

    f1, f2, f3, f4 = st.columns(4)
    sel_exp = f1.selectbox(
        "Experimental Protocol:",
        options=exp_options,
        index=default_exp_idx,
        format_func=lambda e: EXPERIMENT_DISPLAY_NAMES.get(e, e),
        key="bm_exp_select",
    )

    sub_exp = agg_df[agg_df["experiment_id"] == sel_exp]
    variant_choice = f2.selectbox(
        "Dataset Variant:",
        options=["first_attempts", "all_attempts"],
        format_func=lambda v: "First Attempts (Primary)" if v == "first_attempts" else "All Attempts (Robustness, N=3 Imm)",
        key="bm_variant_select",
    )

    if variant_choice == "all_attempts" and rob_df is not None:
        # Map experiment target cohort to robustness comparison
        tgt_coh = str(sub_exp["target_cohort"].iloc[0])
        rob_sub = rob_df[(rob_df["cohort"] == tgt_coh) & (rob_df["dataset_variant"] == "all_attempts")].copy()
        st.info(
            f"Showing Secondary `all_attempts` Robustness Evaluation for **{tgt_coh}** (`seed = 42`, `N = 3`, `immediate_post_diag`)."
        )
        if rob_sub.empty:
            render_empty_state("No All-Attempts Data", "No matching all-attempts rows available.")
            return
        metric_map_rob = {
            "ROC-AUC": "roc_auc",
            "Log Loss": "log_loss",
            "Brier Score": "brier_score",
            "Accuracy": "accuracy",
            "F1-Score": "f1_score",
            "ECE (Calibration)": "ece",
        }
        sel_m_lbl = st.selectbox("Primary Chart Metric:", options=list(metric_map_rob.keys()), index=1, key="bm_rob_metric")
        m_col = metric_map_rob[sel_m_lbl]
        fig_r = px.bar(
            rob_sub,
            x="model_name",
            y=m_col,
            color="model_name",
            text_auto=".4f",
            title=f"{tgt_coh} All-Attempts Robustness — {sel_m_lbl}",
        )
        fig_r.update_layout(template="plotly_white", showlegend=False, height=390)
        st.plotly_chart(fig_r, use_container_width=True)
        st.dataframe(rob_sub, use_container_width=True, hide_index=True)
        return

    src_opts = ["ALL"] + sorted(sub_exp["source_cohort"].unique().tolist())
    tgt_opts = ["ALL"] + sorted(sub_exp["target_cohort"].unique().tolist())
    n_opts = sorted(sub_exp["diagnostic_length"].unique().tolist())
    h_opts = sorted(sub_exp["horizon_mode"].unique().tolist())

    sel_src = f3.selectbox("Source Cohort:", options=src_opts, key="bm_src")
    sel_tgt = f4.selectbox("Target Cohort:", options=tgt_opts, key="bm_tgt")

    g1, g2, g3 = st.columns(3)
    default_n_idx = n_opts.index(3) if 3 in n_opts else 0
    sel_n = g1.selectbox("Diagnostic Length (N):", options=n_opts, index=default_n_idx, key="bm_n")
    default_h_idx = h_opts.index("immediate_post_diag") if "immediate_post_diag" in h_opts else 0
    sel_h = g2.selectbox(
        "Evaluation Horizon:",
        options=h_opts,
        index=default_h_idx,
        format_func=lambda h: "Immediate Post-Diagnostic (eval_start = N)" if h == "immediate_post_diag" else "Common Horizon (eval_start = 4)",
        key="bm_h",
    )
    all_models = sorted(sub_exp["model_key"].unique().tolist())
    sel_models = g3.multiselect("Models Included:", options=all_models, default=all_models, key="bm_models")

    filtered = filter_benchmark_metrics(
        agg_df,
        experiment_id=sel_exp,
        source_cohort=sel_src,
        target_cohort=sel_tgt,
        dataset_variant="first_attempts",
        diagnostic_length=int(sel_n),
        horizon_mode=sel_h,
        model_keys=sel_models,
    )

    if filtered.empty:
        render_empty_state("No Matching Benchmark Rows", "Adjust your filters above to inspect valid combinations.")
        return

    n_runs_val = int(filtered["n_runs"].iloc[0])
    n_stu_val = int(filtered["n_students"].iloc[0])
    n_samp_val = int(filtered["n_samples"].iloc[0])
    best_ll_row = filtered.sort_values("log_loss_mean").iloc[0]
    best_auc_row = filtered.sort_values("roc_auc_mean", ascending=False).iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Evaluated Population", f"{n_stu_val} Students", f"{n_samp_val:,} targets × {n_runs_val} runs")
    with k2:
        render_kpi_card("Lowest Log Loss", f"{best_ll_row['log_loss_mean']:.4f}", f"{best_ll_row['model_name']}")
    with k3:
        render_kpi_card("Highest ROC-AUC", f"{best_auc_row['roc_auc_mean']:.4f}", f"{best_auc_row['model_name']}")
    with k4:
        me_sub = filtered[filtered["model_key"] == "model_e"]
        mb_sub = filtered[filtered["model_key"] == "model_b"]
        if not me_sub.empty and not mb_sub.empty:
            diff_ll = float(me_sub["log_loss_mean"].iloc[0] - mb_sub["log_loss_mean"].iloc[0])
            render_kpi_card("Model E − Model B (Log Loss)", f"{diff_ll:+.5f}", "Negative favors Model E")
        else:
            render_kpi_card("Primary Metric", "Log Loss", "Secondary: Brier, ROC-AUC, ECE")

    # Side-by-side ROC-AUC, Log Loss, Brier Score comparisons + Custom Metric selector
    c_ch1, c_ch2, c_ch3 = st.columns(3)
    with c_ch1:
        fig_auc = px.bar(
            filtered,
            x="model_key",
            y="roc_auc_mean",
            error_y="roc_auc_std",
            color="model_key",
            text_auto=".4f",
            title="ROC-AUC (Higher = Better)",
            labels={"model_key": "Model", "roc_auc_mean": "Mean ROC-AUC"},
        )
        fig_auc.update_layout(yaxis_range=[0.65, 0.85], template="plotly_white", showlegend=False, height=350)
        st.plotly_chart(fig_auc, use_container_width=True)

    with c_ch2:
        fig_ll = px.bar(
            filtered,
            x="model_key",
            y="log_loss_mean",
            error_y="log_loss_std",
            color="model_key",
            text_auto=".4f",
            title="Binary Log Loss (Lower = Better)",
            labels={"model_key": "Model", "log_loss_mean": "Mean Log Loss"},
        )
        fig_ll.update_layout(yaxis_range=[0.45, 0.65], template="plotly_white", showlegend=False, height=350)
        st.plotly_chart(fig_ll, use_container_width=True)

    with c_ch3:
        fig_bs = px.bar(
            filtered,
            x="model_key",
            y="brier_score_mean",
            error_y="brier_score_std",
            color="model_key",
            text_auto=".4f",
            title="Brier Score (Lower = Better)",
            labels={"model_key": "Model", "brier_score_mean": "Mean Brier Score"},
        )
        fig_bs.update_layout(yaxis_range=[0.14, 0.22], template="plotly_white", showlegend=False, height=350)
        st.plotly_chart(fig_bs, use_container_width=True)

    st.subheader("Complete Eight-Model Metrics Table (Mean ± SD Across Runs)")
    table_df = pd.DataFrame(
        [
            {
                "Model": r["model_name"],
                "ROC-AUC": f"{r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f}",
                "Log Loss": f"{r['log_loss_mean']:.4f} ± {r['log_loss_std']:.4f}",
                "Brier Score": f"{r['brier_score_mean']:.4f} ± {r['brier_score_std']:.4f}",
                "Accuracy": f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}",
                "Precision": f"{r['precision_mean']:.4f}",
                "Recall": f"{r['recall_mean']:.4f}",
                "F1-Score": f"{r['f1_score_mean']:.4f}",
                "ECE": f"{r['ece_mean']:.4f}",
                "Runs": int(r["n_runs"]),
            }
            for _, r in filtered.iterrows()
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    with st.expander("Inspect Frozen Experimental Protocol & Markdown Findings"):
        t1, t2 = st.tabs(["Research Findings Summary", "Frozen Protocol JSON"])
        with t1:
            md_txt = get_benchmark_text("research_findings.md")
            st.markdown(md_txt if md_txt else "No research_findings.md found.")
        with t2:
            if protocol:
                st.json(protocol)

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from services.research_loader import get_benchmark_csv
from views.ui_components import render_disclosure_box, render_empty_state, render_kpi_card, render_page_header


def render_computational_efficiency_view(student: dict | None = None) -> None:
    render_page_header(
        "Computational Efficiency & Performance Trade-Offs",
        "Comparable CPU benchmarking separating parameter fitting, hyperparameter search, single-response inference, batch throughput, storage, and available memory telemetry.",
        badge_text="Systems & Complexity Analysis",
    )

    cost_df = get_benchmark_csv("computational_cost.csv")
    within_df = get_benchmark_csv("within_cohort_comparison.csv")

    if cost_df is None or cost_df.empty:
        render_empty_state(
            "Computational Cost Artifacts Missing",
            "Expected `results/v2/final_benchmark/computational_cost.csv` was not found.",
        )
        return

    render_disclosure_box(
        "Memory Telemetry & Fair Timing Protocol",
        "All timings were collected on CPU with explicit warm-up passes and repeated runs (batch size = 64 for neural models). "
        "IMPORTANT: `peak_python_heap_mb` records Python heap allocations via `tracemalloc` for neural models (not full native C++/PyTorch tensor allocators), "
        "and OS `process_rss_mb` returned unavailable (`None`) on this environment—so unavailable RSS is explicitly left blank rather than conflated with Python heap. "
        "Note also that Model F (PFA) achieves faster batch throughput (1.45 ms/1k in F19) and faster fitting (0.10 s) than sequential BKT.",
    )

    coh_pick = st.radio(
        "Select Hardware Benchmark Cohort:",
        options=["F19", "S19"],
        format_func=lambda c: "Fall 2019 Held-Out Test (2,515 targets)" if c == "F19" else "Spring 2019 Held-Out Test (1,706 targets)",
        horizontal=True,
        key="eff_cohort",
    )

    sub_cost = cost_df[cost_df["cohort"] == coh_pick].copy()
    exp_id = "EXP_B_F19_WITHIN" if coh_pick == "F19" else "EXP_A_S19_WITHIN"

    fastest_batch = sub_cost.sort_values("batch_ms_per_1k_responses").iloc[0]
    fastest_single = sub_cost.sort_values("single_response_latency_ms").iloc[0]
    max_params = sub_cost.sort_values("trainable_params", ascending=False).iloc[0]

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Fastest Batch Throughput", f"{fastest_batch['batch_ms_per_1k_responses']:.2f} ms/1k", fastest_batch["model_name"])
    with k2:
        render_kpi_card("Fastest Single-Step Latency", f"{fastest_single['single_response_latency_ms']:.4f} ms", fastest_single["model_name"])
    with k3:
        render_kpi_card("Largest Parameter Footprint", f"{int(max_params['trainable_params']):,} params", f"{max_params['model_name']} ({int(max_params['model_storage_bytes']):,} B)")

    if within_df is not None and not within_df.empty:
        perf = within_df[
            (within_df["experiment_id"] == exp_id)
            & (within_df["horizon_mode"] == "immediate_post_diag")
            & (within_df["diagnostic_length"] == 3)
        ][["model_key", "log_loss_mean", "roc_auc_mean"]]
        merged = sub_cost.merge(perf, on="model_key", how="left")
        merged["params_plot"] = merged["trainable_params"].clip(lower=1)

        c1, c2 = st.columns(2)
        with c1:
            fig1 = px.scatter(
                merged,
                x="batch_ms_per_1k_responses",
                y="log_loss_mean",
                color="model_name",
                text="model_key",
                log_x=True,
                title="Predictive Log Loss vs. Batch Inference Latency (Log X)",
                labels={"batch_ms_per_1k_responses": "Batch Latency (ms / 1,000 responses)", "log_loss_mean": "Test Log Loss (Lower = Better)"},
            )
            fig1.update_traces(textposition="top center", marker=dict(size=12))
            fig1.update_layout(template="plotly_white", showlegend=False, height=370)
            st.plotly_chart(fig1, use_container_width=True)

        with c2:
            fig2 = px.scatter(
                merged,
                x="params_plot",
                y="log_loss_mean",
                color="model_name",
                text="model_key",
                log_x=True,
                title="Predictive Log Loss vs. Parameter Count (Log X)",
                labels={"params_plot": "Trainable Parameters (clamped >=1 for log)", "log_loss_mean": "Test Log Loss (Lower = Better)"},
            )
            fig2.update_traces(textposition="top center", marker=dict(size=12))
            fig2.update_layout(template="plotly_white", showlegend=False, height=370)
            st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Detailed Computational Cost & Storage Table")
    disp = pd.DataFrame(
        [
            {
                "Model": r["model_name"],
                "Params": int(r["trainable_params"]),
                "Fit Time (s)": round(float(r["param_fit_time_sec"]), 3),
                "HPO Time (s)": round(float(r["hpo_search_time_sec"]), 3),
                "Init (ms)": round(float(r["model_init_time_ms"]), 3),
                "Single Latency (ms)": round(float(r["single_response_latency_ms"]), 4),
                "Batch (ms / 1k)": round(float(r["batch_ms_per_1k_responses"]), 2),
                "Storage (bytes)": f"{int(r['model_storage_bytes']):,}",
                "Python Heap (MB)": f"{r['peak_python_heap_mb']:.2f}" if pd.notna(r["peak_python_heap_mb"]) else "N/A (not traced)",
                "Process RSS (MB)": f"{r['process_rss_mb']:.2f}" if pd.notna(r["process_rss_mb"]) else "Unavailable",
            }
            for _, r in sub_cost.iterrows()
        ]
    )
    st.dataframe(disp, use_container_width=True, hide_index=True)

from __future__ import annotations

import pandas as pd
import streamlit as st

from services.research_loader import (
    FINAL_BENCHMARK_DIR,
    get_benchmark_csv,
    get_benchmark_json,
    get_benchmark_text,
    get_v2_dataset_summary,
    list_available_figures,
)
from views.ui_components import render_disclosure_box, render_empty_state, render_kpi_card, render_page_header


def _count_exported_predictions() -> int:
    """Inspect experiment_log.txt or CSV header/line count without loading 215MB into memory."""
    log_txt = get_benchmark_text("experiment_log.txt") or ""
    for line in log_txt.splitlines():
        if "primary prediction rows to test_predictions.csv" in line:
            digits = "".join(ch for ch in line.split("Exported")[1].split("primary")[0] if ch.isdigit())
            if digits:
                return int(digits)
    pred_path = FINAL_BENCHMARK_DIR / "test_predictions.csv"
    if pred_path.exists():
        with pred_path.open("rb") as f:
            return max(sum(1 for _ in f) - 1, 0)
    return 0


def render_research_overview_view(student: dict | None = None) -> None:
    render_page_header(
        "AdaptiveCode V2 — Empirical Research Overview",
        "End-to-end research architecture, multi-cohort CodeWorkout datasets, and benchmark artifacts from frozen Phase 4 evaluation.",
        badge_text="Research Dashboard • BT0932",
    )

    ds_sum = get_benchmark_json("dataset_summary.json")
    protocol = get_benchmark_json("frozen_protocol.json")
    v2_compat = get_v2_dataset_summary()
    figs = [f for f in list_available_figures() if f["exists"]]

    if ds_sum is None or protocol is None:
        render_empty_state(
            "Final Benchmark Artifacts Not Found",
            "Expected artifacts under results/v2/final_benchmark/ were not found. Run `python -m research.v2_final_benchmark` to generate them.",
        )
        return

    n_students = ds_sum.get("combined_unique_cohort_students", 0)
    n_all = ds_sum.get("combined_all_attempts", 0)
    n_first = ds_sum.get("combined_first_attempts", 0)
    n_models = len(protocol.get("models", {}))
    n_runs = len(protocol.get("split_protocol", {}).get("repeated_run_seeds", []))
    n_preds = _count_exported_predictions()

    s19_meta = (v2_compat or {}).get("cohorts", {}).get("s19", {})
    n_problems = s19_meta.get("problem_count", 50)
    n_assignments = s19_meta.get("assignment_count", 5)

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    with r1c1:
        render_kpi_card("Cohort Students", f"{n_students:,}", "S19 (413) + F19 (506), 0 overlap")
    with r1c2:
        render_kpi_card("Run.Program Attempts", f"{n_all:,}", "Filtered from 561,746 raw events")
    with r1c3:
        render_kpi_card("First-Attempt Rows", f"{n_first:,}", f"{n_problems} shared problems, {n_assignments} assignments")
    with r1c4:
        render_kpi_card("Models & Runs", f"{n_models} Models × {n_runs} Runs", f"{n_preds:,} exported test predictions")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    with r2c1:
        render_kpi_card("Academic Cohorts", "2 Cohorts", "CodeWorkout Spring 2019 & Fall 2019")
    with r2c2:
        render_kpi_card("Proxy Knowledge Groups", f"{n_assignments} Assignment Groups", "Not verified concept annotations")
    with r2c3:
        render_kpi_card("Pre-UI Automated Tests", "41 Passed", "Verified prior to UI upgrade")
    with r2c4:
        render_kpi_card("Publication Figures", f"{len(figs)} Figures", "Saved at 300 DPI PNG")

    render_disclosure_box(
        "Offline Empirical Research vs. Live Java Application",
        "All benchmark evaluations in this Research section use historical CodeWorkout Spring 2019 & Fall 2019 submission logs "
        "(grouped by AssignmentGroup_<ID> proxies). The live student learning modules (Diagnostic & Adaptive Practice) use AdaptiveCode's "
        "115 original Java concept questions. Strong offline predictive accuracy does NOT prove improved real-world student learning outcomes.",
    )

    st.subheader("Research & Adaptive Learning Workflow")
    st.markdown(
        """
        <div class="ac-card" style="text-align:center; font-weight:600; color:#0F172A; font-size:0.95rem;">
            Diagnostic History (N = 1..4) &nbsp;→&nbsp; Model Initialization (A–E) / Sequence Encoding (F–H)
            &nbsp;→&nbsp; Knowledge Tracing &nbsp;→&nbsp; Pre-Observation P(Correct) Prediction
            &nbsp;→&nbsp; Adaptive Recommendation (Live Policy) &nbsp;→&nbsp; Statistical & Calibration Evaluation
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Quick Navigation Across Research Modules")
    q1, q2, q3, q4 = st.columns(4)
    if q1.button("Explore CodeWorkout Datasets", use_container_width=True):
        st.session_state["nav_page"] = "Dataset Explorer"
        st.rerun()
    if q2.button("View 8-Model Benchmark Results", type="primary", use_container_width=True):
        st.session_state["nav_page"] = "Benchmark Results"
        st.rerun()
    if q3.button("Inspect Statistical Tests & CIs", use_container_width=True):
        st.session_state["nav_page"] = "Statistical Analysis"
        st.rerun()
    if q4.button("Open 300 DPI Figures Gallery", use_container_width=True):
        st.session_state["nav_page"] = "Research Figures"
        st.rerun()

    # Compact protocol & finding snapshot
    within_df = get_benchmark_csv("within_cohort_comparison.csv")
    if within_df is not None and not within_df.empty:
        st.subheader("Confirmatory Fall 2019 Snapshot (N = 3, Immediate Post-Diagnostic)")
        snap = within_df[
            (within_df["experiment_id"] == "EXP_B_F19_WITHIN")
            & (within_df["horizon_mode"] == "immediate_post_diag")
            & (within_df["diagnostic_length"] == 3)
        ][["model_name", "roc_auc_mean", "log_loss_mean", "brier_score_mean", "accuracy_mean", "ece_mean"]].copy()
        snap.columns = ["Model", "ROC-AUC", "Log Loss", "Brier Score", "Accuracy", "ECE"]
        st.dataframe(snap, use_container_width=True, hide_index=True)

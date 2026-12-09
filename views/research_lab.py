from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from research.codeworkout_preprocess import SKILL_PROXY_NOTE
from research.evaluate import run_research_experiment
from research.preprocess import CODEWORKOUT_GUIDANCE, preprocess_interaction_dataset
from views.ui_components import CODEWORKOUT_REDISTRIBUTION_NOTICE, render_kpi_card, render_page_header

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEMO_DATASET_PATH = DATA_DIR / "demo_dataset.csv"
PROCESSED_DIR = DATA_DIR / "processed"
V2_SUMMARY_PATH = Path(__file__).resolve().parent.parent / "results" / "v2" / "dataset_summary.json"
CW_REPORT_PATH = PROCESSED_DIR / "codeworkout_inspection_report.json"

CW_COHORT_DATASETS = {
    "Spring 2019 (S19) — First Attempts (16,179 rows)": {
        "path": PROCESSED_DIR / "codeworkout_s19_first_attempts.csv",
        "cohort_key": "s19",
        "label": "CodeWorkout S19 (First Attempts, Assignment Proxy)",
    },
    "Spring 2019 (S19) — All Run.Program Attempts (69,627 rows)": {
        "path": PROCESSED_DIR / "codeworkout_s19_all_attempts.csv",
        "cohort_key": "s19",
        "label": "CodeWorkout S19 (All Run.Program Attempts, Assignment Proxy)",
    },
    "Fall 2019 (F19) — First Attempts (24,032 rows)": {
        "path": PROCESSED_DIR / "codeworkout_f19_first_attempts.csv",
        "cohort_key": "f19",
        "label": "CodeWorkout F19 (First Attempts, Assignment Proxy)",
    },
    "Fall 2019 (F19) — All Run.Program Attempts (125,578 rows)": {
        "path": PROCESSED_DIR / "codeworkout_f19_all_attempts.csv",
        "cohort_key": "f19",
        "label": "CodeWorkout F19 (All Run.Program Attempts, Assignment Proxy)",
    },
}


def _guess_column(columns: list[str], candidates: list[str]) -> int:
    lower_map = {c.lower(): idx for idx, c in enumerate(columns)}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return 0


def render_research_lab_view(student: dict) -> None:
    render_page_header(
        "Research & Interactive Evaluation Lab",
        "Leak-free offline experiment runner for Models A–E across diagnostic lengths with SciPy parameter estimation and multi-cohort CodeWorkout S19/F19 support.",
        badge_text="Experimental Research Pipeline",
    )

    st.info(CODEWORKOUT_GUIDANCE)

    source_mode = st.radio(
        "Select Evaluation Dataset Source:",
        options=[
            "Synthetic Demonstration Dataset (data/demo_dataset.csv)",
            "Upload External CSV Dataset",
            "Real CodeWorkout S19/F19 Datasets (Processed Variants)",
        ],
        horizontal=True,
    )

    is_synthetic = source_mode.startswith("Synthetic")
    is_codeworkout_processed = source_mode.startswith("Real CodeWorkout")
    df_raw: pd.DataFrame | None = None
    dataset_label = "Synthetic Demonstration Dataset"

    if is_codeworkout_processed:
        cw_choice = st.selectbox(
            "Select Cohort & Preprocessing Variant:",
            options=list(CW_COHORT_DATASETS.keys()),
        )
        cfg_cw = CW_COHORT_DATASETS[cw_choice]
        selected_path = cfg_cw["path"]
        cohort_key = cfg_cw["cohort_key"]
        dataset_label = cfg_cw["label"]

        if not selected_path.exists():
            st.info(
                f"{CODEWORKOUT_REDISTRIBUTION_NOTICE}\n\n"
                f"Expected local file (`{selected_path.name}`) is not bundled in the public cloud package. "
                "Select **Synthetic Demonstration Dataset** or **Upload External CSV Dataset** above to run live offline experiments."
            )
            return

        st.warning(f"⚠️ {SKILL_PROXY_NOTE}")

        if V2_SUMMARY_PATH.exists():
            v2_sum = json.loads(V2_SUMMARY_PATH.read_text(encoding="utf-8"))
            cw_rep = v2_sum["cohorts"].get(cohort_key)
            if cw_rep is not None:
                with st.expander(f"View {cohort_key.upper()} Cohort Inspection Summary"):
                    c_cw1, c_cw2, c_cw3, c_cw4 = st.columns(4)
                    with c_cw1:
                        render_kpi_card("Students", str(cw_rep["student_count"]), f"Cohort: {cw_rep['cohort']}")
                    with c_cw2:
                        render_kpi_card("Problems / Assignments", f"{cw_rep['problem_count']} / {cw_rep['assignment_count']}", "10 problems per assignment")
                    with c_cw3:
                        render_kpi_card(
                            "All Attempts Accuracy",
                            f"{cw_rep['all_attempts_correct_rate'] * 100:.2f}%",
                            f"{cw_rep['full_score_attempts']:,} / {cw_rep['run_program_events']:,} (partial: {cw_rep['partial_score_attempts']:,})",
                        )
                    with c_cw4:
                        render_kpi_card(
                            "First-Attempt Accuracy",
                            f"{cw_rep['first_attempts_correct_rate'] * 100:.2f}%",
                            f"{cw_rep['first_attempts_correct_count']:,} / {cw_rep['first_attempts_count']:,} pairs",
                        )
        elif CW_REPORT_PATH.exists() and cohort_key == "s19":
            with st.expander("View CodeWorkout S19 Inspection Summary"):
                cw_rep = json.loads(CW_REPORT_PATH.read_text(encoding="utf-8"))
                st.json(cw_rep)

        df_raw = pd.read_csv(selected_path)

    elif is_synthetic:
        st.warning(
            "⚠️ DEMONSTRATION DATA WARNING: You are using the built-in synthetic demonstration dataset. "
            "All metrics and plots generated from this dataset verify software pipeline correctness ONLY "
            "and MUST NOT be reported as empirical research evidence."
        )
        if not DEMO_DATASET_PATH.exists():
            st.error(f"Synthetic demo dataset missing at {DEMO_DATASET_PATH}.")
            return
        df_raw = pd.read_csv(DEMO_DATASET_PATH)
    else:
        uploaded = st.file_uploader("Upload student interaction CSV", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV containing student_id, question_id, skill, correct, and timestamp/sequence_index.")
            return
        df_raw = pd.read_csv(uploaded)
        dataset_label = uploaded.name

    st.subheader("1. Dataset Preview & Column Mapping")
    st.dataframe(df_raw.head(10), use_container_width=True, hide_index=True)

    cols = df_raw.columns.tolist()
    m1, m2, m3, m4, m5 = st.columns(5)
    col_student = m1.selectbox("student_id column", cols, index=_guess_column(cols, ["student_id", "subjectid", "user_id"]))
    col_question = m2.selectbox("question_id column", cols, index=_guess_column(cols, ["question_id", "problemid", "item_id"]))
    col_skill = m3.selectbox("skill / proxy group column", cols, index=_guess_column(cols, ["skill", "topic", "kc"]))
    col_correct = m4.selectbox("correctness column", cols, index=_guess_column(cols, ["correct", "score", "is_correct"]))
    col_order = m5.selectbox(
        "timestamp / sequence_index",
        cols,
        index=_guess_column(cols, ["sequence_index", "timestamp", "servertimestamp", "order"]),
    )

    drop_dups = st.checkbox("Remove duplicate (student, question, skill, order) rows", value=True)

    try:
        clean_df, report = preprocess_interaction_dataset(
            df_raw,
            column_mapping={
                "student_id": col_student,
                "question_id": col_question,
                "skill": col_skill,
                "correct": col_correct,
                "order_col": col_order,
            },
            drop_duplicates=drop_dups,
        )
    except Exception as exc:
        st.error(f"Dataset validation failed: {exc}")
        return

    st.subheader("2. Preprocessing & Validation Summary")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Valid Rows", str(report.valid_rows), f"Raw: {report.raw_rows} | Dropped NA: {report.dropped_missing_rows}")
    with k2:
        render_kpi_card("Unique Students", str(report.unique_students), "Used for student-level split")
    with k3:
        render_kpi_card("Unique Skill Groups", str(report.unique_skills), f"Problems: {report.unique_questions}")
    with k4:
        render_kpi_card("Duplicates", str(report.duplicate_rows_detected), f"Removed: {report.duplicate_rows_removed}")
    with k5:
        render_kpi_card("Overall Accuracy", f"{report.overall_correct_rate * 100:.1f}%", f"Order: {report.order_mode}")

    for w in report.warnings:
        st.warning(w)

    st.subheader("3. Experimental Protocol & Execution")
    c_cfg1, c_cfg2, c_cfg3, c_cfg4 = st.columns(4)
    diag_lengths = c_cfg1.multiselect(
        "Diagnostic Lengths (N)",
        options=[1, 2, 3, 4, 5],
        default=[1, 2, 3, 4],
    )
    seed = int(c_cfg2.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1))
    fit_params = c_cfg3.checkbox("Fit BKT via SciPy (Train+Val)", value=True)
    consistent_horizon = c_cfg4.checkbox(
        "Align Held-Out Horizon (max N)",
        value=True,
        help="Evaluates every diagnostic length N on the exact same held-out test population and target interactions [max_N:].",
    )
    include_candidates = st.checkbox(
        "Include Experimental Candidate Models D & E (Source-Derived Priors & Validation Selection)",
        value=False,
        help="Adds candidate Model D (Population Shrinkage) and Model E (Reliability-Weighted Emission Blend) for research comparison only; student-facing practice remains on Model C.",
    )

    if st.button("Run Leak-Free Model Evaluation", type="primary", use_container_width=True):
        if not diag_lengths:
            st.warning("Select at least one diagnostic length N.")
        else:
            with st.spinner("Splitting students, fitting on train/val, and evaluating models on test set..."):
                exp_result = run_research_experiment(
                    clean_df=clean_df,
                    diagnostic_lengths=sorted(diag_lengths),
                    fit_parameters=fit_params,
                    seed=seed,
                    is_synthetic_demo=is_synthetic,
                    dataset_label=dataset_label,
                    save_results=True,
                    consistent_eval_horizon=consistent_horizon,
                    include_candidate_models=include_candidates,
                )
            st.session_state["last_research_result"] = exp_result

    exp_result = st.session_state.get("last_research_result")
    if exp_result is not None:
        cfg = exp_result["config"]
        summary_df = exp_result["summary_df"]

        if cfg["is_synthetic_demo"]:
            st.warning(
                "⚠️ SYNTHETIC DEMONSTRATION RESULT: Generated from synthetic data for pipeline verification only — NOT empirical evidence."
            )
        elif "Assignment Proxy" in cfg["dataset_label"]:
            st.info(
                "ℹ️ CodeWorkout Assignment-Proxy Experiment: Skill groups correspond to AssignmentGroup_<ID> rather than verified programming concepts."
            )

        st.success(f"Experiment completed and saved to `{exp_result['saved_json_path']}`.")

        p = cfg["bkt_parameters"]
        split = cfg["split_counts"]
        fit_meta = cfg["parameter_fitting"]
        st.markdown(
            f"**Split (Zero Leakage):** Train = {split['train_students']} students ({split['train_rows']} rows) | "
            f"Val = {split['val_students']} students ({split['val_rows']} rows) | "
            f"Test = {split['test_students']} students ({split['test_rows']} rows)"
        )
        st.markdown(
            f"**BKT Parameters Used ({fit_meta['selected_params_source']}):** "
            f"P(L0)={p['p_l0']:.3f}, P(T)={p['p_t']:.3f}, P(G)={p['p_g']:.3f}, P(S)={p['p_s']:.3f}"
        )
        if cfg.get("include_candidate_models") and cfg.get("candidate_hyperparameters"):
            ch = cfg["candidate_hyperparameters"]
            st.info(
                f"Experimental Research Candidates Active — Model D (`kappa={ch['selected_kappa_d']}`) & "
                f"Model E (`kappa={ch['selected_kappa_e']}, w={ch['selected_weight_e']}`) selected via {ch['selection_criterion']}."
            )
        if fit_meta.get("fallback_triggered"):
            st.info(f"Parameter Fallback Notice: {fit_meta.get('fallback_reason')}")

        st.subheader("4. Held-Out Test Set Evaluation Metrics")
        disp_cols = [
            "diagnostic_length",
            "eval_start_index",
            "evaluated_sequences",
            "model_name",
            "n_samples",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "brier_score",
            "log_loss",
            "notes",
        ]
        st.dataframe(summary_df[disp_cols], use_container_width=True, hide_index=True)

        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            fig_ll = px.line(
                summary_df,
                x="diagnostic_length",
                y="log_loss",
                color="model_name",
                markers=True,
                title="Log Loss Across Diagnostic Lengths (Lower is Better)",
                labels={"diagnostic_length": "Diagnostic Length (N)", "log_loss": "Log Loss"},
            )
            fig_ll.update_layout(template="plotly_white", height=350)
            st.plotly_chart(fig_ll, use_container_width=True)

        with c_chart2:
            fig_bs = px.line(
                summary_df,
                x="diagnostic_length",
                y="brier_score",
                color="model_name",
                markers=True,
                title="Brier Score Across Diagnostic Lengths (Lower is Better)",
                labels={"diagnostic_length": "Diagnostic Length (N)", "brier_score": "Brier Score"},
            )
            fig_bs.update_layout(template="plotly_white", height=350)
            st.plotly_chart(fig_bs, use_container_width=True)

        selected_n = st.selectbox("Inspect Detailed Predictions & Mastery Trajectories for N =", cfg["diagnostic_lengths"])
        detail = exp_result["results_by_n"][int(selected_n)]
        pred_df = detail["predictions_df"]
        if not pred_df.empty:
            mastery_cols = [c for c in ["model_a_mastery", "model_b_mastery", "model_c_mastery", "model_d_mastery", "model_e_mastery"] if c in pred_df.columns]
            mean_traj = (
                pred_df.groupby("practice_step", as_index=False)[mastery_cols]
                .mean()
                .melt(id_vars="practice_step", var_name="Model", value_name="Mean Mastery")
            )
            fig_traj = px.line(
                mean_traj,
                x="practice_step",
                y="Mean Mastery",
                color="Model",
                markers=True,
                title=f"Mean Test-Set Mastery Progression After N={selected_n} Diagnostic Items",
            )
            fig_traj.update_layout(yaxis_range=[0, 1.02], template="plotly_white", height=340)
            st.plotly_chart(fig_traj, use_container_width=True)

        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Evaluation Summary (CSV)",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="adaptivecode_evaluation_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
        d2.download_button(
            "Download Full Experiment Config & Results (JSON)",
            data=json.dumps(cfg, indent=2).encode("utf-8"),
            file_name="adaptivecode_experiment_results.json",
            mime="application/json",
            use_container_width=True,
        )

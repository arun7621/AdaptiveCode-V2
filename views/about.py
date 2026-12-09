from __future__ import annotations

import streamlit as st

from models.diagnostic import HEURISTIC_DISCLOSURE
from models.recommendation import POLICY_DISTINCTION_NOTE
from services.live_models import JAVA_TOPIC_VALIDATION_DISCLOSURE
from services.research_loader import get_benchmark_json
from views.ui_components import render_disclosure_box, render_page_header


def render_about_view() -> None:
    render_page_header(
        "AdaptiveCode V2 — Capstone Project Overview",
        "An Adaptive Learning Framework Using Diagnostic-Initialized Knowledge Tracing for Personalized Programming Education",
        badge_text="Project ID: BT0932 • Galgotias University • Session 2026–27",
    )

    ds_sum = get_benchmark_json("dataset_summary.json") or {}

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Official Academic Project Details")
        st.markdown(
            """
            - **Application Name:** AdaptiveCode V2
            - **Approved Project Title:** *An Adaptive Learning Framework Using Diagnostic-Initialized Knowledge Tracing for Personalized Programming Education*
            - **Project ID:** BT0932
            - **University:** Galgotias University
            - **School:** School of Computer Science and Engineering
            - **Students:**
              - **Kumar Arun** (`23SCSE1010434`)
              - **Jayesh Kumar** (`24SCSE1010130`)
            - **Project Guide:** **Mr. Gazy Abbas**, Assistant Professor
            - **Academic Session:** 2026–27
            - **Core Stack:** Python 3.12, Streamlit, SQLite, Pandas, NumPy, SciPy, Scikit-learn, Plotly, Matplotlib, PyTorch (research evaluation), Pytest
            """
        )

        st.subheader("Research Objectives & System Architecture")
        st.markdown(
            """
            AdaptiveCode V2 pairs an end-to-end interactive Java tutoring platform (`115` original Java questions across `5` topics, persistent SQLite tracking, `15`-item diagnostic pre-test, selectable five-model BKT state engine, and rule-based difficulty recommender) with a rigorous, leak-free offline benchmark evaluating **eight knowledge-tracing models (A–H)** across **Spring 2019** and **Fall 2019 CodeWorkout** cohorts.
            """
        )

        st.subheader("Eight-Model Comparative Framework")
        st.markdown(
            """
            1. **Model A — Standard BKT:** Ignores diagnostic items; population prior `P(L0)`.
            2. **Model B — Diagnostic-Updated Standard BKT:** Recommended conventional baseline; sequential Bayesian updates across diagnostic & practice.
            3. **Model C — Laplace-Initialized BKT:** Original V1 heuristic `(c + 1) / (n + 2)`.
            4. **Model D — Population-Informed BKT:** Experimental heuristic shrinking toward source training prior `mu`.
            5. **Model E — Reliability-Weighted BKT:** Experimental heuristic blending `p_B` with guess/slip-inverted diagnostic correctness.
            6. **Model F — Performance Factors Analysis (PFA):** Regularized logistic regression over prior skill successes & failures.
            7. **Model G — Deep Knowledge Tracing (DKT):** PyTorch LSTM sequential response predictor.
            8. **Model H — Self-Attentive Knowledge Tracing (SAKT):** PyTorch causal self-attention sequence model.
            """
        )

    with c2:
        st.subheader("Real Datasets & Evaluation Methodology")
        total_attempts = ds_sum.get("combined_all_attempts", 195205)
        total_first = ds_sum.get("combined_first_attempts", 40211)
        total_stu = ds_sum.get("combined_unique_cohort_students", 919)
        st.markdown(
            f"""
            - **External Benchmark Data:** CodeWorkout Spring 2019 & Fall 2019 (`{total_stu}` cohort-specific students, `{total_attempts:,}` total `Run.Program` attempts, `{total_first:,}` first-attempt interactions across `50` shared problems & `5` assignment groups).
            - **Validation & Confirmatory Protocol:** `70% / 15% / 15%` fixed student-disjoint splits across `10` seeds; source-only hyperparameter tuning; target-ID parity across all 8 models; student-clustered `5,000`-resample bootstrap CIs; `10,000`-resample permutation tests with Holm-Bonferroni correction.
            - **Principal Finding:** In the confirmatory Fall 2019 benchmark (`N = 3`, immediate post-diagnostic), Model E showed **no statistically significant improvement over Model B** (`diff = -0.000060`, `p = 0.9223`), while outperforming Models A and C; DKT and SAKT achieved the strongest overall predictive log loss and ROC-AUC.
            """
        )

        st.subheader("Key Limitations & Future Work")
        st.markdown(
            """
            - **Offline Evaluation Only:** Completed experiments measure predictive response accuracy on historical submission logs. **A controlled real-world student learning study has NOT yet been conducted**, so causal improvements in student learning outcomes are not claimed.
            - **Proxy Skills & Single Institution:** CodeWorkout provides `AssignmentGroup_<ID>` proxy skills from one university rather than verified concept labels.
            - **Future Work:** Multi-concept IRT/BKT modeling, verified concept tagging of programming corpora, and prospective randomized classroom evaluations.
            """
        )

        st.subheader("Mathematical Foundations")
        st.latex(r"P(\text{Correct}) = P(L)(1 - P(S)) + (1 - P(L))P(G)")
        st.latex(r"p_D = \frac{c + \kappa\mu}{n + \kappa}, \quad p_E = (1 - w)\,p_B + w\cdot\operatorname{clip}\!\left(\frac{q - P(G)}{1 - P(S) - P(G)}\right)")

    render_disclosure_box("Methodological & Pedagogical Disclosures", f"{HEURISTIC_DISCLOSURE} {POLICY_DISTINCTION_NOTE} {JAVA_TOPIC_VALIDATION_DISCLOSURE}")

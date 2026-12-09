from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from services.research_loader import (
    CODEWORKOUT_DATASET_CATALOG,
    get_processed_dataset,
    get_v2_dataset_summary,
)
from views.ui_components import (
    CODEWORKOUT_REDISTRIBUTION_NOTICE,
    render_disclosure_box,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)


def _render_compatibility_tab(v2_sum: dict) -> None:
    compat = v2_sum.get("compatibility", {})
    shift = compat.get("assignment_level_distribution_shift", {})
    if not compat:
        render_empty_state("Compatibility Summary Unavailable", "`results/v2/dataset_summary.json` not found.")
        return
    st.markdown(
        f"- **Student Overlap (Raw & Namespaced):** `{compat.get('student_overlap_raw', 0)}` overlapping IDs between S19 (`413`) and F19 (`506`).\n"
        f"- **Problem & Assignment Overlap:** `{compat.get('problem_overlap_count', 50)}` identical `ProblemID`s across `{compat.get('assignment_overlap_count', 5)}` identical `AssignmentID`s with matching mappings."
    )
    if shift:
        shift_rows = [
            {
                "Assignment Proxy": f"AssignmentGroup_{asg}",
                "S19 First-Attempt Rate (%)": round(vals["s19_first_attempt_rate"] * 100.0, 2),
                "F19 First-Attempt Rate (%)": round(vals["f19_first_attempt_rate"] * 100.0, 2),
                "F19 - S19 Shift (pp)": round(vals["f19_minus_s19"] * 100.0, 2),
            }
            for asg, vals in sorted(shift.items())
        ]
        s_df = pd.DataFrame(shift_rows)
        st.dataframe(s_df, use_container_width=True, hide_index=True)
        s_melt = s_df.melt(
            id_vars=["Assignment Proxy", "F19 - S19 Shift (pp)"],
            var_name="Cohort",
            value_name="First-Attempt Rate (%)",
        )
        fig_sh = px.bar(
            s_melt,
            x="Assignment Proxy",
            y="First-Attempt Rate (%)",
            color="Cohort",
            barmode="group",
            title="Cross-Cohort First-Attempt Difficulty Shift Across Assignment Groups",
        )
        fig_sh.update_layout(yaxis_range=[0, 65], template="plotly_white", height=340)
        st.plotly_chart(fig_sh, use_container_width=True)
    render_disclosure_box(
        "Content Equivalence Disclaimer",
        compat.get("content_equivalence_disclaimer", "Same institutional course; prompt text equivalence cannot be assumed without problem text."),
    )


def render_dataset_explorer_view(student: dict | None = None) -> None:
    render_page_header(
        "CodeWorkout Multi-Cohort Dataset Explorer",
        "Inspect processed Spring 2019 and Fall 2019 CodeWorkout datasets, score distributions, sequence lengths, and cohort compatibility.",
        badge_text="Data Exploration • S19 & F19",
    )

    st.warning("Assignment groups are proxy knowledge components and are not verified programming concept annotations.")

    dataset_choice = st.selectbox(
        "Select Processed CodeWorkout Dataset Variant:",
        options=list(CODEWORKOUT_DATASET_CATALOG.keys()),
        key="dataset_explorer_choice",
    )
    meta = CODEWORKOUT_DATASET_CATALOG[dataset_choice]
    v2_sum = get_v2_dataset_summary() or {}
    coh_lower = meta["cohort"].lower()
    coh_rep = v2_sum.get("cohorts", {}).get(coh_lower, {})

    df = get_processed_dataset(dataset_choice)
    if df is None or df.empty:
        st.info(CODEWORKOUT_REDISTRIBUTION_NOTICE)
        uploaded_local = st.file_uploader(
            f"Optional: Upload an authorized local `{meta['filename']}` CSV for row-level inspection",
            type=["csv"],
            key="dataset_explorer_local_upload",
        )
        if uploaded_local is not None:
            df = pd.read_csv(uploaded_local)

    if df is None or df.empty:
        st.caption(meta["description"])
        if coh_rep:
            k1, k2, k3, k4 = st.columns(4)
            is_first = "First" in meta["variant"]
            row_count = coh_rep.get("first_attempts_count", 0) if is_first else coh_rep.get("run_program_events", 0)
            corr_rate = coh_rep.get("first_attempts_correct_rate", 0.0) if is_first else coh_rep.get("all_attempts_correct_rate", 0.0)
            with k1:
                render_kpi_card("Aggregate Cohort Rows", f"{row_count:,}", f"Variant: {meta['variant']}")
            with k2:
                render_kpi_card("Unique Students", f"{coh_rep.get('student_count', 0):,}", f"Cohort {meta['cohort']} (Summary JSON)")
            with k3:
                render_kpi_card(
                    "Problems / Groups",
                    f"{coh_rep.get('problem_count', 50)} / {coh_rep.get('assignment_count', 5)}",
                    "10 problems per assignment",
                )
            with k4:
                render_kpi_card("Binary Correct Rate", f"{corr_rate * 100:.2f}%", "Verified from dataset_summary.json")

            tab_sum, tab_compat_only = st.tabs(
                ["Aggregate Cohort Metadata", "Spring vs. Fall 2019 Compatibility"]
            )
            with tab_sum:
                st.markdown(
                    f"- **Source Archive Member:** `{coh_rep.get('maintable_member', 'N/A')}`\n"
                    f"- **Total Raw Events:** `{coh_rep.get('total_maintable_events', 0):,}` → `Run.Program`: `{coh_rep.get('run_program_events', 0):,}`\n"
                    f"- **Full / Partial / Zero Scores:** `{coh_rep.get('full_score_attempts', 0):,}` / `{coh_rep.get('partial_score_attempts', 0):,}` / `{coh_rep.get('zero_score_attempts', 0):,}`\n"
                    f"- **Window (UTC):** `{coh_rep.get('timestamp_min', 'N/A')}` to `{coh_rep.get('timestamp_max', 'N/A')}`\n"
                    f"- **Row-Level Preview:** Disabled in public cloud deployment (no student telemetry CSV hosted)."
                )
            with tab_compat_only:
                _render_compatibility_tab(v2_sum)
        else:
            render_empty_state(
                "Row-Level Dataset Not Hosted",
                f"Processed file `{meta['filename']}` is excluded from public redistribution.",
            )
        return

    st.caption(meta["description"])

    n_rows = len(df)
    n_students = int(df["student_id"].nunique())
    n_problems = int(df["question_id"].nunique())
    n_assigns = int(df["assignment_id"].nunique()) if "assignment_id" in df.columns else int(df["skill"].nunique())
    correct_rate = float(df["correct"].mean())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Dataset Rows", f"{n_rows:,}", f"Variant: {meta['variant']}")
    with k2:
        render_kpi_card("Unique Students", f"{n_students:,}", f"Namespaced {meta['cohort']}_* IDs")
    with k3:
        render_kpi_card("Problems / Groups", f"{n_problems} / {n_assigns}", "10 problems per assignment")
    with k4:
        miss_total = int(df[["student_id", "question_id", "skill", "correct", "sequence_index"]].isna().sum().sum())
        render_kpi_card("Binary Correct Rate", f"{correct_rate * 100:.2f}%", f"Rule: Score == 1.0 | Missing: {miss_total}")

    # Distributions & Diagnostics
    tab_dist, tab_compat, tab_filter = st.tabs(
        ["Distributions & Sequence Stats", "Spring vs. Fall 2019 Compatibility", "Filter & Preview Records"]
    )

    with tab_dist:
        d1, d2 = st.columns(2)
        with d1:
            if "original_score" in df.columns:
                score_cats = df["original_score"].apply(
                    lambda s: "Full Score (1.0)" if float(s) >= 1.0 - 1e-9 else ("Zero Score (0.0)" if float(s) <= 1e-9 else "Partial Score (0 < s < 1)")
                ).value_counts().reset_index()
                score_cats.columns = ["Score Category", "Count"]
                fig_sc = px.pie(
                    score_cats,
                    names="Score Category",
                    values="Count",
                    hole=0.45,
                    title="Original Score Distribution",
                    color="Score Category",
                    color_discrete_map={
                        "Full Score (1.0)": "#16A34A",
                        "Partial Score (0 < s < 1)": "#D97706",
                        "Zero Score (0.0)": "#DC2626",
                    },
                )
                fig_sc.update_layout(template="plotly_white", height=340)
                st.plotly_chart(fig_sc, use_container_width=True)

        with d2:
            seq_lens = df.groupby(["student_id", "skill"], as_index=False)["sequence_index"].count()
            seq_lens.columns = ["student_id", "skill", "Sequence Length"]
            fig_len = px.histogram(
                seq_lens,
                x="Sequence Length",
                nbins=min(30, max(5, int(seq_lens["Sequence Length"].nunique()))),
                title="Student-Assignment Sequence Length Distribution",
                color_discrete_sequence=["#4F46E5"],
            )
            fig_len.update_layout(template="plotly_white", height=340)
            st.plotly_chart(fig_len, use_container_width=True)

        asg_df = (
            df.groupby("skill", as_index=False)
            .agg(
                Interactions=("correct", "count"),
                Unique_Students=("student_id", "nunique"),
                Unique_Problems=("question_id", "nunique"),
                Correct_Rate=("correct", "mean"),
                Mean_Score=("original_score", "mean"),
            )
            .sort_values("skill")
        )
        asg_df["Correct Rate (%)"] = (asg_df["Correct_Rate"] * 100.0).round(2)
        asg_df["Mean Score"] = asg_df["Mean_Score"].round(4)
        st.markdown("**Assignment-Proxy Group Summary:**")
        st.dataframe(
            asg_df[["skill", "Interactions", "Unique_Students", "Unique_Problems", "Correct Rate (%)", "Mean Score"]],
            use_container_width=True,
            hide_index=True,
        )

        if coh_rep:
            with st.expander("Preprocessing Decisions, Chronology Ties & Repeated-Attempt Statistics"):
                st.markdown(
                    f"- **Source Archive Member:** `{coh_rep.get('maintable_member', 'N/A')}`\n"
                    f"- **Total Raw Events:** `{coh_rep.get('total_maintable_events', 0):,}` → `Run.Program` only: `{coh_rep.get('run_program_events', 0):,}` (`Compile` & `Compile.Error` excluded)\n"
                    f"- **Repeated Student-Problem Pairs:** `{coh_rep.get('repeated_attempt_pairs', 0):,}` pairs (`mean = {coh_rep.get('mean_attempts_per_pair', coh_rep.get('mean_attempts_per_student_problem', 0)):.2f}`, `median = {coh_rep.get('median_attempts_per_student_problem', 0)}`, `max = {coh_rep.get('max_attempts_per_student_problem', 0)}`)\n"
                    f"- **Same-Second Timestamp Ties:** `{coh_rep.get('student_problem_timestamp_ties', 0):,}` resolved deterministically by `source_order` + `event_id`\n"
                    f"- **Leakage Exclusions:** `Subject.csv` `X-Grade` and `early.csv`/`late.csv` future-derived labels are strictly excluded."
                )

    with tab_compat:
        _render_compatibility_tab(v2_sum)

    with tab_filter:
        f1, f2, f3 = st.columns(3)
        skills_opts = ["ALL"] + sorted(df["skill"].astype(str).unique().tolist())
        sel_skill = f1.selectbox("Filter by Assignment Proxy Group:", options=skills_opts)
        sel_corr = f2.selectbox("Filter by Correctness:", options=["ALL", "Correct (1)", "Incorrect (0)"])
        sid_query = f3.text_input("Filter Anonymized Student ID (contains):", placeholder="e.g., S19_00c5")

        filtered = df
        if sel_skill != "ALL":
            filtered = filtered[filtered["skill"].astype(str) == sel_skill]
        if sel_corr == "Correct (1)":
            filtered = filtered[filtered["correct"] == 1]
        elif sel_corr == "Incorrect (0)":
            filtered = filtered[filtered["correct"] == 0]
        if sid_query.strip():
            q_str = sid_query.strip().lower()
            filtered = filtered[filtered["student_id"].astype(str).str.lower().str.contains(q_str, na=False)]

        # Hide raw_student_id column in UI preview to keep identifier surface clean
        display_cols = [c for c in filtered.columns if c != "raw_student_id"]
        total_filt = len(filtered)

        p1, p2 = st.columns([1, 2])
        page_size = p1.selectbox("Rows per page:", options=[25, 50, 100], index=0)
        max_page = max(1, (total_filt + page_size - 1) // page_size)
        page_num = int(p2.number_input(f"Page (1 to {max_page}, matching {total_filt:,} rows):", min_value=1, max_value=max_page, value=1, step=1))
        start_idx = (page_num - 1) * page_size
        end_idx = min(start_idx + page_size, total_filt)

        st.dataframe(filtered[display_cols].iloc[start_idx:end_idx], use_container_width=True, hide_index=True)

        st.caption(
            "Dataset Access Notice: Export contains only anonymized processed CodeWorkout interaction columns (no private user data). "
            "Capped at 25,000 rows per download for browser responsiveness."
        )
        export_df = filtered[display_cols].head(25000)
        st.download_button(
            f"Export Filtered Sample ({len(export_df):,} rows CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"filtered_{meta['filename']}",
            mime="text/csv",
        )

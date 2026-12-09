from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from services.research_loader import get_benchmark_csv
from views.ui_components import render_disclosure_box, render_empty_state, render_kpi_card, render_page_header


def render_statistical_analysis_view(student: dict | None = None) -> None:
    render_page_header(
        "Statistical Hypothesis Testing & Confidence Intervals",
        "Student-clustered paired bootstrap confidence intervals (5,000 resamples), paired permutation tests (10,000 resamples), and Holm-Bonferroni corrections.",
        badge_text="Inferential Statistics",
    )

    tests_df = get_benchmark_csv("paired_statistical_tests.csv")
    boot_df = get_benchmark_csv("bootstrap_confidence_intervals.csv")

    if tests_df is None or boot_df is None or tests_df.empty:
        render_empty_state(
            "Statistical Artifacts Missing",
            "Expected `paired_statistical_tests.csv` and `bootstrap_confidence_intervals.csv` under `results/v2/final_benchmark/`.",
        )
        return

    prim = tests_df[tests_df["is_primary_hypothesis"] == True].iloc[0]
    prim_sw = boot_df[
        (boot_df["is_primary_hypothesis"] == True)
        & (boot_df["estimand"] == "student_weighted")
        & (boot_df["loss_type"] == "log_loss")
    ].iloc[0]

    st.warning("No statistically significant improvement over equally informed conventional BKT was established.")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Primary Diff (Model E − B)",
            f"{prim['mean_paired_diff']:+.6f}",
            "F19 Confirmatory, N=3 Imm Log Loss",
        )
    with k2:
        render_kpi_card(
            "95% Student Bootstrap CI",
            f"[{prim['ci_95_low']:+.4f}, {prim['ci_95_high']:+.4f}]",
            "Includes 0.0 (not statistically significant)",
        )
    with k3:
        render_kpi_card(
            "Permutation p-Value",
            f"{prim['permutation_p_value']:.4f}",
            f"10,000 student sign-flip resamples",
        )
    with k4:
        render_kpi_card(
            "Independent Student Clusters",
            f"{int(prim['n_students'])} Students",
            f"{int(prim['n_unique_targets']):,} unique targets × {int(prim['n_runs'])} runs",
        )

    render_disclosure_box(
        "Methodological & Interpretive Safeguard",
        f"Student-weighted sensitivity estimand: diff = {prim_sw['mean_paired_diff']:+.6f} "
        f"(95% CI [{prim_sw['ci_95_low']:+.6f}, {prim_sw['ci_95_high']:+.6f}], p = {prim_sw['permutation_p_value']:.4f}). "
        "Failure to reject the null hypothesis MUST NOT be interpreted as proof of equivalence. "
        "Meanwhile, Model E did show statistically supported log-loss reductions against under-informed Model A (-0.031126, Holm p=0.0006) "
        "and V1 Laplace Model C (-0.008620, Holm p=0.0006), while DKT (Model G) and SAKT (Model H) significantly outperformed Model E (Holm p=0.0006).",
    )

    st.subheader("Interactive Paired Log-Loss Confidence Interval Forest Plot")
    loss_pick = st.radio(
        "Metric & Estimand:",
        options=[
            ("log_loss", "interaction_weighted", "Log Loss — Interaction-Weighted (Primary)"),
            ("log_loss", "student_weighted", "Log Loss — Student-Weighted (Sensitivity)"),
            ("brier_score", "interaction_weighted", "Brier Score — Interaction-Weighted"),
        ],
        format_func=lambda x: x[2],
        horizontal=True,
        key="stat_estimand_pick",
    )
    ltype, estim, label_txt = loss_pick

    fam_opts = ["ALL"] + sorted(boot_df["family"].unique().tolist())
    sel_fam = st.selectbox("Filter Hypothesis Family:", options=fam_opts, key="stat_fam_select")

    f_sub = boot_df[(boot_df["loss_type"] == ltype) & (boot_df["estimand"] == estim)].copy()
    if sel_fam != "ALL":
        f_sub = f_sub[f_sub["family"] == sel_fam]

    if not f_sub.empty:
        f_plot = f_sub.iloc[::-1].copy()
        colors = [
            "#16A34A" if hi < 0 else ("#DC2626" if lo > 0 else "#4F46E5")
            for lo, hi in zip(f_plot["ci_95_low"], f_plot["ci_95_high"])
        ]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=f_plot["mean_paired_diff"],
                y=f_plot["comparison_label"],
                mode="markers",
                marker=dict(size=9, color=colors),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=(f_plot["ci_95_high"] - f_plot["mean_paired_diff"]).tolist(),
                    arrayminus=(f_plot["mean_paired_diff"] - f_plot["ci_95_low"]).tolist(),
                    thickness=2,
                    width=5,
                ),
                customdata=f_plot[["ci_95_low", "ci_95_high", "permutation_p_value", "n_students", "n_unique_targets"]].to_numpy(),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Diff (Model - Ref): %{x:+.6f}<br>"
                    "95% CI: [%{customdata[0]:+.6f}, %{customdata[1]:+.6f}]<br>"
                    "Perm p: %{customdata[2]:.4f}<br>"
                    "Students: %{customdata[3]} | Targets: %{customdata[4]}<extra></extra>"
                ),
            )
        )
        fig.add_vline(x=0.0, line_dash="dash", line_color="#0F172A", line_width=1.3)
        fig.update_layout(
            title=f"{label_txt} (Negative = First Model Lower Loss)",
            xaxis_title="Paired Difference: Loss(Candidate) − Loss(Comparator)",
            template="plotly_white",
            height=max(360, len(f_plot) * 34),
            margin=dict(l=20, r=20, t=50, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Complete Paired Permutation & Holm-Bonferroni Table")
    t_show = tests_df.copy()
    if sel_fam != "ALL":
        t_show = t_show[t_show["family"] == sel_fam]
    t_fmt = pd.DataFrame(
        [
            {
                "Family": r["family"],
                "Comparison": r["comparison_label"],
                "Students": int(r["n_students"]),
                "Unique Targets": int(r["n_unique_targets"]),
                "Runs": int(r["n_runs"]),
                "Mean Diff (E - Ref)": f"{r['mean_paired_diff']:+.6f}",
                "95% CI": f"[{r['ci_95_low']:+.6f}, {r['ci_95_high']:+.6f}]",
                "Rel Reduction": f"{r['relative_loss_reduction'] * 100:+.2f}%",
                "Raw Perm p": f"{r['permutation_p_value']:.4f}",
                "Holm Adj p": f"{r['p_value_holm']:.4f}",
            }
            for _, r in t_show.iterrows()
        ]
    )
    st.dataframe(t_fmt, use_container_width=True, hide_index=True)

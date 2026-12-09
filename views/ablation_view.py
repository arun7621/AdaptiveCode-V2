from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from services.research_loader import get_benchmark_csv, get_benchmark_json
from views.ui_components import render_disclosure_box, render_empty_state, render_kpi_card, render_page_header


def render_ablation_view(student: dict | None = None) -> None:
    render_page_header(
        "Model E Explanatory Ablation Studies",
        "Isolating the contributions of blending weight w, population priors, assignment-group vs. global priors, guess/slip inversion, prior strength kappa, and diagnostic length N.",
        badge_text="Explanatory Ablation Analysis",
    )

    ab_df = get_benchmark_csv("ablation_results.csv")
    proto = get_benchmark_json("frozen_protocol.json")

    if ab_df is None or ab_df.empty:
        render_empty_state(
            "Ablation Results Not Found",
            "Expected `results/v2/final_benchmark/ablation_results.csv` was not found.",
        )
        return

    render_disclosure_box(
        "Explanatory Analysis Only — No Test-Driven Retuning",
        "All rows below are post-hoc explanatory evaluations (`explanatory_only = True`). Frozen hyperparameters (`kappa` and `w`) "
        "were selected strictly on source validation splits prior to final test evaluation and are NOT altered from ablation results.",
    )

    coh_pick = st.radio(
        "Select Evaluation Cohort (`N = 3`, Immediate Post-Diagnostic):",
        options=["F19", "S19"],
        format_func=lambda c: "Fall 2019 Confirmatory Held-Out (n=76)" if c == "F19" else "Spring 2019 Held-Out (n=60 eligible)",
        horizontal=True,
        key="ab_cohort_pick",
    )

    if proto:
        sel_dev = proto.get("selected_source_dev_configurations", {}).get(coh_pick, {})
        if sel_dev:
            k1, k2, k3 = st.columns(3)
            with k1:
                render_kpi_card("Validation-Selected kappa_E", str(sel_dev.get("model_e_kappa", "—")), f"Selected on {coh_pick} source val")
            with k2:
                render_kpi_card("Validation-Selected w_E", str(sel_dev.get("model_e_weight", "—")), "0.0 = sequential BKT; 1.0 = pure emission")
            with k3:
                render_kpi_card("Validation-Selected kappa_D", str(sel_dev.get("model_d_kappa", "—")), "Model D raw count shrinkage")

    sub = ab_df[ab_df["cohort"] == coh_pick].copy()

    c1, c2 = st.columns(2)
    with c1:
        w_df = sub[sub["ablation_group"] == "weight_sweep"].sort_values("weight")
        fig_w = px.line(
            w_df,
            x="weight",
            y="log_loss",
            markers=True,
            title="Blending Weight Sweep (w = 0 → 1)",
            labels={"weight": "Blending Weight w", "log_loss": "Held-Out Test Log Loss"},
        )
        fig_w.update_layout(template="plotly_white", height=350)
        st.plotly_chart(fig_w, use_container_width=True)

    with c2:
        comp_df = sub[sub["ablation_group"] == "component_ablation"].copy()
        short_lbls = {
            "Full Model E (Group prior + Guess/Slip inversion + Selected w)": "Full Model E",
            "Shared Global Correctness Prior (mu_q_global instead of group)": "Global Prior",
            "Uninformative Uniform Prior (mu_q=0.50)": "Uniform 0.50 Prior",
            "No Guess/Slip Inversion (raw smoothed correctness q blended)": "No G/S Inversion",
        }
        comp_df["Short Variant"] = comp_df["variant_name"].map(lambda s: short_lbls.get(s, s))
        fig_c = px.bar(
            comp_df,
            x="Short Variant",
            y="log_loss",
            color="Short Variant",
            text_auto=".4f",
            title="Component Ablations (N=3 Imm)",
            labels={"log_loss": "Held-Out Test Log Loss", "Short Variant": "Ablation Variant"},
        )
        vals = comp_df["log_loss"].to_numpy(dtype=float)
        fig_c.update_layout(
            yaxis_range=[max(0.0, float(vals.min()) - 0.008), float(vals.max()) + 0.006],
            template="plotly_white",
            showlegend=False,
            height=350,
        )
        st.plotly_chart(fig_c, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        k_df = sub[sub["ablation_group"] == "kappa_sweep"].sort_values("kappa")
        fig_k = px.line(
            k_df,
            x="kappa",
            y="log_loss",
            markers=True,
            title="Prior Strength (kappa) Sweep",
            labels={"kappa": "Pseudocount Strength kappa", "log_loss": "Held-Out Test Log Loss"},
        )
        fig_k.update_layout(template="plotly_white", height=350)
        st.plotly_chart(fig_k, use_container_width=True)

    with c4:
        dl_df = sub[sub["ablation_group"] == "diagnostic_length_sweep"].copy()
        dl_df["Family"] = dl_df["weight"].apply(lambda w: "Model E (Selected w)" if float(w) > 0 else "Model B (w=0.0)")
        fig_dl = px.line(
            dl_df,
            x="diagnostic_length",
            y="log_loss",
            color="Family",
            markers=True,
            title="Diagnostic Length N=1..4",
            labels={"diagnostic_length": "Diagnostic Length N", "log_loss": "Held-Out Test Log Loss"},
        )
        fig_dl.update_xaxes(dtick=1)
        fig_dl.update_layout(
            template="plotly_white",
            height=350,
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, title=None),
        )
        st.plotly_chart(fig_dl, use_container_width=True)

    st.subheader("Full Explanatory Ablation Table")
    st.dataframe(
        sub[["ablation_group", "variant_name", "diagnostic_length", "kappa", "weight", "prior_mode", "guess_slip_inversion", "roc_auc", "log_loss", "brier_score", "ece"]],
        use_container_width=True,
        hide_index=True,
    )

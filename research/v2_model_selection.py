from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from models.bkt import BKTParams, DEFAULT_P_G, DEFAULT_P_L0, DEFAULT_P_S, DEFAULT_P_T
from models.enhanced_diagnostic import (
    CANDIDATE_KAPPAS,
    CANDIDATE_WEIGHTS,
    DEFAULT_EPSILON,
    DEFAULT_MIN_GROUP_SEQUENCES,
    MODEL_D_CAVEAT,
    MODEL_E_CAVEAT,
    V2_MODEL_LABELS,
    estimate_population_priors,
    evaluate_models_a_to_e_on_split,
    extract_grouped_sequences,
)
from research.evaluate import fit_bkt_parameters, split_students_train_val_test

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
S19_FIRST_PATH = PROCESSED_DIR / "codeworkout_s19_first_attempts.csv"
F19_FIRST_PATH = PROCESSED_DIR / "codeworkout_f19_first_attempts.csv"
DEV_RESULTS_DIR = PROJECT_ROOT / "results" / "v2" / "development"

DIAGNOSTIC_LENGTHS: tuple[int, ...] = (1, 2, 3, 4)
COMMON_EVAL_START: int = max(DIAGNOSTIC_LENGTHS)
DEV_SEED: int = 42
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15


def run_cohort_source_development(
    df: pd.DataFrame,
    cohort: str,
    seed: int = DEV_SEED,
    diagnostic_lengths: Sequence[int] = DIAGNOSTIC_LENGTHS,
    kappas: Sequence[float] = CANDIDATE_KAPPAS,
    weights: Sequence[float] = CANDIDATE_WEIGHTS,
    min_group_sequences: int = DEFAULT_MIN_GROUP_SEQUENCES,
) -> dict[str, Any]:
    """
    Run source-only development validation for a single cohort:
      - Splits strictly by student_id into 70% train / 15% validation / 15% sealed test.
      - Held-out test students are discarded and NEVER inspected or used here.
      - Fits shared BKT parameters and assignment-group priors on train_df ONLY.
      - Evaluates Models B, C, D (kappa grid), and E (kappa x weight grid) on val_df
        under both common-horizon (eval_start=max(N)) and immediate post-diagnostic (eval_start=N).
      - Selects hyperparameters exclusively by lowest validation log_loss.
    """
    train_df, val_df, sealed_test_df = split_students_train_val_test(
        df, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, seed=seed
    )
    train_students = set(train_df["student_id"].unique())
    val_students = set(val_df["student_id"].unique())
    test_students = set(sealed_test_df["student_id"].unique())
    assert train_students.isdisjoint(val_students)
    assert train_students.isdisjoint(test_students)
    assert val_students.isdisjoint(test_students)
    # Explicitly discard sealed test split during development
    del sealed_test_df

    default_params = BKTParams(
        p_l0=DEFAULT_P_L0,
        p_t=DEFAULT_P_T,
        p_g=DEFAULT_P_G,
        p_s=DEFAULT_P_S,
    )
    fitted_params, fit_info = fit_bkt_parameters(train_df, val_df=val_df, initial_params=default_params)
    priors = estimate_population_priors(
        train_df, bkt_params=fitted_params, min_group_sequences=min_group_sequences
    )

    prior_rows = [
        {
            "cohort": cohort,
            "skill": sk,
            "train_sequences": priors.group_sequence_counts[sk],
            "min_group_sequences": priors.min_group_sequences,
            "mu_mastery_prior": priors.group_mastery_priors[sk],
            "mu_q_correctness_prior": priors.group_correctness_priors[sk],
            "global_mu_fallback": priors.global_mastery_prior,
            "global_mu_q_fallback": priors.global_correctness_prior,
            "used_global_fallback": priors.group_fallback_flags[sk],
        }
        for sk in sorted(priors.group_mastery_priors.keys())
    ]

    val_metric_rows: list[dict[str, Any]] = []
    cached_val_seqs = extract_grouped_sequences(val_df)
    horizon_modes = [
        ("common_horizon", max(int(n) for n in diagnostic_lengths)),
        ("immediate_post_diag", None),
    ]

    for h_mode, fixed_start in horizon_modes:
        for n_diag in diagnostic_lengths:
            eval_start = fixed_start if fixed_start is not None else int(n_diag)

            # Evaluate baselines B and C (plus A for completeness) once per (h_mode, n_diag)
            base_res = evaluate_models_a_to_e_on_split(
                val_df,
                params=fitted_params,
                priors=priors,
                diagnostic_length=int(n_diag),
                eval_start_index=eval_start,
                kappa_d=float(kappas[0]),
                kappa_e=float(kappas[0]),
                weight_e=0.0,
                pregrouped_sequences=cached_val_seqs,
                return_trajectories=False,
            )
            for m_key in ("model_a", "model_b", "model_c"):
                m_metrics = base_res["metrics_by_model"][m_key]
                val_metric_rows.append(
                    {
                        "cohort": cohort,
                        "seed": int(seed),
                        "horizon_mode": h_mode,
                        "diagnostic_length": int(n_diag),
                        "eval_start_index": int(eval_start),
                        "model_key": m_key,
                        "model_name": V2_MODEL_LABELS[m_key],
                        "kappa": None,
                        "weight": None,
                        "evaluated_sequences": base_res["evaluated_sequences"],
                        "skipped_sequences": base_res["skipped_short_sequences"],
                        "model_e_fallbacks": 0,
                        "prior_fallbacks": base_res["prior_fallback_sequences"],
                        **{k: v for k, v in m_metrics.items() if k not in ("model_key", "model_name")},
                    }
                )

            # Evaluate Model D across candidate kappas
            for kappa in kappas:
                d_res = evaluate_models_a_to_e_on_split(
                    val_df,
                    params=fitted_params,
                    priors=priors,
                    diagnostic_length=int(n_diag),
                    eval_start_index=eval_start,
                    kappa_d=float(kappa),
                    kappa_e=float(kappa),
                    weight_e=0.0,
                    pregrouped_sequences=cached_val_seqs,
                    return_trajectories=False,
                )
                d_metrics = d_res["metrics_by_model"]["model_d"]
                val_metric_rows.append(
                    {
                        "cohort": cohort,
                        "seed": int(seed),
                        "horizon_mode": h_mode,
                        "diagnostic_length": int(n_diag),
                        "eval_start_index": int(eval_start),
                        "model_key": "model_d",
                        "model_name": V2_MODEL_LABELS["model_d"],
                        "kappa": float(kappa),
                        "weight": None,
                        "evaluated_sequences": d_res["evaluated_sequences"],
                        "skipped_sequences": d_res["skipped_short_sequences"],
                        "model_e_fallbacks": 0,
                        "prior_fallbacks": d_res["prior_fallback_sequences"],
                        **{k: v for k, v in d_metrics.items() if k not in ("model_key", "model_name")},
                    }
                )

            # Evaluate Model E across candidate (kappa, weight) grid
            for kappa in kappas:
                for weight in weights:
                    e_res = evaluate_models_a_to_e_on_split(
                        val_df,
                        params=fitted_params,
                        priors=priors,
                        diagnostic_length=int(n_diag),
                        eval_start_index=eval_start,
                        kappa_d=float(kappa),
                        kappa_e=float(kappa),
                        weight_e=float(weight),
                        epsilon=DEFAULT_EPSILON,
                        pregrouped_sequences=cached_val_seqs,
                        return_trajectories=False,
                    )
                    e_metrics = e_res["metrics_by_model"]["model_e"]
                    # Assert w == 0.0 reproduces Model B exactly
                    if float(weight) == 0.0:
                        b_ll = base_res["metrics_by_model"]["model_b"]["log_loss"]
                        assert abs(e_metrics["log_loss"] - b_ll) <= 1e-12
                    val_metric_rows.append(
                        {
                            "cohort": cohort,
                            "seed": int(seed),
                            "horizon_mode": h_mode,
                            "diagnostic_length": int(n_diag),
                            "eval_start_index": int(eval_start),
                            "model_key": "model_e",
                            "model_name": V2_MODEL_LABELS["model_e"],
                            "kappa": float(kappa),
                            "weight": float(weight),
                            "evaluated_sequences": e_res["evaluated_sequences"],
                            "skipped_sequences": e_res["skipped_short_sequences"],
                            "model_e_fallbacks": e_res["model_e_fallback_sequences"],
                            "prior_fallbacks": e_res["prior_fallback_sequences"],
                            **{k: v for k, v in e_metrics.items() if k not in ("model_key", "model_name")},
                        }
                    )

    val_metrics_df = pd.DataFrame(val_metric_rows)

    # Select optimal hyperparameters exclusively on common_horizon validation log_loss (mean across N=1..4)
    common_df = val_metrics_df[val_metrics_df["horizon_mode"] == "common_horizon"]

    d_grid = (
        common_df[common_df["model_key"] == "model_d"]
        .groupby("kappa", as_index=False)[["log_loss", "brier_score", "roc_auc"]]
        .mean()
        .sort_values(["log_loss", "brier_score", "kappa"], ascending=[True, True, True])
    )
    best_d = d_grid.iloc[0]

    e_grid = (
        common_df[common_df["model_key"] == "model_e"]
        .groupby(["kappa", "weight"], as_index=False)[["log_loss", "brier_score", "roc_auc"]]
        .mean()
        .sort_values(["log_loss", "brier_score", "weight", "kappa"], ascending=[True, True, True, True])
    )
    best_e = e_grid.iloc[0]

    # Also record immediate post-diagnostic best for transparency
    imm_df = val_metrics_df[val_metrics_df["horizon_mode"] == "immediate_post_diag"]
    e_imm_grid = (
        imm_df[imm_df["model_key"] == "model_e"]
        .groupby(["kappa", "weight"], as_index=False)[["log_loss", "brier_score", "roc_auc"]]
        .mean()
        .sort_values(["log_loss", "brier_score", "weight", "kappa"], ascending=[True, True, True, True])
    )
    best_e_imm = e_imm_grid.iloc[0]

    selection = {
        "cohort": cohort,
        "seed": int(seed),
        "primary_selection_criterion": "mean validation log_loss across N=1..4 (common_horizon)",
        "train_students": len(train_students),
        "val_students": len(val_students),
        "sealed_test_students_untouched": len(test_students),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "fitted_bkt_params": asdict(fitted_params),
        "parameter_fitting_info": fit_info,
        "model_d_selected": {
            "kappa": float(best_d["kappa"]),
            "val_mean_log_loss": float(best_d["log_loss"]),
            "val_mean_brier_score": float(best_d["brier_score"]),
            "val_mean_roc_auc": float(best_d["roc_auc"]),
        },
        "model_e_selected": {
            "kappa": float(best_e["kappa"]),
            "weight": float(best_e["weight"]),
            "val_mean_log_loss": float(best_e["log_loss"]),
            "val_mean_brier_score": float(best_e["brier_score"]),
            "val_mean_roc_auc": float(best_e["roc_auc"]),
        },
        "model_e_immediate_horizon_best": {
            "kappa": float(best_e_imm["kappa"]),
            "weight": float(best_e_imm["weight"]),
            "val_mean_log_loss": float(best_e_imm["log_loss"]),
            "val_mean_brier_score": float(best_e_imm["brier_score"]),
            "val_mean_roc_auc": float(best_e_imm["roc_auc"]),
        },
    }

    return {
        "prior_rows": prior_rows,
        "val_metrics_df": val_metrics_df,
        "selection": selection,
    }


def _render_development_findings(
    selections: dict[str, dict[str, Any]],
    priors_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> str:
    lines = [
        "# AdaptiveCode V2 — Preliminary Source-Only Validation Findings",
        "",
        "> **Scope & Leakage Safeguard:** All parameters, assignment-group priors, and hyperparameters were estimated and evaluated strictly on source **training (70%)** and **validation (15%)** students. The **15% held-out test split** was sealed and untouched throughout.",
        "",
        "## 1. Training & Validation Configuration",
        "",
        "- **Datasets:** `codeworkout_s19_first_attempts.csv` and `codeworkout_f19_first_attempts.csv` (AssignmentGroup proxy skills, not verified programming concepts).",
        f"- **Split & Seed:** `70%` train / `15%` validation / `15%` sealed test, random seed `{DEV_SEED}`.",
        "- **Diagnostic Lengths:** `N = 1, 2, 3, 4` evaluated under both **common-horizon** (`eval_start = 4`) and **immediate post-diagnostic** (`eval_start = N`).",
        "- **Primary Selection Criterion:** Mean validation **Log Loss** across `N = 1..4` (common horizon).",
        "",
        "## 2. Fitted Shared BKT Parameters & Fallbacks",
        "",
        "| Cohort | Train Students | Val Students | Sealed Test (Untouched) | P(L0) | P(T) | P(G) | P(S) | Source | Fallback |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |",
    ]
    for cohort, sel in selections.items():
        p = sel["fitted_bkt_params"]
        fi = sel["parameter_fitting_info"]
        lines.append(
            f"| `{cohort}` | {sel['train_students']} | {sel['val_students']} | {sel['sealed_test_students_untouched']} | "
            f"{p['p_l0']:.4f} | {p['p_t']:.4f} | {p['p_g']:.4f} | {p['p_s']:.4f} | "
            f"{fi['selected_params_source']} | {fi['fallback_triggered']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Source-Training Assignment-Group Priors",
            "",
            "| Cohort | Assignment Proxy Group | Train Sequences | Mastery Prior (mu) | Correctness Prior (mu_q) | Global Fallback |",
            "| :--- | :--- | ---: | ---: | ---: | :---: |",
        ]
    )
    for _, pr in priors_df.iterrows():
        lines.append(
            f"| `{pr['cohort']}` | `{pr['skill']}` | {int(pr['train_sequences'])} | "
            f"{pr['mu_mastery_prior']:.4f} | {pr['mu_q_correctness_prior']:.4f} | {pr['used_global_fallback']} |"
        )

    lines.extend(["", "## 4. Selected Hyperparameters (Validation Log Loss)", ""])
    for cohort, sel in selections.items():
        md = sel["model_d_selected"]
        me = sel["model_e_selected"]
        me_imm = sel["model_e_immediate_horizon_best"]
        lines.append(
            f"- **{cohort} Model D:** `kappa = {md['kappa']}` → Val Mean Log Loss `{md['val_mean_log_loss']:.4f}`, Brier `{md['val_mean_brier_score']:.4f}`, ROC-AUC `{md['val_mean_roc_auc']:.4f}`"
        )
        lines.append(
            f"- **{cohort} Model E (Common Horizon):** `kappa = {me['kappa']}`, `w = {me['weight']}` → Val Mean Log Loss `{me['val_mean_log_loss']:.4f}`, Brier `{me['val_mean_brier_score']:.4f}`, ROC-AUC `{me['val_mean_roc_auc']:.4f}`"
        )
        lines.append(
            f"- **{cohort} Model E (Immediate Post-Diag):** `kappa = {me_imm['kappa']}`, `w = {me_imm['weight']}` → Val Mean Log Loss `{me_imm['val_mean_log_loss']:.4f}`, Brier `{me_imm['val_mean_brier_score']:.4f}`, ROC-AUC `{me_imm['val_mean_roc_auc']:.4f}`"
        )

    lines.extend(
        [
            "",
            "## 5. Validation Comparison Against Model B Baseline (N = 3)",
            "",
            "| Cohort | Horizon Mode | Model | Config | Val ROC-AUC | Val Brier | Val Log Loss |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
        ]
    )
    for cohort, sel in selections.items():
        kd = sel["model_d_selected"]["kappa"]
        ke = sel["model_e_selected"]["kappa"]
        we = sel["model_e_selected"]["weight"]
        for h_mode in ("common_horizon", "immediate_post_diag"):
            sub = val_df[(val_df["cohort"] == cohort) & (val_df["horizon_mode"] == h_mode) & (val_df["diagnostic_length"] == 3)]
            picks = [
                sub[sub["model_key"] == "model_b"].iloc[0],
                sub[sub["model_key"] == "model_c"].iloc[0],
                sub[(sub["model_key"] == "model_d") & (sub["kappa"] == kd)].iloc[0],
                sub[(sub["model_key"] == "model_e") & (sub["kappa"] == ke) & (sub["weight"] == we)].iloc[0],
                sub[(sub["model_key"] == "model_e") & (sub["kappa"] == ke) & (sub["weight"] == 1.0)].iloc[0],
            ]
            cfg_labels = ["BKT sequential", "Laplace (c+1)/(n+2)", f"kappa={kd}", f"kappa={ke}, w={we}", f"kappa={ke}, w=1.0 (ablation)"]
            for row, cfg_lbl in zip(picks, cfg_labels):
                lines.append(
                    f"| `{cohort}` | `{h_mode}` | {row['model_key'].upper()} | {cfg_lbl} | "
                    f"{row['roc_auc']:.4f} | {row['brier_score']:.4f} | {row['log_loss']:.4f} |"
                )

    lines.extend(
        [
            "",
            "## 6. Ablation Summary & Caveats",
            "",
            f"- {MODEL_D_CAVEAT}",
            f"- {MODEL_E_CAVEAT}",
            "- Compare `Model E (w=0.0)` (= Model B exact), `Model E (w=1.0)` (pure emission-inverted diagnostic estimate), and `Model D` (raw count shrinkage without emission inversion) in `validation_metrics.csv` to inspect whether blending or emission inversion improves validation log loss over sequential BKT (`Model B`).",
            "- Held-out test benchmarks are intentionally deferred until PFA, DKT, and SAKT baselines are finalized.",
            "",
        ]
    )
    return "\n".join(lines)


def run_preliminary_development_validation(
    s19_path: str | Path = S19_FIRST_PATH,
    f19_path: str | Path = F19_FIRST_PATH,
    out_dir: str | Path = DEV_RESULTS_DIR,
) -> dict[str, Any]:
    """Run preliminary validation on S19 and F19 source train/validation splits only."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    s19_df = pd.read_csv(s19_path)
    f19_df = pd.read_csv(f19_path)

    res_s19 = run_cohort_source_development(s19_df, cohort="S19")
    res_f19 = run_cohort_source_development(f19_df, cohort="F19")

    priors_df = pd.DataFrame(res_s19["prior_rows"] + res_f19["prior_rows"])
    val_metrics_df = pd.concat([res_s19["val_metrics_df"], res_f19["val_metrics_df"]], ignore_index=True)
    selections = {"S19": res_s19["selection"], "F19": res_f19["selection"]}

    hyperparam_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Selected strictly on source training and validation splits; held-out test splits untouched.",
        "cohorts": selections,
    }

    priors_df.to_csv(out_path / "population_priors.csv", index=False)
    val_metrics_df.to_csv(out_path / "validation_metrics.csv", index=False)
    (out_path / "selected_hyperparameters.json").write_text(
        json.dumps(hyperparam_payload, indent=2), encoding="utf-8"
    )
    (out_path / "development_findings.md").write_text(
        _render_development_findings(selections, priors_df, val_metrics_df),
        encoding="utf-8",
    )

    return {
        "out_dir": str(out_path),
        "priors_df": priors_df,
        "val_metrics_df": val_metrics_df,
        "selections": selections,
    }


if __name__ == "__main__":
    dev_res = run_preliminary_development_validation()
    print(f"Preliminary V2 development validation saved to: {dev_res['out_dir']}")

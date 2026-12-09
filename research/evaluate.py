from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from models.bkt import (
    BKTModel,
    BKTParams,
    DEFAULT_P_G,
    DEFAULT_P_L0,
    DEFAULT_P_S,
    DEFAULT_P_T,
    MODEL_LABELS,
)
from models.diagnostic import laplace_diagnostic_mastery
from research.metrics import compute_classification_metrics

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def split_students_train_val_test(
    df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset strictly by student_id into train, validation, and test sets
    to prevent student-level data leakage.
    """
    if not (0.0 < train_ratio < 1.0) or not (0.0 <= val_ratio < 1.0) or (train_ratio + val_ratio >= 1.0):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.0.")

    students = sorted(df["student_id"].unique().tolist())
    if len(students) < 3:
        raise ValueError(f"At least 3 distinct students are required for train/val/test split; found {len(students)}.")

    rng = np.random.default_rng(seed)
    shuffled = list(students)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_ids = set(shuffled[:n_train])
    val_ids = set(shuffled[n_train : n_train + n_val])
    test_ids = set(shuffled[n_train + n_val :])

    train_df = df[df["student_id"].isin(train_ids)].copy()
    val_df = df[df["student_id"].isin(val_ids)].copy()
    test_df = df[df["student_id"].isin(test_ids)].copy()
    return train_df, val_df, test_df


def _extract_skill_sequences(df: pd.DataFrame) -> list[list[int]]:
    """Group chronologically sorted DataFrame into per-(student_id, skill) binary outcome sequences."""
    sequences: list[list[int]] = []
    for (_, _), grp in df.groupby(["student_id", "skill"], sort=False):
        seq = grp.sort_values("sequence_index", kind="mergesort")["correct"].astype(int).tolist()
        if seq:
            sequences.append(seq)
    return sequences


def fit_bkt_parameters(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    initial_params: BKTParams | None = None,
) -> tuple[BKTParams, dict[str, Any]]:
    """
    Fit global BKT parameters (P(L0), P(T), P(G), P(S)) via SciPy L-BFGS-B
    by minimizing binary log-loss on training sequences ONLY.
    Validation set is used strictly to compare fitted vs default generalization.
    """
    init = initial_params if initial_params is not None else BKTParams()
    train_seqs = _extract_skill_sequences(train_df)
    if not train_seqs:
        raise ValueError("Training split contains no sequences for parameter fitting.")

    def _sequence_nll(theta: np.ndarray, seqs: list[list[int]]) -> float:
        p_l0, p_t, p_g, p_s = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
        one_minus_s = 1.0 - p_s
        one_minus_g = 1.0 - p_g
        total_loss = 0.0
        count = 0
        for seq in seqs:
            p_l = p_l0
            for obs in seq:
                p_corr = p_l * one_minus_s + (1.0 - p_l) * p_g
                prob = 1e-12 if p_corr < 1e-12 else (1.0 - 1e-12 if p_corr > 1.0 - 1e-12 else p_corr)
                if obs:
                    total_loss -= np.log(prob)
                    num = p_l * one_minus_s
                    denom = num + (1.0 - p_l) * p_g
                else:
                    total_loss -= np.log(1.0 - prob)
                    num = p_l * p_s
                    denom = num + (1.0 - p_l) * one_minus_g
                post = (num / denom) if denom > 1e-12 else p_l
                if post < 0.0:
                    post = 0.0
                elif post > 1.0:
                    post = 1.0
                p_l = post + (1.0 - post) * p_t
                count += 1
        return float(total_loss / max(count, 1))

    x0 = np.array([init.p_l0, init.p_t, init.p_g, init.p_s], dtype=float)
    # Bounds keep parameters valid and prevent guess/slip label-flipping degeneracy
    bounds = [(0.02, 0.90), (0.01, 0.70), (0.01, 0.45), (0.01, 0.45)]
    train_loss_default = _sequence_nll(x0, train_seqs)

    try:
        res = minimize(
            _sequence_nll,
            x0=x0,
            args=(train_seqs,),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 120},
        )
    except Exception as exc:
        return init, {
            "optimizer_success": False,
            "optimizer_message": str(exc),
            "fallback_triggered": True,
            "fallback_reason": f"Optimizer raised exception: {exc}",
            "train_log_loss_default": float(train_loss_default),
            "selected_params_source": "safe_fallback_default_params",
        }

    if not res.success or not np.all(np.isfinite(res.x)):
        return init, {
            "optimizer_success": bool(res.success),
            "optimizer_message": str(res.message),
            "fallback_triggered": True,
            "fallback_reason": f"Optimizer did not converge or produced non-finite values: {res.message}",
            "train_log_loss_default": float(train_loss_default),
            "selected_params_source": "safe_fallback_default_params",
        }

    try:
        fitted = BKTParams(
            p_l0=float(res.x[0]),
            p_t=float(res.x[1]),
            p_g=float(res.x[2]),
            p_s=float(res.x[3]),
        )
    except ValueError as exc:
        return init, {
            "optimizer_success": False,
            "optimizer_message": str(exc),
            "fallback_triggered": True,
            "fallback_reason": f"Optimized parameters failed validation: {exc}",
            "train_log_loss_default": float(train_loss_default),
            "selected_params_source": "safe_fallback_default_params",
        }

    train_loss_fitted = float(res.fun)
    info: dict[str, Any] = {
        "optimizer_success": bool(res.success),
        "optimizer_message": str(res.message),
        "fallback_triggered": False,
        "fallback_reason": None,
        "train_log_loss_default": float(train_loss_default),
        "train_log_loss_fitted": float(train_loss_fitted),
        "selected_params_source": "fitted_on_train",
    }

    if val_df is not None and not val_df.empty:
        val_seqs = _extract_skill_sequences(val_df)
        val_loss_default = _sequence_nll(x0, val_seqs)
        val_loss_fitted = _sequence_nll(res.x, val_seqs)
        info["val_log_loss_default"] = float(val_loss_default)
        info["val_log_loss_fitted"] = float(val_loss_fitted)
        if val_loss_default <= val_loss_fitted:
            info["fallback_triggered"] = True
            info["fallback_reason"] = "Fitted parameters did not improve validation log-loss over defaults."
            info["selected_params_source"] = "default_validated_better"
            return init, info

    return fitted, info


def evaluate_models_on_split(
    test_df: pd.DataFrame,
    params: BKTParams,
    diagnostic_length: int = 3,
    eval_start_index: int | None = None,
) -> dict[str, Any]:
    """
    Evaluate Models A, B, and C on identical held-out interactions from test_df.
    For each (student_id, skill) sequence with length > eval_start (defaults to diagnostic_length):
      - First `diagnostic_length` responses form the diagnostic history.
      - Any intermediate responses [diagnostic_length : eval_start] are processed as
        unscored practice warmup so comparisons across different diagnostic lengths
        can share the exact same evaluation population and held-out target interactions.
      - Responses [eval_start :] form the held-out evaluation sequence.
      - Models B and C receive the exact same diagnostic history; Model C does NOT
        re-process diagnostic responses after initialization.
      - Predictions are computed strictly BEFORE observing each held-out answer.
    """
    if diagnostic_length < 1:
        raise ValueError("diagnostic_length must be >= 1.")
    eval_start = diagnostic_length if eval_start_index is None else int(eval_start_index)
    if eval_start < diagnostic_length:
        raise ValueError("eval_start_index cannot be smaller than diagnostic_length.")

    bkt = BKTModel(params)

    preds: dict[str, list[float]] = {"model_a": [], "model_b": [], "model_c": []}
    trues: list[int] = []
    trajectories: list[dict[str, Any]] = []
    evaluated_sequences = 0
    skipped_short_sequences = 0

    for (student_id, skill), grp in test_df.groupby(["student_id", "skill"], sort=False):
        seq_df = grp.sort_values("sequence_index", kind="mergesort")
        obs_list = seq_df["correct"].astype(int).tolist()
        if len(obs_list) <= eval_start:
            skipped_short_sequences += 1
            continue

        evaluated_sequences += 1
        diag_obs = obs_list[:diagnostic_length]
        warmup_obs = obs_list[diagnostic_length:eval_start]
        prac_obs = obs_list[eval_start:]

        # Model A: starts from P(L0), skips diagnostic, updates on intermediate practice warmup
        p_a = params.p_l0
        for w_obs in warmup_obs:
            p_a = bkt.step(p_a, w_obs).mastery_after

        # Model B: starts from P(L0), updates via BKT on diagnostic + intermediate practice warmup
        p_b = params.p_l0
        for d_obs in diag_obs:
            p_b = bkt.step(p_b, d_obs).mastery_after
        for w_obs in warmup_obs:
            p_b = bkt.step(p_b, w_obs).mastery_after

        # Model C: Laplace initialization from diagnostic (does NOT re-run BKT on diagnostic),
        # then updates via BKT on intermediate practice warmup
        p_c = laplace_diagnostic_mastery(sum(diag_obs), len(diag_obs))
        for w_obs in warmup_obs:
            p_c = bkt.step(p_c, w_obs).mastery_after

        for step_idx, actual in enumerate(prac_obs, start=1):
            step_a = bkt.step(p_a, actual)
            step_b = bkt.step(p_b, actual)
            step_c = bkt.step(p_c, actual)

            preds["model_a"].append(step_a.predicted_correct)
            preds["model_b"].append(step_b.predicted_correct)
            preds["model_c"].append(step_c.predicted_correct)
            trues.append(actual)

            trajectories.append(
                {
                    "student_id": student_id,
                    "skill": skill,
                    "practice_step": step_idx,
                    "actual": actual,
                    "model_a_mastery": step_a.mastery_after,
                    "model_b_mastery": step_b.mastery_after,
                    "model_c_mastery": step_c.mastery_after,
                    "model_a_pred": step_a.predicted_correct,
                    "model_b_pred": step_b.predicted_correct,
                    "model_c_pred": step_c.predicted_correct,
                }
            )

            p_a = step_a.mastery_after
            p_b = step_b.mastery_after
            p_c = step_c.mastery_after

    metrics_by_model = {
        m: {
            "model_key": m,
            "model_name": MODEL_LABELS[m],
            **compute_classification_metrics(trues, preds[m]),
        }
        for m in ("model_a", "model_b", "model_c")
    }

    return {
        "diagnostic_length": diagnostic_length,
        "eval_start_index": eval_start,
        "evaluated_sequences": evaluated_sequences,
        "skipped_short_sequences": skipped_short_sequences,
        "held_out_interactions": len(trues),
        "metrics_by_model": metrics_by_model,
        "predictions_df": pd.DataFrame(trajectories),
    }


def run_research_experiment(
    clean_df: pd.DataFrame,
    diagnostic_lengths: Sequence[int] = (1, 2, 3, 4),
    fit_parameters: bool = True,
    seed: int = 42,
    is_synthetic_demo: bool = False,
    dataset_label: str = "Uploaded Dataset",
    save_results: bool = True,
    consistent_eval_horizon: bool = True,
    include_candidate_models: bool = False,
) -> dict[str, Any]:
    """
    Execute the leak-free research pipeline:
    1. Split students into train / val / test.
    2. Fit or validate BKT parameters on train + val only (with safe fallback).
    3. Optionally estimate Model D/E priors on train and select hyperparameters on val only.
    4. Evaluate Models A–C (or A–E) across requested diagnostic lengths on test set.
       When consistent_eval_horizon=True, all diagnostic lengths evaluate on the
       exact same held-out target population and target interactions [max_N :].
    5. Persist experimental configuration and results in results/.
    """
    if not diagnostic_lengths:
        raise ValueError("diagnostic_lengths cannot be empty.")

    train_df, val_df, test_df = split_students_train_val_test(clean_df, seed=seed)

    default_params = BKTParams(
        p_l0=DEFAULT_P_L0,
        p_t=DEFAULT_P_T,
        p_g=DEFAULT_P_G,
        p_s=DEFAULT_P_S,
    )

    if fit_parameters:
        used_params, fit_info = fit_bkt_parameters(train_df, val_df=val_df, initial_params=default_params)
    else:
        used_params = default_params
        fit_info = {
            "fallback_triggered": False,
            "selected_params_source": "default_demonstration_params",
        }

    eval_start = max(int(n) for n in diagnostic_lengths) if consistent_eval_horizon else None

    candidate_meta: dict[str, Any] | None = None
    priors = None
    sel_kd = 4.0
    sel_ke = 4.0
    sel_we = 0.5
    if include_candidate_models:
        from models.enhanced_diagnostic import (
            CANDIDATE_KAPPAS,
            CANDIDATE_WEIGHTS,
            estimate_population_priors,
            evaluate_models_a_to_e_on_split,
        )

        priors = estimate_population_priors(train_df, bkt_params=used_params)
        val_n = int(diagnostic_lengths[len(diagnostic_lengths) // 2])
        best_d = (float("inf"), 4.0)
        for kd in CANDIDATE_KAPPAS:
            vd = evaluate_models_a_to_e_on_split(
                val_df, params=used_params, priors=priors, diagnostic_length=val_n, kappa_d=kd, kappa_e=kd, weight_e=0.0
            )
            ll = vd["metrics_by_model"]["model_d"]["log_loss"]
            if ll is not None and ll < best_d[0]:
                best_d = (ll, kd)
        sel_kd = best_d[1]

        best_e = (float("inf"), 4.0, 0.0)
        for ke in CANDIDATE_KAPPAS:
            for we in CANDIDATE_WEIGHTS:
                ve = evaluate_models_a_to_e_on_split(
                    val_df, params=used_params, priors=priors, diagnostic_length=val_n, kappa_d=sel_kd, kappa_e=ke, weight_e=we
                )
                ll = ve["metrics_by_model"]["model_e"]["log_loss"]
                if ll is not None and ll < best_e[0]:
                    best_e = (ll, ke, we)
        sel_ke, sel_we = best_e[1], best_e[2]
        candidate_meta = {
            "selected_kappa_d": sel_kd,
            "selected_kappa_e": sel_ke,
            "selected_weight_e": sel_we,
            "selection_criterion": f"validation_log_loss_at_N_{val_n}",
        }

    results_by_n: dict[int, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    model_keys = ("model_a", "model_b", "model_c", "model_d", "model_e") if include_candidate_models else ("model_a", "model_b", "model_c")

    for n_diag in diagnostic_lengths:
        if include_candidate_models and priors is not None:
            eval_res = evaluate_models_a_to_e_on_split(
                test_df,
                params=used_params,
                priors=priors,
                diagnostic_length=int(n_diag),
                eval_start_index=eval_start,
                kappa_d=sel_kd,
                kappa_e=sel_ke,
                weight_e=sel_we,
            )
        else:
            eval_res = evaluate_models_on_split(
                test_df,
                params=used_params,
                diagnostic_length=int(n_diag),
                eval_start_index=eval_start,
            )
        results_by_n[int(n_diag)] = eval_res
        for m in model_keys:
            row = dict(eval_res["metrics_by_model"][m])
            row["diagnostic_length"] = int(n_diag)
            row["eval_start_index"] = eval_res["eval_start_index"]
            row["evaluated_sequences"] = eval_res["evaluated_sequences"]
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    experiment_record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_label": dataset_label,
        "is_synthetic_demo": bool(is_synthetic_demo),
        "consistent_eval_horizon": bool(consistent_eval_horizon),
        "include_candidate_models": bool(include_candidate_models),
        "candidate_hyperparameters": candidate_meta,
        "eval_start_index": eval_start,
        "seed": int(seed),
        "split_counts": {
            "train_students": int(train_df["student_id"].nunique()),
            "val_students": int(val_df["student_id"].nunique()),
            "test_students": int(test_df["student_id"].nunique()),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
        },
        "bkt_parameters": asdict(used_params),
        "parameter_fitting": fit_info,
        "diagnostic_lengths": [int(n) for n in diagnostic_lengths],
        "summary_metrics": summary_rows,
    }

    saved_json_path: Path | None = None
    saved_csv_path: Path | None = None
    if save_results:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        saved_json_path = RESULTS_DIR / f"experiment_{stamp}.json"
        saved_csv_path = RESULTS_DIR / f"experiment_{stamp}_summary.csv"
        saved_json_path.write_text(json.dumps(experiment_record, indent=2), encoding="utf-8")
        summary_df.to_csv(saved_csv_path, index=False)

    return {
        "config": experiment_record,
        "summary_df": summary_df,
        "results_by_n": results_by_n,
        "saved_json_path": str(saved_json_path) if saved_json_path else None,
        "saved_csv_path": str(saved_csv_path) if saved_csv_path else None,
    }

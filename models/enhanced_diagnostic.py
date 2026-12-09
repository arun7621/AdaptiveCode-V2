from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from models.bkt import (
    BKTModel,
    BKTParams,
    MODEL_LABELS,
    clamp_probability,
    validate_probability,
)
from models.diagnostic import laplace_diagnostic_mastery
from research.metrics import compute_classification_metrics

DEFAULT_EPSILON = 1e-6
CANDIDATE_KAPPAS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0)
CANDIDATE_WEIGHTS: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)
DEFAULT_MIN_GROUP_SEQUENCES = 20

V2_MODEL_LABELS = {
    **MODEL_LABELS,
    "model_d": "Model D: Population-Informed Diagnostic BKT (Candidate)",
    "model_e": "Model E: Reliability-Weighted Diagnostic BKT (Candidate)",
}

MODEL_D_CAVEAT = (
    "Model D Note: p_D = (c + kappa * mu) / (n + kappa) is a population-shrinkage heuristic, "
    "not an exact posterior of the BKT hidden-state model, because raw correctness counts and "
    "latent mastery are distinct quantities."
)

MODEL_E_CAVEAT = (
    "Model E Note: This is a candidate reliability-adjusted blending heuristic. Its two components "
    "(p_B and p_diag) share the same diagnostic observations and are not independent evidence; "
    "emission inversion also assumes approximately stationary mastery within the diagnostic window, "
    "and improved predictive performance is not guaranteed."
)


@dataclass(frozen=True)
class PopulationPriors:
    """Source-training-derived assignment-group priors with global fallbacks."""

    global_mastery_prior: float
    global_correctness_prior: float
    group_mastery_priors: dict[str, float]
    group_correctness_priors: dict[str, float]
    group_sequence_counts: dict[str, int]
    group_fallback_flags: dict[str, bool]
    min_group_sequences: int = DEFAULT_MIN_GROUP_SEQUENCES

    def get_mastery_prior(self, skill: str) -> tuple[float, bool]:
        """Return (mu, used_global_fallback) for a skill/assignment group."""
        if skill not in self.group_mastery_priors or self.group_fallback_flags.get(skill, True):
            return self.global_mastery_prior, True
        return self.group_mastery_priors[skill], False

    def get_correctness_prior(self, skill: str) -> tuple[float, bool]:
        """Return (mu_q, used_global_fallback) for a skill/assignment group."""
        if skill not in self.group_correctness_priors or self.group_fallback_flags.get(skill, True):
            return self.global_correctness_prior, True
        return self.group_correctness_priors[skill], False


@dataclass(frozen=True)
class ModelEInitResult:
    initial_mastery: float
    p_b_mastery: float
    smoothed_correctness_q: float
    p_diag_inverted: float
    fallback_used: bool
    fallback_reason: str | None = None


def _fit_group_initial_mastery(
    sequences: list[list[int]],
    bkt_params: BKTParams,
    fallback_prior: float,
) -> tuple[float, bool]:
    """
    Estimate latent population initial mastery P(L0_group) on a group's training sequences
    holding (P(T), P(G), P(S)) fixed at shared training-fitted values.
    """
    if not sequences:
        return fallback_prior, True

    one_minus_s = 1.0 - bkt_params.p_s
    one_minus_g = 1.0 - bkt_params.p_g
    p_t = bkt_params.p_t
    p_g = bkt_params.p_g
    p_s = bkt_params.p_s

    def _group_nll(p_l0_cand: float) -> float:
        total_loss = 0.0
        count = 0
        for seq in sequences:
            p_l = float(p_l0_cand)
            for obs in seq:
                p_corr = p_l * one_minus_s + (1.0 - p_l) * p_g
                prob = min(max(p_corr, 1e-12), 1.0 - 1e-12)
                if obs:
                    total_loss -= float(np.log(prob))
                    num = p_l * one_minus_s
                    denom = num + (1.0 - p_l) * p_g
                else:
                    total_loss -= float(np.log(1.0 - prob))
                    num = p_l * p_s
                    denom = num + (1.0 - p_l) * one_minus_g
                post = (num / denom) if denom > 1e-12 else p_l
                post = min(max(post, 0.0), 1.0)
                p_l = post + (1.0 - post) * p_t
                count += 1
        return total_loss / max(count, 1)

    try:
        res = minimize_scalar(_group_nll, bounds=(0.01, 0.99), method="bounded")
        if not res.success or not np.isfinite(res.x):
            return fallback_prior, True
        return clamp_probability(float(res.x), 0.01, 0.99), False
    except Exception:
        return fallback_prior, True


def estimate_population_priors(
    train_df: pd.DataFrame,
    bkt_params: BKTParams,
    min_group_sequences: int = DEFAULT_MIN_GROUP_SEQUENCES,
) -> PopulationPriors:
    """
    Estimate assignment-group population mastery priors (mu) and correctness priors (mu_q)
    strictly from source training data, with documented global fallback when sequence counts
    are below `min_group_sequences`.
    """
    if train_df.empty:
        raise ValueError("train_df cannot be empty when estimating population priors.")

    global_mu = validate_probability(bkt_params.p_l0, "bkt_params.p_l0")
    global_mu_q = clamp_probability(float(train_df["correct"].astype(float).mean()), 1e-6, 1.0 - 1e-6)

    group_mu: dict[str, float] = {}
    group_mu_q: dict[str, float] = {}
    group_counts: dict[str, int] = {}
    group_fallbacks: dict[str, bool] = {}

    for skill, grp in train_df.groupby("skill", sort=True):
        skill_str = str(skill)
        seqs: list[list[int]] = []
        for _, s_grp in grp.groupby("student_id", sort=False):
            obs = s_grp.sort_values("sequence_index", kind="mergesort")["correct"].astype(int).tolist()
            if obs:
                seqs.append(obs)

        n_seqs = len(seqs)
        group_counts[skill_str] = n_seqs
        if n_seqs < min_group_sequences:
            group_mu[skill_str] = global_mu
            group_mu_q[skill_str] = global_mu_q
            group_fallbacks[skill_str] = True
        else:
            mu_q = clamp_probability(float(grp["correct"].astype(float).mean()), 1e-6, 1.0 - 1e-6)
            mu_val, opt_fallback = _fit_group_initial_mastery(seqs, bkt_params, fallback_prior=global_mu)
            group_mu[skill_str] = mu_val
            group_mu_q[skill_str] = mu_q
            group_fallbacks[skill_str] = opt_fallback

    return PopulationPriors(
        global_mastery_prior=global_mu,
        global_correctness_prior=global_mu_q,
        group_mastery_priors=group_mu,
        group_correctness_priors=group_mu_q,
        group_sequence_counts=group_counts,
        group_fallback_flags=group_fallbacks,
        min_group_sequences=min_group_sequences,
    )


def model_d_initial_mastery(
    correct_count: int,
    total_count: int,
    mu: float,
    kappa: float,
) -> float:
    """
    Model D population-informed diagnostic shrinkage heuristic:
        p_D = (c + kappa * mu) / (n + kappa)
    """
    if isinstance(total_count, bool) or not isinstance(total_count, int) or total_count < 0:
        raise ValueError(f"total_count must be a non-negative integer, got {total_count}.")
    if isinstance(correct_count, bool) or not isinstance(correct_count, int) or correct_count < 0:
        raise ValueError(f"correct_count must be a non-negative integer, got {correct_count}.")
    if correct_count > total_count:
        raise ValueError(f"correct_count ({correct_count}) cannot exceed total_count ({total_count}).")
    mu_val = validate_probability(mu, "mu")
    if isinstance(kappa, bool) or not isinstance(kappa, (int, float)) or not np.isfinite(kappa) or kappa < 0.0:
        raise ValueError(f"kappa must be a finite non-negative number, got {kappa}.")

    denom = float(total_count) + float(kappa)
    if denom <= 0.0:
        return clamp_probability(mu_val)
    return clamp_probability((float(correct_count) + float(kappa) * mu_val) / denom)


def model_e_initial_mastery(
    diag_obs: Sequence[int],
    mu_q: float,
    bkt_params: BKTParams,
    kappa: float,
    weight: float,
    epsilon: float = DEFAULT_EPSILON,
) -> ModelEInitResult:
    """
    Model E reliability-weighted diagnostic heuristic:
      1. q = (c + kappa * mu_q) / (n + kappa)
      2. p_diag = clip((q - P(G)) / (1 - P(S) - P(G)), epsilon, 1 - epsilon)
      3. p_E = (1 - w) * p_B + w * p_diag
    When w == 0.0 or emission denominator <= epsilon, falls back cleanly to p_B.
    """
    mu_q_val = validate_probability(mu_q, "mu_q")
    w_val = validate_probability(weight, "weight")
    if isinstance(kappa, bool) or not isinstance(kappa, (int, float)) or not np.isfinite(kappa) or kappa < 0.0:
        raise ValueError(f"kappa must be a finite non-negative number, got {kappa}.")
    if not (0.0 < epsilon < 0.5):
        raise ValueError(f"epsilon must be in (0, 0.5), got {epsilon}.")

    bkt = BKTModel(bkt_params)
    clean_obs = [1 if bool(int(x)) else 0 for x in diag_obs]
    p_b, _ = bkt.run_sequence(clean_obs, initial_mastery=bkt_params.p_l0)

    n = len(clean_obs)
    c = sum(clean_obs)
    q_denom = float(n) + float(kappa)
    q = mu_q_val if q_denom <= 0.0 else clamp_probability((float(c) + float(kappa) * mu_q_val) / q_denom)

    if w_val == 0.0:
        return ModelEInitResult(
            initial_mastery=p_b,
            p_b_mastery=p_b,
            smoothed_correctness_q=q,
            p_diag_inverted=p_b,
            fallback_used=False,
            fallback_reason=None,
        )

    emission_denom = 1.0 - bkt_params.p_s - bkt_params.p_g
    if emission_denom <= epsilon:
        return ModelEInitResult(
            initial_mastery=p_b,
            p_b_mastery=p_b,
            smoothed_correctness_q=q,
            p_diag_inverted=p_b,
            fallback_used=True,
            fallback_reason=(
                f"Invalid or near-zero emission denominator (1 - P(S) - P(G) = {emission_denom:.6g} <= {epsilon}); "
                "reverted to conventional BKT post-diagnostic mastery p_B."
            ),
        )

    raw_inv = (q - bkt_params.p_g) / emission_denom
    p_diag = clamp_probability(raw_inv, epsilon, 1.0 - epsilon)
    p_e = clamp_probability((1.0 - w_val) * p_b + w_val * p_diag)
    return ModelEInitResult(
        initial_mastery=p_e,
        p_b_mastery=p_b,
        smoothed_correctness_q=q,
        p_diag_inverted=p_diag,
        fallback_used=False,
        fallback_reason=None,
    )


def extract_grouped_sequences(eval_df: pd.DataFrame) -> list[tuple[str, str, list[int]]]:
    """Extract chronologically ordered binary observation lists grouped by (student_id, skill)."""
    grouped: list[tuple[str, str, list[int]]] = []
    ordered = eval_df.sort_values(["student_id", "skill", "sequence_index"], kind="mergesort")
    for (student_id, skill), grp in ordered.groupby(["student_id", "skill"], sort=False):
        grouped.append((str(student_id), str(skill), grp["correct"].astype(int).tolist()))
    return grouped


def evaluate_models_a_to_e_on_split(
    eval_df: pd.DataFrame,
    params: BKTParams,
    priors: PopulationPriors,
    diagnostic_length: int = 3,
    eval_start_index: int | None = None,
    kappa_d: float = 4.0,
    kappa_e: float = 4.0,
    weight_e: float = 0.5,
    epsilon: float = DEFAULT_EPSILON,
    pregrouped_sequences: Sequence[tuple[str, str, list[int]]] | None = None,
    return_trajectories: bool = True,
) -> dict[str, Any]:
    """
    Controlled evaluation of Models A, B, C, D, and E on identical target interactions:
      - Models B–E receive identical diagnostic observations `obs[:diagnostic_length]`.
      - Models C, D, E do NOT re-process diagnostic observations after initialization.
      - Any intermediate interactions `[diagnostic_length : eval_start]` are processed
        chronologically as standard BKT practice steps before scoring `[eval_start :]`.
      - Predictions are computed strictly BEFORE observing each target response.
    """
    if diagnostic_length < 0:
        raise ValueError("diagnostic_length must be >= 0.")
    eval_start = diagnostic_length if eval_start_index is None else int(eval_start_index)
    if eval_start < diagnostic_length:
        raise ValueError("eval_start_index cannot be smaller than diagnostic_length.")

    bkt = BKTModel(params)
    model_keys = ("model_a", "model_b", "model_c", "model_d", "model_e")
    preds: dict[str, list[float]] = {m: [] for m in model_keys}
    trues: list[int] = []
    trajectories: list[dict[str, Any]] = []
    evaluated_sequences = 0
    skipped_short_sequences = 0
    model_e_fallbacks = 0
    prior_fallbacks = 0

    seq_iter = pregrouped_sequences if pregrouped_sequences is not None else extract_grouped_sequences(eval_df)

    for student_id, skill_str, obs_list in seq_iter:
        if len(obs_list) <= eval_start:
            skipped_short_sequences += 1
            continue

        evaluated_sequences += 1
        diag_obs = obs_list[:diagnostic_length]
        warmup_obs = obs_list[diagnostic_length:eval_start]
        prac_obs = obs_list[eval_start:]

        mu_group, mu_fb = priors.get_mastery_prior(skill_str)
        mu_q_group, _ = priors.get_correctness_prior(skill_str)
        if mu_fb:
            prior_fallbacks += 1

        # Model A: population P(L0), skips diagnostic, updates on warmup
        p_a = params.p_l0
        for w_obs in warmup_obs:
            p_a = bkt.step(p_a, w_obs).mastery_after

        # Model B: population P(L0), updates via BKT on diagnostic + warmup
        p_b = params.p_l0
        for d_obs in diag_obs:
            p_b = bkt.step(p_b, d_obs).mastery_after
        p_b_post_diag = p_b
        for w_obs in warmup_obs:
            p_b = bkt.step(p_b, w_obs).mastery_after

        # Model C: Laplace initialization, never re-processes diagnostic, updates on warmup
        p_c = laplace_diagnostic_mastery(sum(diag_obs), len(diag_obs))
        for w_obs in warmup_obs:
            p_c = bkt.step(p_c, w_obs).mastery_after

        # Model D: population-informed shrinkage heuristic, never re-processes diagnostic
        p_d = model_d_initial_mastery(sum(diag_obs), len(diag_obs), mu=mu_group, kappa=kappa_d)
        for w_obs in warmup_obs:
            p_d = bkt.step(p_d, w_obs).mastery_after

        # Model E: reliability-weighted emission-adjusted blend with p_b_post_diag
        e_init = model_e_initial_mastery(
            diag_obs=diag_obs,
            mu_q=mu_q_group,
            bkt_params=params,
            kappa=kappa_e,
            weight=weight_e,
            epsilon=epsilon,
        )
        if e_init.fallback_used:
            model_e_fallbacks += 1
        assert abs(e_init.p_b_mastery - p_b_post_diag) <= 1e-12
        p_e = e_init.initial_mastery
        for w_obs in warmup_obs:
            p_e = bkt.step(p_e, w_obs).mastery_after

        for step_idx, actual in enumerate(prac_obs, start=1):
            sa = bkt.step(p_a, actual)
            sb = bkt.step(p_b, actual)
            sc = bkt.step(p_c, actual)
            sd = bkt.step(p_d, actual)
            se = bkt.step(p_e, actual)

            preds["model_a"].append(sa.predicted_correct)
            preds["model_b"].append(sb.predicted_correct)
            preds["model_c"].append(sc.predicted_correct)
            preds["model_d"].append(sd.predicted_correct)
            preds["model_e"].append(se.predicted_correct)
            trues.append(actual)

            if return_trajectories:
                trajectories.append(
                    {
                        "student_id": student_id,
                        "skill": skill_str,
                        "practice_step": step_idx,
                        "actual": actual,
                        "model_a_mastery": sa.mastery_after,
                        "model_b_mastery": sb.mastery_after,
                        "model_c_mastery": sc.mastery_after,
                        "model_d_mastery": sd.mastery_after,
                        "model_e_mastery": se.mastery_after,
                        "model_a_pred": sa.predicted_correct,
                        "model_b_pred": sb.predicted_correct,
                        "model_c_pred": sc.predicted_correct,
                        "model_d_pred": sd.predicted_correct,
                        "model_e_pred": se.predicted_correct,
                    }
                )

            p_a, p_b, p_c, p_d, p_e = (
                sa.mastery_after,
                sb.mastery_after,
                sc.mastery_after,
                sd.mastery_after,
                se.mastery_after,
            )

    metrics_by_model = {
        m: {
            "model_key": m,
            "model_name": V2_MODEL_LABELS[m],
            **compute_classification_metrics(trues, preds[m]),
        }
        for m in model_keys
    }

    return {
        "diagnostic_length": diagnostic_length,
        "eval_start_index": eval_start,
        "evaluated_sequences": evaluated_sequences,
        "skipped_short_sequences": skipped_short_sequences,
        "held_out_interactions": len(trues),
        "model_e_fallback_sequences": model_e_fallbacks,
        "prior_fallback_sequences": prior_fallbacks,
        "metrics_by_model": metrics_by_model,
        "predictions_df": pd.DataFrame(trajectories),
    }

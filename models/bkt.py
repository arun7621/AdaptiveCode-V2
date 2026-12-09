from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

EPSILON = 1e-12

DEFAULT_P_L0 = 0.25
DEFAULT_P_T = 0.15
DEFAULT_P_G = 0.20
DEFAULT_P_S = 0.10

MODEL_LABELS = {
    "model_a": "Model A: Standard BKT",
    "model_b": "Model B: Diagnostic-Updated Standard BKT",
    "model_c": "Model C: Proposed Diagnostic-Initialized BKT",
}


def validate_probability(value: float, name: str) -> float:
    """Validate that a parameter is a finite probability within [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric probability, got {type(value).__name__}.")
    val = float(value)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be within [0.0, 1.0], got {value}.")
    return val


def clamp_probability(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    """Clamp probability cleanly within [lower, upper]."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite probability encountered: {value}")
    return max(lower, min(upper, float(value)))


@dataclass(frozen=True)
class BKTParams:
    """Standard four-parameter Bayesian Knowledge Tracing configuration."""

    p_l0: float = DEFAULT_P_L0
    p_t: float = DEFAULT_P_T
    p_g: float = DEFAULT_P_G
    p_s: float = DEFAULT_P_S

    def __post_init__(self) -> None:
        object.__setattr__(self, "p_l0", validate_probability(self.p_l0, "P(L0)"))
        object.__setattr__(self, "p_t", validate_probability(self.p_t, "P(T)"))
        object.__setattr__(self, "p_g", validate_probability(self.p_g, "P(G)"))
        object.__setattr__(self, "p_s", validate_probability(self.p_s, "P(S)"))


@dataclass(frozen=True)
class BKTStepResult:
    """Single BKT inference and learning-transition step."""

    mastery_before: float
    predicted_correct: float
    observed_correct: int
    posterior_mastery: float
    mastery_after: float


class BKTModel:
    """Bayesian Knowledge Tracing (BKT) engine for single-skill mastery tracking."""

    def __init__(self, params: BKTParams | None = None) -> None:
        self.params = params if params is not None else BKTParams()

    def predict_correct(self, mastery_prob: float) -> float:
        """
        Compute P(Correct) BEFORE observing the student's response:
        P(Correct) = P(L) * (1 - P(S)) + (1 - P(L)) * P(G)
        """
        p_l = validate_probability(mastery_prob, "P(L)")
        p_correct = p_l * (1.0 - self.params.p_s) + (1.0 - p_l) * self.params.p_g
        return clamp_probability(p_correct)

    def compute_posterior(self, mastery_prob: float, is_correct: bool | int) -> float:
        """
        Compute posterior mastery P(L | Observation) using Bayes' rule:
        If correct:   [P(L) * (1 - P(S))] / [P(L) * (1 - P(S)) + (1 - P(L)) * P(G)]
        If incorrect: [P(L) * P(S)]       / [P(L) * P(S)       + (1 - P(L)) * (1 - P(G))]
        """
        p_l = validate_probability(mastery_prob, "P(L)")
        obs = bool(int(is_correct))

        if obs:
            numerator = p_l * (1.0 - self.params.p_s)
            denominator = numerator + (1.0 - p_l) * self.params.p_g
        else:
            numerator = p_l * self.params.p_s
            denominator = numerator + (1.0 - p_l) * (1.0 - self.params.p_g)

        if denominator <= EPSILON:
            # Degenerate zero-likelihood guard: keep prior mastery safely bounded.
            return clamp_probability(p_l)

        posterior = numerator / denominator
        return clamp_probability(posterior)

    def apply_learning_transition(self, posterior_mastery: float) -> float:
        """
        Apply learning transition after observation:
        P(L_next) = P(L | Obs) + (1 - P(L | Obs)) * P(T)
        """
        post = validate_probability(posterior_mastery, "P(L | Observation)")
        p_next = post + (1.0 - post) * self.params.p_t
        return clamp_probability(p_next)

    def step(self, mastery_prob: float, is_correct: bool | int) -> BKTStepResult:
        """
        Predict correctness before observation, compute posterior, and apply transition.
        """
        p_before = validate_probability(mastery_prob, "P(L)")
        obs_int = 1 if bool(int(is_correct)) else 0
        pred_correct = self.predict_correct(p_before)
        posterior = self.compute_posterior(p_before, obs_int)
        p_after = self.apply_learning_transition(posterior)
        return BKTStepResult(
            mastery_before=p_before,
            predicted_correct=pred_correct,
            observed_correct=obs_int,
            posterior_mastery=posterior,
            mastery_after=p_after,
        )

    def run_sequence(
        self,
        observations: Iterable[bool | int],
        initial_mastery: float | None = None,
    ) -> tuple[float, list[BKTStepResult]]:
        """Run BKT sequentially over a series of binary observations."""
        current = self.params.p_l0 if initial_mastery is None else validate_probability(initial_mastery, "initial_mastery")
        steps: list[BKTStepResult] = []
        for obs in observations:
            res = self.step(current, obs)
            steps.append(res)
            current = res.mastery_after
        return current, steps


def evaluate_three_models_on_skill(
    diagnostic_obs: Sequence[int],
    practice_obs: Sequence[int],
    params: BKTParams | None = None,
    laplace_initial: float | None = None,
) -> dict[str, dict[str, object]]:
    """
    Run Models A, B, and C cleanly on the same skill sequence:
    - Model A: Standard BKT (starts at P(L0), skips diagnostic, updates on practice).
    - Model B: Diagnostic-updated Standard BKT (starts at P(L0), updates on diagnostic + practice).
    - Model C: Proposed Diagnostic-Initialized BKT (starts at Laplace P(L0_skill),
               does NOT re-process diagnostic responses, updates on practice).
    """
    bkt = BKTModel(params)
    p_l0 = bkt.params.p_l0

    # Model A
    a_prac_final, a_prac_steps = bkt.run_sequence(practice_obs, initial_mastery=p_l0)

    # Model B
    b_diag_final, b_diag_steps = bkt.run_sequence(diagnostic_obs, initial_mastery=p_l0)
    b_prac_final, b_prac_steps = bkt.run_sequence(practice_obs, initial_mastery=b_diag_final)

    # Model C
    if laplace_initial is None:
        correct_diag = sum(int(bool(x)) for x in diagnostic_obs)
        total_diag = len(diagnostic_obs)
        c_init = (correct_diag + 1.0) / (total_diag + 2.0)
    else:
        c_init = validate_probability(laplace_initial, "laplace_initial")
    c_prac_final, c_prac_steps = bkt.run_sequence(practice_obs, initial_mastery=c_init)

    return {
        "model_a": {
            "initial_mastery": p_l0,
            "diagnostic_steps": [],
            "practice_steps": a_prac_steps,
            "final_mastery": a_prac_final,
        },
        "model_b": {
            "initial_mastery": p_l0,
            "diagnostic_steps": b_diag_steps,
            "practice_steps": b_prac_steps,
            "final_mastery": b_prac_final,
        },
        "model_c": {
            "initial_mastery": c_init,
            "diagnostic_steps": [],
            "practice_steps": c_prac_steps,
            "final_mastery": c_prac_final,
        },
    }

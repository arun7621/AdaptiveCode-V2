from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from models.bkt import BKTParams, DEFAULT_P_G, DEFAULT_P_L0, DEFAULT_P_S, DEFAULT_P_T
from models.enhanced_diagnostic import V2_MODEL_LABELS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEV_PRIORS_CSV = PROJECT_ROOT / "results" / "v2" / "development" / "population_priors.csv"
DEV_SELECTED_JSON = PROJECT_ROOT / "results" / "v2" / "development" / "selected_hyperparameters.json"

LIVE_MODEL_KEYS: tuple[str, ...] = (
    "model_a",
    "model_b",
    "model_c",
    "model_d",
    "model_e",
)

DEFAULT_ACTIVE_MODEL = "model_b"

LIVE_MODEL_INFO: dict[str, dict[str, str]] = {
    "model_a": {
        "label": V2_MODEL_LABELS["model_a"],
        "short": "Model A: Standard BKT",
        "tag": "Baseline (Ignores Diagnostic)",
        "init_formula": r"P(L_0) = 0.25 \text{ (Population Default)}",
        "description": (
            "Starts every Java topic at the standard population prior P(L0) and ignores diagnostic "
            "responses completely; updates only during adaptive practice."
        ),
    },
    "model_b": {
        "label": V2_MODEL_LABELS["model_b"],
        "short": "Model B: Diagnostic-Updated Standard BKT",
        "tag": "Recommended Conventional Baseline",
        "init_formula": r"P(L_0) \xrightarrow{\text{3 diagnostic BKT steps}} p_B",
        "description": (
            "Starts at population default P(L0) and updates sequentially through all diagnostic "
            "observations using Bayes' rule + learning transition P(T). Empirically tied for strongest "
            "BKT calibration in the offline benchmark."
        ),
    },
    "model_c": {
        "label": V2_MODEL_LABELS["model_c"],
        "short": "Model C: Laplace Diagnostic-Initialized BKT",
        "tag": "Original AdaptiveCode V1 Method",
        "init_formula": r"P(L_{0,\text{skill}}) = \frac{c + 1}{n + 2}",
        "description": (
            "AdaptiveCode V1 heuristic: sets initial mastery per topic using Laplace-smoothed diagnostic "
            "accuracy without Bayesian guess/slip updates on diagnostic responses."
        ),
    },
    "model_d": {
        "label": V2_MODEL_LABELS["model_d"],
        "short": "Model D: Population-Informed Diagnostic BKT",
        "tag": "Experimental Diagnostic Heuristic",
        "init_formula": r"p_D = \frac{c + \kappa \cdot \mu_{\text{global}}}{n + \kappa}",
        "description": (
            "Experimental candidate: shrinks raw diagnostic accuracy toward a global population mastery "
            "prior mu with pseudocount strength kappa. Requires global prior assumptions."
        ),
    },
    "model_e": {
        "label": V2_MODEL_LABELS["model_e"],
        "short": "Model E: Reliability-Weighted Diagnostic BKT",
        "tag": "Experimental Diagnostic Heuristic",
        "init_formula": r"p_E = (1 - w)\,p_B + w\cdot\operatorname{clip}\!\left(\frac{q - P(G)}{1 - P(S) - P(G)}\right)",
        "description": (
            "Experimental candidate: blends conventional sequential post-diagnostic mastery p_B with a "
            "guess/slip-inverted smoothed correctness estimate. Offline research showed NO statistically "
            "significant log-loss improvement over Model B."
        ),
    },
}

JAVA_TOPIC_VALIDATION_DISCLOSURE = (
    "Parameter Source Disclosure: AdaptiveCode live exercises use verified Java concept labels, "
    "whereas CodeWorkout research datasets use AssignmentGroup_<ID> proxy skills. Assignment-group "
    "priors are NEVER mapped to Java topics; global reference values (if selected) are applied strictly "
    "as global parameters and have NOT been empirically validated on this app's Java concept bank."
)


@dataclass(frozen=True)
class LiveModelConfig:
    """Global parameter configuration for live five-model BKT operation."""

    preset_key: str
    preset_label: str
    parameter_source_note: str
    bkt_params: BKTParams
    mu_global: float
    mu_q_global: float
    kappa_d: float
    kappa_e: float
    weight_e: float


def get_demonstration_global_config() -> LiveModelConfig:
    """Explicitly labelled demonstration defaults aligned with V1 defaults."""
    return LiveModelConfig(
        preset_key="demo_global",
        preset_label="Demonstration Global Defaults",
        parameter_source_note=(
            "Explicitly labelled demonstration parameters: P(L0)=0.25, P(T)=0.15, P(G)=0.20, P(S)=0.10, "
            "global mu=0.25, global mu_q=0.50, kappa_D=1.0, kappa_E=4.0, w_E=0.25."
        ),
        bkt_params=BKTParams(
            p_l0=DEFAULT_P_L0,
            p_t=DEFAULT_P_T,
            p_g=DEFAULT_P_G,
            p_s=DEFAULT_P_S,
        ),
        mu_global=0.25,
        mu_q_global=0.50,
        kappa_d=1.0,
        kappa_e=4.0,
        weight_e=0.25,
    )


def get_codeworkout_f19_global_reference_config() -> LiveModelConfig:
    """
    Load strictly global (non-topic-specific) research-derived parameters from the frozen
    Fall 2019 development selection, with safe constant fallback if artifact files are absent.
    """
    p_l0, p_t, p_g, p_s = 0.18626169776085033, 0.03955540304104939, 0.14963149516120663, 0.21982074723957534
    mu_global = p_l0
    mu_q_global = 0.3520766392954897
    kd, ke, we = 1.0, 4.0, 0.25
    source_origin = "frozen global F19 constants"

    if DEV_SELECTED_JSON.exists():
        try:
            payload = json.loads(DEV_SELECTED_JSON.read_text(encoding="utf-8"))
            f19 = payload.get("cohorts", {}).get("F19", {})
            bp = f19.get("fitted_bkt_params", {})
            if bp:
                p_l0 = float(bp.get("p_l0", p_l0))
                p_t = float(bp.get("p_t", p_t))
                p_g = float(bp.get("p_g", p_g))
                p_s = float(bp.get("p_s", p_s))
            kd = float(f19.get("model_d_selected", {}).get("kappa", kd))
            ke = float(f19.get("model_e_selected", {}).get("kappa", ke))
            we = float(f19.get("model_e_selected", {}).get("weight", we))
            source_origin = "results/v2/development/selected_hyperparameters.json (F19 global)"
        except Exception:
            pass

    if DEV_PRIORS_CSV.exists():
        try:
            with DEV_PRIORS_CSV.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("cohort") == "F19":
                        mu_global = float(row["global_mu_fallback"])
                        mu_q_global = float(row["global_mu_q_fallback"])
                        break
        except Exception:
            pass

    return LiveModelConfig(
        preset_key="f19_global_ref",
        preset_label="Global CodeWorkout F19 Research Reference (Global Fallback Only)",
        parameter_source_note=(
            f"Loaded global values from {source_origin}: P(L0)={p_l0:.4f}, P(T)={p_t:.4f}, "
            f"P(G)={p_g:.4f}, P(S)={p_s:.4f}, global mu={mu_global:.4f}, global mu_q={mu_q_global:.4f}, "
            f"kappa_D={kd}, kappa_E={ke}, w_E={we}. Applied uniformly across all 5 Java topics without concept mapping."
        ),
        bkt_params=BKTParams(p_l0=p_l0, p_t=p_t, p_g=p_g, p_s=p_s),
        mu_global=mu_global,
        mu_q_global=mu_q_global,
        kappa_d=kd,
        kappa_e=ke,
        weight_e=we,
    )


def get_live_config_by_key(preset_key: str) -> LiveModelConfig:
    if preset_key == "f19_global_ref":
        return get_codeworkout_f19_global_reference_config()
    return get_demonstration_global_config()

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FINAL_BENCHMARK_DIR = PROJECT_ROOT / "results" / "v2" / "final_benchmark"
V2_RESULTS_DIR = PROJECT_ROOT / "results" / "v2"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

CODEWORKOUT_DATASET_CATALOG: dict[str, dict[str, str]] = {
    "Spring 2019 — First Attempts": {
        "filename": "codeworkout_s19_first_attempts.csv",
        "cohort": "S19",
        "variant": "first_attempts",
        "description": "Initial chronological Run.Program attempt per (student, problem) in Spring 2019 (16,179 rows, 413 students).",
    },
    "Spring 2019 — All Attempts": {
        "filename": "codeworkout_s19_all_attempts.csv",
        "cohort": "S19",
        "variant": "all_attempts",
        "description": "All chronological Run.Program attempts in Spring 2019 (69,627 rows, 413 students).",
    },
    "Fall 2019 — First Attempts": {
        "filename": "codeworkout_f19_first_attempts.csv",
        "cohort": "F19",
        "variant": "first_attempts",
        "description": "Initial chronological Run.Program attempt per (student, problem) in Fall 2019 (24,032 rows, 506 students).",
    },
    "Fall 2019 — All Attempts": {
        "filename": "codeworkout_f19_all_attempts.csv",
        "cohort": "F19",
        "variant": "all_attempts",
        "description": "All chronological Run.Program attempts in Fall 2019 (125,578 rows, 506 students).",
    },
}

FIGURE_CATALOG: list[dict[str, str]] = [
    {
        "filename": "fig01_eight_model_roc_auc.png",
        "title": "1. Eight-Model ROC-AUC Comparison (F19 & S19 Confirmatory Test)",
        "caption": "Held-out ROC-AUC across Models A–H (N=3 immediate post-diagnostic, 10-seed mean ± SD).",
    },
    {
        "filename": "fig02_eight_model_log_loss.png",
        "title": "2. Eight-Model Log Loss Comparison (Primary Endpoint)",
        "caption": "Held-out binary log loss across Models A–H (lower is better).",
    },
    {
        "filename": "fig03_eight_model_brier_score.png",
        "title": "3. Eight-Model Brier Score Comparison",
        "caption": "Held-out Brier calibration score across Models A–H (lower is better).",
    },
    {
        "filename": "fig04_within_vs_cross_cohort.png",
        "title": "4. Within-Cohort vs. Cross-Cohort Generalization",
        "caption": "Comparison of Exp B (F19→F19), Exp C (S19→F19), Exp A (S19→S19), and Exp D (F19→S19).",
    },
    {
        "filename": "fig05_diagnostic_length_analysis.png",
        "title": "5. Diagnostic Length Sensitivity (N = 1, 2, 3, 4)",
        "caption": "Fall 2019 test log loss across diagnostic lengths under immediate and common evaluation horizons.",
    },
    {
        "filename": "fig06_immediate_cold_start.png",
        "title": "6. Immediate Cold-Start Prediction Horizon",
        "caption": "Prediction log loss across First 1, First 3, First 5, and Full-Horizon targets.",
    },
    {
        "filename": "fig07_calibration_curves.png",
        "title": "7. Probability Calibration Curves (Reliability Diagrams)",
        "caption": "Predicted vs. observed empirical correctness in 10 equal-width bins with Expected Calibration Error (ECE).",
    },
    {
        "filename": "fig08_roc_curves.png",
        "title": "8. Receiver Operating Characteristic (ROC) Curves",
        "caption": "Run-averaged ROC curves on F19 confirmatory and S19 test cohorts.",
    },
    {
        "filename": "fig09_paired_ci_forest_plot.png",
        "title": "9. Paired Bootstrap 95% Confidence Interval Forest Plot",
        "caption": "Student-clustered paired log-loss differences (5,000 bootstrap resamples).",
    },
    {
        "filename": "fig10_ablation_study.png",
        "title": "10. Model E Explanatory Ablation Study",
        "caption": "Blending weight w sweep and component ablations on Fall 2019 confirmatory held-out data.",
    },
    {
        "filename": "fig11_performance_vs_cost.png",
        "title": "11. Predictive Performance vs. Computational Cost",
        "caption": "Log-loss vs. batch inference latency and trainable parameter count on CPU.",
    },
    {
        "filename": "fig12_first_vs_all_attempts_robustness.png",
        "title": "12. First-Attempt vs. All-Attempt Robustness Comparison",
        "caption": "Effect of repeated CodeWorkout submissions on held-out test log loss across Models A–H.",
    },
]

EXPERIMENT_DISPLAY_NAMES: dict[str, str] = {
    "EXP_B_F19_WITHIN": "Experiment B — Fall 2019 Within-Cohort (Principal Confirmatory)",
    "EXP_A_S19_WITHIN": "Experiment A — Spring 2019 Within-Cohort (V1 Continuity)",
    "EXP_C_S19_TO_F19": "Experiment C — Cross-Cohort (Train S19 → Test F19)",
    "EXP_D_F19_TO_S19": "Experiment D — Cross-Cohort (Train F19 → Test S19)",
    "SUPP_C_S19_TO_ALL_F19": "Supplementary — Train S19 → Full F19 Target Cohort",
    "SUPP_D_F19_TO_ALL_S19": "Supplementary — Train F19 → Full S19 Target Cohort",
}


def load_json_artifact(path: Path) -> dict[str, Any] | None:
    """Safely load a JSON artifact file, returning None if missing or invalid."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_csv_artifact(path: Path) -> pd.DataFrame | None:
    """Safely load a CSV artifact file, returning None if missing or unreadable."""
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def load_text_artifact(path: Path) -> str | None:
    """Safely load a Markdown or text artifact file."""
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def get_benchmark_json(filename: str, base_dir: str | None = None) -> dict[str, Any] | None:
    root = Path(base_dir) if base_dir is not None else FINAL_BENCHMARK_DIR
    return load_json_artifact(root / filename)


@st.cache_data(show_spinner=False)
def get_benchmark_csv(filename: str, base_dir: str | None = None) -> pd.DataFrame | None:
    root = Path(base_dir) if base_dir is not None else FINAL_BENCHMARK_DIR
    return load_csv_artifact(root / filename)


@st.cache_data(show_spinner=False)
def get_benchmark_text(filename: str, base_dir: str | None = None) -> str | None:
    root = Path(base_dir) if base_dir is not None else FINAL_BENCHMARK_DIR
    return load_text_artifact(root / filename)


@st.cache_data(show_spinner=False)
def get_v2_dataset_summary(base_dir: str | None = None) -> dict[str, Any] | None:
    root = Path(base_dir) if base_dir is not None else V2_RESULTS_DIR
    return load_json_artifact(root / "dataset_summary.json")


@st.cache_data(show_spinner=False)
def get_processed_dataset(dataset_label: str, processed_dir: str | None = None) -> pd.DataFrame | None:
    meta = CODEWORKOUT_DATASET_CATALOG.get(dataset_label)
    if meta is None:
        return None
    root = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    return load_csv_artifact(root / meta["filename"])


def filter_benchmark_metrics(
    df: pd.DataFrame,
    experiment_id: str | None = None,
    source_cohort: str | None = None,
    target_cohort: str | None = None,
    dataset_variant: str | None = None,
    diagnostic_length: int | None = None,
    horizon_mode: str | None = None,
    model_keys: list[str] | None = None,
) -> pd.DataFrame:
    """Apply interactive UI filters consistently to precomputed benchmark tables."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if experiment_id and experiment_id != "ALL" and "experiment_id" in out.columns:
        out = out[out["experiment_id"] == experiment_id]
    if source_cohort and source_cohort != "ALL" and "source_cohort" in out.columns:
        out = out[out["source_cohort"] == source_cohort]
    if target_cohort and target_cohort != "ALL" and "target_cohort" in out.columns:
        out = out[out["target_cohort"] == target_cohort]
    if dataset_variant and dataset_variant != "ALL" and "dataset_variant" in out.columns:
        out = out[out["dataset_variant"] == dataset_variant]
    if diagnostic_length is not None and "diagnostic_length" in out.columns:
        out = out[out["diagnostic_length"] == int(diagnostic_length)]
    if horizon_mode and horizon_mode != "ALL" and "horizon_mode" in out.columns:
        out = out[out["horizon_mode"] == horizon_mode]
    if model_keys and "model_key" in out.columns:
        out = out[out["model_key"].isin(model_keys)]
    return out.reset_index(drop=True)


def list_available_figures(figures_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Return metadata and resolved file paths for all existing 300 DPI benchmark PNG figures."""
    root = Path(figures_dir) if figures_dir is not None else (FINAL_BENCHMARK_DIR / "figures")
    items: list[dict[str, Any]] = []
    for entry in FIGURE_CATALOG:
        fpath = root / entry["filename"]
        items.append(
            {
                **entry,
                "path": fpath,
                "exists": fpath.exists(),
                "size_kb": round(fpath.stat().st_size / 1024.0, 1) if fpath.exists() else 0.0,
            }
        )
    return items

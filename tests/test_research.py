from pathlib import Path

import pandas as pd
import pytest

from models.bkt import BKTParams
from research.evaluate import (
    evaluate_models_on_split,
    fit_bkt_parameters,
    run_research_experiment,
    split_students_train_val_test,
)
from research.metrics import compute_classification_metrics
from research.preprocess import preprocess_interaction_dataset


def test_metrics_handles_single_class_gracefully():
    res = compute_classification_metrics([1, 1, 1], [0.8, 0.7, 0.9])
    assert res["roc_auc"] is None
    assert res["accuracy"] == pytest.approx(1.0)
    assert res["log_loss"] is not None
    assert res["brier_score"] is not None


def test_preprocessing_missing_duplicates_and_chronology():
    df_raw = pd.DataFrame(
        {
            "sid": ["S1", "S1", "S1", "S1", "S2", "S2"],
            "qid": ["Q1", "Q1", "Q2", None, "Q1", "Q2"],
            "sk": ["Loops", "Loops", "Loops", "Loops", "Arrays", "Arrays"],
            "ans": ["1", "1", "0", "1", "true", "false"],
            "seq": [2, 2, 1, 3, 1, 2],
        }
    )
    clean, report = preprocess_interaction_dataset(
        df_raw,
        column_mapping={
            "student_id": "sid",
            "question_id": "qid",
            "skill": "sk",
            "correct": "ans",
            "order_col": "seq",
        },
        drop_duplicates=True,
    )
    assert report.raw_rows == 6
    assert report.dropped_missing_rows == 1
    assert report.duplicate_rows_detected == 1
    assert report.duplicate_rows_removed == 1
    assert report.valid_rows == 4
    # For S1 Loops: seq 1 (Q2, correct=0) must precede seq 2 (Q1, correct=1)
    s1_rows = clean[clean["student_id"] == "S1"].reset_index(drop=True)
    assert s1_rows.loc[0, "question_id"] == "Q2"
    assert s1_rows.loc[1, "question_id"] == "Q1"


def test_student_split_zero_leakage_and_chronological_evaluation():
    demo_csv = Path(__file__).resolve().parent.parent / "data" / "demo_dataset.csv"
    raw = pd.read_csv(demo_csv)
    clean, _ = preprocess_interaction_dataset(
        raw,
        column_mapping={
            "student_id": "student_id",
            "question_id": "question_id",
            "skill": "skill",
            "correct": "correct",
            "order_col": "sequence_index",
        },
    )
    train_df, val_df, test_df = split_students_train_val_test(clean, seed=42)
    train_s = set(train_df["student_id"])
    val_s = set(val_df["student_id"])
    test_s = set(test_df["student_id"])
    assert train_s.isdisjoint(val_s)
    assert train_s.isdisjoint(test_s)
    assert val_s.isdisjoint(test_s)

    eval_n3 = evaluate_models_on_split(test_df, params=BKTParams(), diagnostic_length=3)
    # 12 test students * 5 skills * (10 - 3) held-out items = 420 held-out predictions
    assert eval_n3["held_out_interactions"] == len(test_s) * 5 * 7
    # Ensure Model A, B, C evaluated on identical sample counts
    for m in ("model_a", "model_b", "model_c"):
        assert eval_n3["metrics_by_model"][m]["n_samples"] == eval_n3["held_out_interactions"]

    exp = run_research_experiment(
        clean,
        diagnostic_lengths=[1, 2, 3],
        fit_parameters=True,
        seed=42,
        is_synthetic_demo=True,
        save_results=False,
        consistent_eval_horizon=True,
    )
    assert len(exp["summary_df"]) == 9  # 3 diagnostic lengths * 3 models
    # Consistent eval horizon keeps n_samples and evaluated_sequences identical across N=1,2,3
    assert exp["summary_df"]["n_samples"].nunique() == 1
    assert exp["summary_df"]["evaluated_sequences"].nunique() == 1
    assert exp["config"]["eval_start_index"] == 3


def test_failed_optimizer_triggers_safe_fallback(monkeypatch):
    demo_csv = Path(__file__).resolve().parent.parent / "data" / "demo_dataset.csv"
    raw = pd.read_csv(demo_csv)
    clean, _ = preprocess_interaction_dataset(
        raw,
        column_mapping={
            "student_id": "student_id",
            "question_id": "question_id",
            "skill": "skill",
            "correct": "correct",
            "order_col": "sequence_index",
        },
    )
    train_df, val_df, _ = split_students_train_val_test(clean, seed=42)
    default_params = BKTParams(p_l0=0.25, p_t=0.15, p_g=0.20, p_s=0.10)

    class _FailedResult:
        success = False
        message = "Simulated convergence failure"
        x = [0.25, 0.15, 0.20, 0.10]
        fun = 0.65

    import research.evaluate as eval_mod

    monkeypatch.setattr(eval_mod, "minimize", lambda *args, **kwargs: _FailedResult())
    params, info = fit_bkt_parameters(train_df, val_df=val_df, initial_params=default_params)
    assert params == default_params
    assert info["fallback_triggered"] is True
    assert info["selected_params_source"] == "safe_fallback_default_params"

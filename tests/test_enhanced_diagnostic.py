import pandas as pd
import pytest

from models.bkt import BKTModel, BKTParams
from models.enhanced_diagnostic import (
    PopulationPriors,
    estimate_population_priors,
    evaluate_models_a_to_e_on_split,
    model_d_initial_mastery,
    model_e_initial_mastery,
)
from research.v2_model_selection import run_cohort_source_development


def test_model_d_probability_bounds_and_edge_cases():
    # Zero diagnostic responses -> returns mu
    assert model_d_initial_mastery(0, 0, mu=0.33, kappa=4.0) == pytest.approx(0.33)
    # All correct
    p_all_c = model_d_initial_mastery(3, 3, mu=0.25, kappa=2.0)
    assert p_all_c == pytest.approx((3 + 0.5) / 5.0)
    assert 0.0 <= p_all_c <= 1.0
    # All incorrect
    p_all_i = model_d_initial_mastery(0, 3, mu=0.25, kappa=2.0)
    assert p_all_i == pytest.approx(0.5 / 5.0)
    assert 0.0 <= p_all_i <= 1.0

    with pytest.raises(ValueError):
        model_d_initial_mastery(4, 3, mu=0.25, kappa=2.0)
    with pytest.raises(ValueError):
        model_d_initial_mastery(1, 2, mu=1.2, kappa=2.0)


def test_model_e_w_zero_exact_match_and_invalid_denominator_fallback():
    params = BKTParams(p_l0=0.25, p_t=0.10, p_g=0.20, p_s=0.15)
    diag = [1, 0, 1]
    bkt = BKTModel(params)
    expected_p_b, _ = bkt.run_sequence(diag, initial_mastery=params.p_l0)

    # w = 0 must reproduce Model B exactly
    res_w0 = model_e_initial_mastery(diag, mu_q=0.40, bkt_params=params, kappa=4.0, weight=0.0)
    assert res_w0.initial_mastery == expected_p_b
    assert res_w0.fallback_used is False

    # Zero diagnostic responses
    res_empty = model_e_initial_mastery([], mu_q=0.40, bkt_params=params, kappa=4.0, weight=0.5)
    assert 0.0 <= res_empty.initial_mastery <= 1.0

    # Invalid emission denominator (guess + slip >= 1.0) -> fallback to p_B with reason
    bad_params = BKTParams(p_l0=0.25, p_t=0.10, p_g=0.60, p_s=0.40)
    expected_bad_pb, _ = BKTModel(bad_params).run_sequence(diag, initial_mastery=bad_params.p_l0)
    res_bad = model_e_initial_mastery(diag, mu_q=0.40, bkt_params=bad_params, kappa=4.0, weight=0.75)
    assert res_bad.fallback_used is True
    assert res_bad.fallback_reason is not None
    assert res_bad.initial_mastery == expected_bad_pb


def test_population_prior_estimation_and_global_fallback():
    train_df = pd.DataFrame(
        [
            # Group A has 3 students (>= min_group_sequences=3)
            {"student_id": "S1", "skill": "G_A", "correct": 1, "sequence_index": 1},
            {"student_id": "S1", "skill": "G_A", "correct": 1, "sequence_index": 2},
            {"student_id": "S2", "skill": "G_A", "correct": 1, "sequence_index": 1},
            {"student_id": "S2", "skill": "G_A", "correct": 0, "sequence_index": 2},
            {"student_id": "S3", "skill": "G_A", "correct": 1, "sequence_index": 1},
            {"student_id": "S3", "skill": "G_A", "correct": 1, "sequence_index": 2},
            # Group B has only 1 student (< min_group_sequences=3) -> must trigger global fallback
            {"student_id": "S4", "skill": "G_B", "correct": 0, "sequence_index": 1},
            {"student_id": "S4", "skill": "G_B", "correct": 0, "sequence_index": 2},
        ]
    )
    params = BKTParams(p_l0=0.25, p_t=0.15, p_g=0.20, p_s=0.10)
    priors = estimate_population_priors(train_df, params, min_group_sequences=3)

    assert priors.group_fallback_flags["G_A"] is False
    assert priors.group_fallback_flags["G_B"] is True

    mu_b, fb_b = priors.get_mastery_prior("G_B")
    mu_q_b, _ = priors.get_correctness_prior("G_B")
    assert fb_b is True
    assert mu_b == pytest.approx(priors.global_mastery_prior)
    assert mu_q_b == pytest.approx(priors.global_correctness_prior)

    # Unseen skill also uses global fallback
    mu_unseen, fb_unseen = priors.get_mastery_prior("G_UNSEEN")
    assert fb_unseen is True
    assert mu_unseen == pytest.approx(priors.global_mastery_prior)


def test_deterministic_a_to_e_evaluation_and_no_double_diag_processing():
    eval_df = pd.DataFrame(
        [
            {"student_id": "U1", "skill": "G_A", "correct": 1, "sequence_index": 1},
            {"student_id": "U1", "skill": "G_A", "correct": 1, "sequence_index": 2},
            {"student_id": "U1", "skill": "G_A", "correct": 0, "sequence_index": 3},
            {"student_id": "U1", "skill": "G_A", "correct": 1, "sequence_index": 4},
            {"student_id": "U1", "skill": "G_A", "correct": 1, "sequence_index": 5},
        ]
    )
    params = BKTParams(p_l0=0.25, p_t=0.10, p_g=0.20, p_s=0.10)
    priors = PopulationPriors(
        global_mastery_prior=0.30,
        global_correctness_prior=0.50,
        group_mastery_priors={"G_A": 0.30},
        group_correctness_priors={"G_A": 0.50},
        group_sequence_counts={"G_A": 30},
        group_fallback_flags={"G_A": False},
        min_group_sequences=20,
    )

    # With weight_e = 0.0, Model E predictions must match Model B deterministically
    res1 = evaluate_models_a_to_e_on_split(eval_df, params, priors, diagnostic_length=3, weight_e=0.0)
    res2 = evaluate_models_a_to_e_on_split(eval_df, params, priors, diagnostic_length=3, weight_e=0.0)

    p1 = res1["predictions_df"]
    p2 = res2["predictions_df"]
    pd.testing.assert_frame_equal(p1, p2)
    assert (p1["model_b_pred"] == p1["model_e_pred"]).all()
    assert (p1["model_b_mastery"] == p1["model_e_mastery"]).all()

    # Verify Model D's first predicted correctness reflects p_D directly (no duplicate diagnostic processing)
    expected_pd = model_d_initial_mastery(2, 3, mu=0.30, kappa=4.0)
    expected_pred_d = BKTModel(params).predict_correct(expected_pd)
    assert p1.loc[0, "model_d_pred"] == pytest.approx(expected_pred_d)


def test_source_only_development_excludes_test_students(monkeypatch):
    rows = []
    for s in range(1, 21):
        for step in range(1, 7):
            rows.append(
                {
                    "student_id": f"S19_U_{s:02d}",
                    "skill": "AssignmentGroup_439",
                    "correct": 1 if (s + step) % 2 == 0 else 0,
                    "sequence_index": step,
                }
            )
    df = pd.DataFrame(rows)

    from research.evaluate import split_students_train_val_test

    _, _, sealed_test = split_students_train_val_test(df, train_ratio=0.70, val_ratio=0.15, seed=42)
    sealed_test_ids = set(sealed_test["student_id"].unique())

    import research.v2_model_selection as ms_mod

    orig_eval = ms_mod.evaluate_models_a_to_e_on_split
    seen_eval_ids = set()

    def _spy_eval(eval_df, *args, **kwargs):
        seen_eval_ids.update(eval_df["student_id"].unique())
        return orig_eval(eval_df, *args, **kwargs)

    monkeypatch.setattr(ms_mod, "evaluate_models_a_to_e_on_split", _spy_eval)

    res = run_cohort_source_development(
        df, cohort="S19_MOCK", seed=42, diagnostic_lengths=(2, 3), kappas=(2.0, 4.0), weights=(0.0, 0.5)
    )
    assert seen_eval_ids.isdisjoint(sealed_test_ids)
    assert res["selection"]["sealed_test_students_untouched"] == len(sealed_test_ids)

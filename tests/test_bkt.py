import pytest

from models.bkt import (
    BKTModel,
    BKTParams,
    evaluate_three_models_on_skill,
    validate_probability,
)


def test_bkt_default_parameters_exact_math():
    model = BKTModel(BKTParams(p_l0=0.25, p_t=0.15, p_g=0.20, p_s=0.10))

    # P(Correct) = 0.25 * 0.90 + 0.75 * 0.20 = 0.375
    assert model.predict_correct(0.25) == pytest.approx(0.375, abs=1e-9)

    # Correct observation:
    # Posterior = (0.25 * 0.90) / 0.375 = 0.60
    # Next = 0.60 + 0.40 * 0.15 = 0.66
    step_c = model.step(0.25, 1)
    assert step_c.predicted_correct == pytest.approx(0.375, abs=1e-9)
    assert step_c.posterior_mastery == pytest.approx(0.60, abs=1e-9)
    assert step_c.mastery_after == pytest.approx(0.66, abs=1e-9)

    # Incorrect observation:
    # Posterior = (0.25 * 0.10) / (0.25 * 0.10 + 0.75 * 0.80) = 0.025 / 0.625 = 0.04
    # Next = 0.04 + 0.96 * 0.15 = 0.184
    step_i = model.step(0.25, 0)
    assert step_i.predicted_correct == pytest.approx(0.375, abs=1e-9)
    assert step_i.posterior_mastery == pytest.approx(0.04, abs=1e-9)
    assert step_i.mastery_after == pytest.approx(0.184, abs=1e-9)


def test_bkt_parameter_validation_and_zero_division_guard():
    with pytest.raises(ValueError):
        BKTParams(p_l0=-0.1)
    with pytest.raises(ValueError):
        BKTParams(p_t=1.2)
    with pytest.raises(ValueError):
        validate_probability(float("nan"), "test")
    with pytest.raises(ValueError):
        validate_probability(True, "bool")

    # Degenerate zero-denominator case: P(L)=1.0, P(S)=1.0, P(G)=0.0, Correct obs -> denom=0
    degenerate = BKTModel(BKTParams(p_l0=1.0, p_t=0.15, p_g=0.0, p_s=1.0))
    step = degenerate.step(1.0, 1)
    assert 0.0 <= step.posterior_mastery <= 1.0
    assert 0.0 <= step.mastery_after <= 1.0


def test_three_models_comparison_semantics():
    diag_obs = [1, 1, 0]
    prac_obs = [1, 0, 1]
    params = BKTParams(p_l0=0.25, p_t=0.15, p_g=0.20, p_s=0.10)

    res = evaluate_three_models_on_skill(diag_obs, prac_obs, params=params)

    # Model A skips diagnostic completely
    assert res["model_a"]["initial_mastery"] == pytest.approx(0.25)
    assert len(res["model_a"]["diagnostic_steps"]) == 0
    assert len(res["model_a"]["practice_steps"]) == 3

    # Model B processes 3 diagnostic items + 3 practice items
    assert len(res["model_b"]["diagnostic_steps"]) == 3
    assert len(res["model_b"]["practice_steps"]) == 3

    # Model C initializes via Laplace (2+1)/(3+2) = 0.60 and does NOT re-process diagnostic items
    assert res["model_c"]["initial_mastery"] == pytest.approx(0.60)
    assert len(res["model_c"]["diagnostic_steps"]) == 0
    assert len(res["model_c"]["practice_steps"]) == 3
    assert res["model_c"]["practice_steps"][0].mastery_before == pytest.approx(0.60)

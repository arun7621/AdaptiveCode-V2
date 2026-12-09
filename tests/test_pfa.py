import numpy as np
import pandas as pd
import pytest

from models.pfa import (
    PFAModel,
    build_pfa_feature_dataframe,
    compute_pfa_counts_from_sequence,
)


def test_pfa_counts_and_no_current_or_future_leakage():
    skills = ["G1", "G1", "G1", "G1"]
    obs_a = [1, 0, 1, 0]
    obs_b = [1, 0, 0, 1]  # Mutated at step 2 and 3

    s_a, f_a = compute_pfa_counts_from_sequence(skills, obs_a)
    s_b, f_b = compute_pfa_counts_from_sequence(skills, obs_b)

    assert s_a.tolist() == [0.0, 1.0, 1.0, 2.0]
    assert f_a.tolist() == [0.0, 0.0, 1.0, 1.0]
    # Steps 0, 1, 2 (up to and including mutated step 2) MUST have identical pre-observation features
    assert np.array_equal(s_a[:3], s_b[:3])
    assert np.array_equal(f_a[:3], f_b[:3])


def test_pfa_fit_predict_unseen_fallback_and_serialization(tmp_path):
    df_train = pd.DataFrame(
        [
            {"student_id": "S1", "skill": "G1", "correct": 1, "sequence_index": 1},
            {"student_id": "S1", "skill": "G1", "correct": 1, "sequence_index": 2},
            {"student_id": "S1", "skill": "G1", "correct": 0, "sequence_index": 3},
            {"student_id": "S2", "skill": "G1", "correct": 0, "sequence_index": 1},
            {"student_id": "S2", "skill": "G1", "correct": 1, "sequence_index": 2},
            {"student_id": "S2", "skill": "G2", "correct": 0, "sequence_index": 1},
            {"student_id": "S2", "skill": "G2", "correct": 0, "sequence_index": 2},
        ]
    )
    feat_train = build_pfa_feature_dataframe(df_train, sequence_scope="student_skill")
    model = PFAModel(c_reg=1.0, random_state=42).fit(feat_train)

    # Test unseen skill fallback and probability bounds
    df_eval = pd.DataFrame(
        [
            {"student_id": "S3", "skill": "G_UNSEEN", "correct": 1, "sequence_index": 1},
            {"student_id": "S3", "skill": "G_UNSEEN", "correct": 0, "sequence_index": 2},
        ]
    )
    feat_eval = build_pfa_feature_dataframe(df_eval, sequence_scope="student_skill")
    probs = model.predict_proba(feat_eval)
    assert len(probs) == 2
    assert np.all((probs >= 1e-6) & (probs <= 1.0 - 1e-6))
    assert model.unseen_skill_count_ == 2

    # Save & load round-trip
    ckpt = model.save(tmp_path / "pfa.json")
    loaded = PFAModel.load(ckpt)
    probs_loaded = loaded.predict_proba(feat_eval)
    assert np.allclose(probs, probs_loaded, atol=1e-12)
    assert loaded.count_parameters() == model.count_parameters()

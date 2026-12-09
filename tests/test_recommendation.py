import pytest

from models.recommendation import DifficultyPolicy, recommend_next_question


def _sample_bank():
    return [
        {"question_id": "L_E1", "topic": "Loops", "difficulty": "Easy"},
        {"question_id": "L_M1", "topic": "Loops", "difficulty": "Medium"},
        {"question_id": "L_H1", "topic": "Loops", "difficulty": "Hard"},
        {"question_id": "A_E1", "topic": "Arrays", "difficulty": "Easy"},
        {"question_id": "A_M1", "topic": "Arrays", "difficulty": "Medium"},
        {"question_id": "A_H1", "topic": "Arrays", "difficulty": "Hard"},
    ]


def test_difficulty_policy_boundaries():
    policy = DifficultyPolicy(easy_threshold=0.40, medium_threshold=0.75)
    assert policy.select_difficulty(0.39) == "Easy"
    assert policy.select_difficulty(0.40) == "Medium"
    assert policy.select_difficulty(0.74) == "Medium"
    assert policy.select_difficulty(0.75) == "Hard"


def test_recommend_weakest_topic_and_difficulty():
    masteries = {"Loops": 0.35, "Arrays": 0.80}
    rec = recommend_next_question(masteries, _sample_bank())
    assert rec.selected_topic == "Loops"
    assert rec.selected_difficulty == "Easy"
    assert rec.question["question_id"] == "L_E1"
    assert "35%" in rec.reason
    assert not rec.is_review_fallback


def test_recommend_avoids_attempted_and_handles_exhaustion():
    masteries = {"Loops": 0.35, "Arrays": 0.55}
    bank = _sample_bank()

    # L_E1 attempted -> falls back to unattempted Medium in Loops
    rec2 = recommend_next_question(masteries, bank, attempted_question_ids={"L_E1"})
    assert rec2.selected_topic == "Loops"
    assert rec2.selected_difficulty == "Medium"
    assert rec2.exhaustion_note is not None

    # All Loops attempted -> moves to next weakest (Arrays @ 0.55 -> Medium)
    rec3 = recommend_next_question(masteries, bank, attempted_question_ids={"L_E1", "L_M1", "L_H1"})
    assert rec3.selected_topic == "Arrays"
    assert rec3.selected_difficulty == "Medium"

    # Entire bank attempted -> enters review fallback avoiding recent_question_ids
    all_ids = {q["question_id"] for q in bank}
    rec4 = recommend_next_question(
        masteries,
        bank,
        recent_question_ids=["L_E1", "L_M1"],
        attempted_question_ids=all_ids,
    )
    assert rec4.is_review_fallback is True
    assert rec4.question["question_id"] not in {"L_E1", "L_M1"}

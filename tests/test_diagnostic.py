import pytest

from database.db import TOPICS
from models.diagnostic import compute_diagnostic_profile, laplace_diagnostic_mastery


def test_laplace_diagnostic_mastery():
    # (2 + 1) / (3 + 2) = 0.60
    assert laplace_diagnostic_mastery(2, 3) == pytest.approx(0.60, abs=1e-9)
    assert laplace_diagnostic_mastery(0, 3) == pytest.approx(0.20, abs=1e-9)
    assert laplace_diagnostic_mastery(3, 3) == pytest.approx(0.80, abs=1e-9)


def test_laplace_invalid_inputs():
    with pytest.raises(ValueError):
        laplace_diagnostic_mastery(-1, 3)
    with pytest.raises(ValueError):
        laplace_diagnostic_mastery(4, 3)
    with pytest.raises(ValueError):
        laplace_diagnostic_mastery(1, -2)


def test_compute_diagnostic_profile():
    responses = [
        {"topic": "Variables and Data Types", "is_correct": 1},
        {"topic": "Variables and Data Types", "is_correct": 1},
        {"topic": "Variables and Data Types", "is_correct": 1},
        {"topic": "Operators and Expressions", "is_correct": 1},
        {"topic": "Operators and Expressions", "is_correct": 1},
        {"topic": "Operators and Expressions", "is_correct": 0},
        {"topic": "Conditional Statements", "is_correct": 1},
        {"topic": "Conditional Statements", "is_correct": 0},
        {"topic": "Conditional Statements", "is_correct": 0},
        {"topic": "Loops", "is_correct": 0},
        {"topic": "Loops", "is_correct": 0},
        {"topic": "Loops", "is_correct": 0},
        {"topic": "Arrays", "is_correct": 1},
        {"topic": "Arrays", "is_correct": 1},
        {"topic": "Arrays", "is_correct": 0},
    ]
    profile = compute_diagnostic_profile(responses, TOPICS)
    assert profile.total_questions == 15
    assert profile.total_correct == 8
    assert profile.topic_summaries["Variables and Data Types"].initial_mastery == pytest.approx(0.80)
    assert profile.topic_summaries["Loops"].initial_mastery == pytest.approx(0.20)
    assert "Variables and Data Types" in profile.strengths
    assert "Loops" in profile.weaknesses
    assert profile.recommended_topics[0] == "Loops"

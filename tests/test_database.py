import pytest

from database.db import TOPICS, get_connection, init_db, validate_questions_csv
from services.analytics import get_dashboard_summary
from services.assessment import (
    DuplicateSubmissionError,
    get_diagnostic_results,
    get_next_diagnostic_question,
    get_or_start_diagnostic,
    get_recommended_practice_question,
    submit_diagnostic_answer,
    submit_practice_answer,
)
from services.authentication import (
    authenticate_student,
    ensure_demo_student,
    register_student,
    reset_demo_student_data,
)


@pytest.fixture()
def temp_db(tmp_path):
    db_file = tmp_path / "test_adaptive.db"
    init_db(db_path=db_file)
    return db_file


def test_question_bank_validation_and_load(temp_db):
    questions = validate_questions_csv()
    assert len(questions) >= 100
    diag = [q for q in questions if q["is_diagnostic"] == 1]
    prac = [q for q in questions if q["is_diagnostic"] == 0]
    assert len(diag) == 15
    assert len(prac) >= 85
    # Verify diagnostic and practice sets are disjoint
    assert set(q["question_id"] for q in diag).isdisjoint(q["question_id"] for q in prac)


def test_auth_isolation_and_demo_reset(temp_db):
    demo = ensure_demo_student(db_path=temp_db)
    s1 = register_student("arun_bt", "Kumar Arun", "arun@galgotias.edu", "Secret123", db_path=temp_db)
    s2 = register_student("jayesh_bt", "Jayesh Kumar", "jayesh@galgotias.edu", "Secret456", db_path=temp_db)

    assert authenticate_student("arun_bt", "Secret123", db_path=temp_db) is not None
    assert authenticate_student("arun_bt", "WrongPass", db_path=temp_db) is None

    # Non-demo student cannot be reset
    with pytest.raises(PermissionError):
        reset_demo_student_data(s1["id"], db_path=temp_db)

    # Demo student records practice, s1 stays untouched, demo reset leaves s1 intact
    rec_demo = get_recommended_practice_question(demo["id"], db_path=temp_db)
    submit_practice_answer(demo["id"], rec_demo.question["question_id"], "A", db_path=temp_db)

    rec_s1 = get_recommended_practice_question(s1["id"], db_path=temp_db)
    submit_practice_answer(s1["id"], rec_s1.question["question_id"], "B", db_path=temp_db)

    reset_demo_student_data(demo["id"], db_path=temp_db)
    demo_summary = get_dashboard_summary(demo["id"], db_path=temp_db)
    s1_summary = get_dashboard_summary(s1["id"], db_path=temp_db)
    s2_summary = get_dashboard_summary(s2["id"], db_path=temp_db)

    assert demo_summary["total_attempts"] == 0
    assert s1_summary["total_attempts"] == 1
    assert s2_summary["total_attempts"] == 0


def test_diagnostic_duplicate_prevention_and_persistence(temp_db):
    student = register_student("student_one", "Test Student", "test1@edu.in", "Password123", db_path=temp_db)
    assess = get_or_start_diagnostic(student["id"], db_path=temp_db)
    assert assess["status"] == "in_progress"

    conn = get_connection(temp_db)
    answer_key = {
        r["question_id"]: r["correct_option"]
        for r in conn.execute("SELECT question_id, correct_option FROM questions WHERE is_diagnostic = 1").fetchall()
    }
    conn.close()

    first_q = get_next_diagnostic_question(assess["assessment_id"], student["id"], db_path=temp_db)
    assert first_q is not None
    first_qid = first_q["question"]["question_id"]

    # Submit first answer
    submit_diagnostic_answer(
        assess["assessment_id"], student["id"], first_qid, answer_key[first_qid], db_path=temp_db
    )
    # Duplicate submission must fail
    with pytest.raises(DuplicateSubmissionError):
        submit_diagnostic_answer(
            assess["assessment_id"], student["id"], first_qid, answer_key[first_qid], db_path=temp_db
        )

    # Complete remaining 14 questions
    for _ in range(14):
        nxt = get_next_diagnostic_question(assess["assessment_id"], student["id"], db_path=temp_db)
        assert nxt is not None
        qid = nxt["question"]["question_id"]
        submit_diagnostic_answer(
            assess["assessment_id"], student["id"], qid, answer_key[qid], db_path=temp_db
        )

    results = get_diagnostic_results(student["id"], db_path=temp_db)
    assert results is not None
    assert results["profile"].total_correct == 15
    # With 3/3 correct per topic, Laplace P(L0) = (3+1)/(3+2) = 0.80
    for topic in TOPICS:
        assert results["profile"].topic_summaries[topic].initial_mastery == pytest.approx(0.80)

    # Practice step updates BKT and persists in fresh connection
    rec = get_recommended_practice_question(student["id"], db_path=temp_db)
    prac_res = submit_practice_answer(
        student["id"], rec.question["question_id"], rec.question["correct_option"], db_path=temp_db
    )
    assert prac_res["is_correct"] is True
    assert prac_res["model_updates"]["model_c"]["mastery_before"] == pytest.approx(0.80)

    summary_after = get_dashboard_summary(student["id"], db_path=temp_db)
    assert summary_after["total_attempts"] == 16
    assert summary_after["diagnostic_status"]["status"] == "completed"

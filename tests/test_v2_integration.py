from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from database.db import TOPICS, get_connection, init_db
from models.bkt import BKTParams
from models.diagnostic import laplace_diagnostic_mastery
from models.enhanced_diagnostic import model_d_initial_mastery, model_e_initial_mastery
from services.analytics import get_analytics_data, get_dashboard_summary
from services.assessment import (
    ensure_student_all_models_initialized,
    get_all_models_masteries,
    get_diagnostic_results,
    get_next_diagnostic_question,
    get_or_start_diagnostic,
    get_recommended_practice_question,
    seed_demo_scripted_profile,
    submit_diagnostic_answer,
    submit_practice_answer,
)
from services.authentication import (
    ensure_demo_student,
    get_student_active_model,
    hash_password,
    register_student,
    reset_demo_student_data,
    set_student_active_model,
    utc_now_iso,
)
from services.live_models import (
    JAVA_TOPIC_VALIDATION_DISCLOSURE,
    LIVE_MODEL_KEYS,
    get_codeworkout_f19_global_reference_config,
    get_demonstration_global_config,
)
from services.research_loader import (
    CODEWORKOUT_DATASET_CATALOG,
    filter_benchmark_metrics,
    get_benchmark_csv,
    get_benchmark_json,
    get_processed_dataset,
    list_available_figures,
)


def _create_legacy_v1_db(db_path: Path) -> None:
    """Create a synthetic legacy V1 SQLite database containing only Models A-C."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            password_salt TEXT NOT NULL,
            is_demo INTEGER NOT NULL DEFAULT 0 CHECK(is_demo IN (0, 1)),
            created_at TEXT NOT NULL,
            last_login_at TEXT
        );
        CREATE TABLE questions (
            question_id TEXT PRIMARY KEY,
            topic TEXT NOT NULL,
            difficulty TEXT NOT NULL,
            question_type TEXT NOT NULL,
            is_diagnostic INTEGER NOT NULL,
            question_text TEXT NOT NULL,
            code_snippet TEXT NOT NULL DEFAULT '',
            option_a TEXT NOT NULL,
            option_b TEXT NOT NULL,
            option_c TEXT NOT NULL,
            option_d TEXT NOT NULL,
            correct_option TEXT NOT NULL,
            explanation TEXT NOT NULL
        );
        CREATE TABLE learning_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
            session_type TEXT NOT NULL,
            started_at TEXT NOT NULL,
            ended_at TEXT
        );
        CREATE TABLE diagnostic_assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
            session_id INTEGER REFERENCES learning_sessions(id) ON DELETE SET NULL,
            status TEXT NOT NULL,
            question_order_json TEXT NOT NULL,
            total_questions INTEGER NOT NULL DEFAULT 15,
            correct_count INTEGER NOT NULL DEFAULT 0,
            started_at TEXT NOT NULL,
            completed_at TEXT
        );
        CREATE TABLE diagnostic_responses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            assessment_id INTEGER NOT NULL REFERENCES diagnostic_assessments(id) ON DELETE CASCADE,
            student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
            question_id TEXT NOT NULL REFERENCES questions(question_id),
            topic TEXT NOT NULL,
            selected_option TEXT NOT NULL,
            is_correct INTEGER NOT NULL,
            sequence_index INTEGER NOT NULL,
            answered_at TEXT NOT NULL
        );
        CREATE TABLE practice_responses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
            session_id INTEGER REFERENCES learning_sessions(id) ON DELETE SET NULL,
            question_id TEXT NOT NULL REFERENCES questions(question_id),
            topic TEXT NOT NULL,
            difficulty TEXT NOT NULL,
            selected_option TEXT NOT NULL,
            is_correct INTEGER NOT NULL,
            recommended_reason TEXT NOT NULL DEFAULT '',
            attempt_number INTEGER NOT NULL DEFAULT 1,
            answered_at TEXT NOT NULL
        );
        CREATE TABLE skill_mastery (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
            model_name TEXT NOT NULL CHECK(model_name IN ('model_a', 'model_b', 'model_c')),
            topic TEXT NOT NULL,
            diagnostic_initial_mastery REAL,
            current_mastery REAL NOT NULL,
            attempts_count INTEGER NOT NULL DEFAULT 0,
            correct_count INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            UNIQUE(student_id, model_name, topic)
        );
        CREATE TABLE mastery_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
            model_name TEXT NOT NULL CHECK(model_name IN ('model_a', 'model_b', 'model_c')),
            topic TEXT NOT NULL,
            phase TEXT NOT NULL,
            question_id TEXT,
            step_index INTEGER NOT NULL,
            mastery_before REAL NOT NULL,
            mastery_after REAL NOT NULL,
            observed_correct INTEGER,
            recorded_at TEXT NOT NULL
        );
        CREATE TABLE model_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
            model_name TEXT NOT NULL CHECK(model_name IN ('model_a', 'model_b', 'model_c')),
            topic TEXT NOT NULL,
            phase TEXT NOT NULL,
            question_id TEXT NOT NULL,
            predicted_correct_prob REAL NOT NULL,
            actual_correct INTEGER NOT NULL,
            mastery_before REAL NOT NULL,
            mastery_after REAL NOT NULL,
            recorded_at TEXT NOT NULL
        );
        """
    )
    conn.close()


def test_safe_v1_to_v2_migration_and_state_reconstruction(tmp_path):
    legacy_db = tmp_path / "legacy_v1.db"
    _create_legacy_v1_db(legacy_db)

    # Seed legacy V1 data: 1 student with A-C skill_mastery + 1 practice response
    pwd_h, pwd_s = hash_password("Legacy123")
    now = utc_now_iso()
    conn = sqlite3.connect(str(legacy_db))
    conn.execute(
        "INSERT INTO students (id, username, full_name, email, password_hash, password_salt, is_demo, created_at) "
        "VALUES (1, 'legacy_user', 'Legacy User', 'legacy@edu.in', ?, ?, 0, ?)",
        (pwd_h, pwd_s, now),
    )
    conn.execute(
        "INSERT INTO questions (question_id, topic, difficulty, question_type, is_diagnostic, question_text, option_a, option_b, option_c, option_d, correct_option, explanation) "
        "VALUES ('LP1', 'Loops', 'Easy', 'Conceptual', 0, 'Q?', 'A', 'B', 'C', 'D', 'A', 'Exp')"
    )
    conn.execute(
        "INSERT INTO practice_responses (student_id, question_id, topic, difficulty, selected_option, is_correct, recommended_reason, attempt_number, answered_at) "
        "VALUES (1, 'LP1', 'Loops', 'Easy', 'A', 1, 'Legacy V1 rec', 1, ?)",
        (now,),
    )
    for m in ("model_a", "model_b", "model_c"):
        for t in TOPICS:
            conn.execute(
                "INSERT INTO skill_mastery (student_id, model_name, topic, diagnostic_initial_mastery, current_mastery, attempts_count, correct_count, updated_at) "
                "VALUES (1, ?, ?, NULL, 0.42, 1, 1, ?)",
                (m, t, now),
            )
    conn.commit()
    conn.close()

    # Run V2 migration via init_db (must preserve legacy rows and create backup)
    init_db(db_path=legacy_db)
    assert (tmp_path / "legacy_v1.db.bak_v1_to_v2").exists()

    reconstructed = ensure_student_all_models_initialized(1, db_path=legacy_db)
    assert set(reconstructed) == {"model_d", "model_e"}

    conn = get_connection(legacy_db)
    try:
        # Legacy model_c value must remain preserved verbatim at 0.42
        mc_val = conn.execute(
            "SELECT current_mastery FROM skill_mastery WHERE student_id = 1 AND model_name = 'model_c' AND topic = 'Loops'"
        ).fetchone()["current_mastery"]
        assert mc_val == pytest.approx(0.42)

        # Practice row gets safe historical default recommended_model='model_c'
        rec_m = conn.execute("SELECT recommended_model FROM practice_responses WHERE student_id = 1").fetchone()["recommended_model"]
        assert rec_m == "model_c"
        assert conn.execute("PRAGMA foreign_key_check;").fetchall() == []
    finally:
        conn.close()


def test_five_model_persistence_switching_and_diagnostic_initialization(tmp_path):
    db_file = tmp_path / "v2_live.db"
    init_db(db_path=db_file)
    stu = register_student("jayesh_test", "Jayesh Kumar", "jayesh@edu.in", "Pass1234", db_path=db_file)
    sid = stu["id"]

    assert get_student_active_model(sid, db_path=db_file) == "model_b"

    assess = get_or_start_diagnostic(sid, db_path=db_file)
    conn = get_connection(db_file)
    key = {r["question_id"]: (r["correct_option"], r["topic"]) for r in conn.execute("SELECT question_id, topic, correct_option FROM questions WHERE is_diagnostic = 1").fetchall()}
    conn.close()

    # Answer Loops wrong (0/3) and all others right (3/3) to force strong model divergence
    for _ in range(15):
        nxt = get_next_diagnostic_question(assess["assessment_id"], sid, db_path=db_file)
        qid = nxt["question"]["question_id"]
        corr, top = key[qid]
        opt = next(o for o in ("A", "B", "C", "D") if o != corr) if top == "Loops" else corr
        submit_diagnostic_answer(assess["assessment_id"], sid, qid, opt, db_path=db_file)

    diag_res = get_diagnostic_results(sid, db_path=db_file)
    init_all = diag_res["initial_masteries_all_models"]
    cfg = get_demonstration_global_config()

    assert init_all["model_a"]["Loops"] == pytest.approx(0.25)
    assert init_all["model_c"]["Loops"] == pytest.approx(laplace_diagnostic_mastery(0, 3))
    assert init_all["model_d"]["Loops"] == pytest.approx(model_d_initial_mastery(0, 3, mu=cfg.mu_global, kappa=cfg.kappa_d))
    assert init_all["model_e"]["Loops"] == pytest.approx(
        model_e_initial_mastery([0, 0, 0], mu_q=cfg.mu_q_global, bkt_params=cfg.bkt_params, kappa=cfg.kappa_e, weight=cfg.weight_e).initial_mastery
    )

    # Submit practice under Model B, then switch to Model E without duplicate updates
    rec_b = get_recommended_practice_question(sid, model_name="model_b", db_path=db_file)
    res_p = submit_practice_answer(sid, rec_b.question["question_id"], rec_b.question["correct_option"], recommended_model="model_b", db_path=db_file)
    assert set(res_p["model_updates"].keys()) == set(LIVE_MODEL_KEYS)

    analytics_before = get_analytics_data(sid, db_path=db_file)
    n_hist_before = len(analytics_before["history_df"])
    n_prac_before = len(analytics_before["practice_df"])

    set_student_active_model(sid, "model_e", db_path=db_file)
    assert get_student_active_model(sid, db_path=db_file) == "model_e"
    rec_e = get_recommended_practice_question(sid, db_path=db_file)
    assert rec_e.question["question_id"] != rec_b.question["question_id"]

    analytics_after = get_analytics_data(sid, db_path=db_file)
    assert len(analytics_after["history_df"]) == n_hist_before
    assert len(analytics_after["practice_df"]) == n_prac_before
    assert analytics_after["practice_df"]["recommended_model"].iloc[0] == "model_b"


def test_demo_scripted_profile_safety_and_student_isolation(tmp_path):
    db_file = tmp_path / "demo_safety.db"
    init_db(db_path=db_file)
    demo = ensure_demo_student(db_path=db_file)
    real_user = register_student("arun_real", "Kumar Arun", "arun_r@edu.in", "Secret12", db_path=db_file)

    with pytest.raises(PermissionError):
        seed_demo_scripted_profile(real_user["id"], db_path=db_file)

    seed_demo_scripted_profile(demo["id"], active_model="model_e", db_path=db_file)
    demo_sum = get_dashboard_summary(demo["id"], db_path=db_file)
    real_sum = get_dashboard_summary(real_user["id"], db_path=db_file)

    assert demo_sum["diagnostic_status"]["status"] == "completed"
    assert demo_sum["practice_attempts"] == 6
    assert real_sum["total_attempts"] == 0

    reset_demo_student_data(demo["id"], db_path=db_file)
    assert get_dashboard_summary(demo["id"], db_path=db_file)["total_attempts"] == 0


def test_parameter_source_disclosures_and_research_loaders(tmp_path):
    demo_cfg = get_demonstration_global_config()
    f19_cfg = get_codeworkout_f19_global_reference_config()
    assert "demonstration" in demo_cfg.parameter_source_note.lower()
    assert "global" in f19_cfg.parameter_source_note.lower()
    assert "NOT been empirically validated" in JAVA_TOPIC_VALIDATION_DISCLOSURE
    assert "NEVER mapped" in JAVA_TOPIC_VALIDATION_DISCLOSURE

    # Missing directory returns None gracefully without raising
    assert get_benchmark_json("frozen_protocol.json", base_dir=str(tmp_path / "missing")) is None
    assert get_benchmark_csv("aggregated_metrics.csv", base_dir=str(tmp_path / "missing")) is None

    # Existing benchmark files & filtering
    agg_df = get_benchmark_csv("aggregated_metrics.csv")
    assert agg_df is not None and not agg_df.empty
    f19_n3 = filter_benchmark_metrics(
        agg_df,
        experiment_id="EXP_B_F19_WITHIN",
        diagnostic_length=3,
        horizon_mode="immediate_post_diag",
    )
    assert len(f19_n3) == 8

    # Primary statistical interpretation check from saved CSV
    tests_df = get_benchmark_csv("paired_statistical_tests.csv")
    prim = tests_df[tests_df["is_primary_hypothesis"] == True].iloc[0]
    assert int(prim["n_students"]) == 76
    assert int(prim["n_unique_targets"]) == 2515
    assert float(prim["permutation_p_value"]) > 0.05

    # Processed dataset explorer catalog & figures check (CodeWorkout CSVs omitted on public cloud deploy)
    assert len(CODEWORKOUT_DATASET_CATALOG) == 4
    s19_first = get_processed_dataset("Spring 2019 — First Attempts")
    assert s19_first is None or len(s19_first) == 16179
    figs = list_available_figures()
    assert len(figs) == 12
    assert all(f["exists"] for f in figs)

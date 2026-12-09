from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from database.db import TOPICS, get_connection, transaction
from models.bkt import BKTModel, BKTParams, DEFAULT_P_L0
from models.diagnostic import compute_diagnostic_profile, laplace_diagnostic_mastery
from models.enhanced_diagnostic import (
    DEFAULT_EPSILON,
    model_d_initial_mastery,
    model_e_initial_mastery,
)
from models.recommendation import DifficultyPolicy, RecommendationResult, recommend_next_question
from services.authentication import (
    get_student_active_model,
    reset_demo_student_data,
    set_student_active_model,
    utc_now_iso,
)
from services.live_models import (
    DEFAULT_ACTIVE_MODEL,
    LIVE_MODEL_KEYS,
    LiveModelConfig,
    get_demonstration_global_config,
)


class DuplicateSubmissionError(ValueError):
    """Raised when a duplicate diagnostic response is submitted for the same question."""


def _row_to_question(row: Any) -> dict[str, Any]:
    return {
        "question_id": str(row["question_id"]),
        "topic": str(row["topic"]),
        "difficulty": str(row["difficulty"]),
        "question_type": str(row["question_type"]),
        "is_diagnostic": int(row["is_diagnostic"]),
        "question_text": str(row["question_text"]),
        "code_snippet": str(row["code_snippet"] or ""),
        "option_a": str(row["option_a"]),
        "option_b": str(row["option_b"]),
        "option_c": str(row["option_c"]),
        "option_d": str(row["option_d"]),
        "correct_option": str(row["correct_option"]),
        "explanation": str(row["explanation"]),
    }


def _build_interleaved_diagnostic_order(conn: Any, seed: int | None = None) -> list[str]:
    """Select all 15 diagnostic questions (3 per topic) interleaved across topics."""
    by_topic: dict[str, list[str]] = {t: [] for t in TOPICS}
    rows = conn.execute(
        "SELECT question_id, topic FROM questions WHERE is_diagnostic = 1 ORDER BY question_id"
    ).fetchall()
    for r in rows:
        if r["topic"] in by_topic:
            by_topic[r["topic"]].append(str(r["question_id"]))

    rng = random.Random(seed)
    for t in TOPICS:
        rng.shuffle(by_topic[t])

    ordered: list[str] = []
    max_len = max((len(v) for v in by_topic.values()), default=0)
    for i in range(max_len):
        for t in TOPICS:
            if i < len(by_topic[t]):
                ordered.append(by_topic[t][i])
    return ordered


def _next_step_index(conn: Any, student_id: int, model_name: str, topic: str) -> int:
    row = conn.execute(
        """
        SELECT COALESCE(MAX(step_index), 0) AS max_idx
        FROM mastery_history
        WHERE student_id = ? AND model_name = ? AND topic = ?
        """,
        (student_id, model_name, topic),
    ).fetchone()
    return int(row["max_idx"]) + 1


def ensure_student_all_models_initialized(
    student_id: int,
    live_config: LiveModelConfig | None = None,
    db_path: str | Path | None = None,
) -> list[str]:
    """
    Safely reconstruct missing BKT model states (e.g., Model D and Model E for legacy V1 accounts)
    strictly from the student's existing chronological diagnostic and practice history.
    Never modifies or deletes existing model rows (`model_a`..`model_c`).
    Returns list of newly reconstructed model keys.
    """
    cfg = live_config if live_config is not None else get_demonstration_global_config()
    bkt = BKTModel(cfg.bkt_params)

    with transaction(db_path) as conn:
        existing_rows = conn.execute(
            "SELECT DISTINCT model_name FROM skill_mastery WHERE student_id = ?",
            (student_id,),
        ).fetchall()
        existing_models = {str(r["model_name"]) for r in existing_rows}
        missing_models = [m for m in LIVE_MODEL_KEYS if m not in existing_models]
        if not missing_models:
            return []

        now_iso = utc_now_iso()
        # Fetch latest completed diagnostic assessment (if any)
        completed_assess = conn.execute(
            """
            SELECT id FROM diagnostic_assessments
            WHERE student_id = ? AND status = 'completed'
            ORDER BY id DESC LIMIT 1
            """,
            (student_id,),
        ).fetchone()
        diag_by_topic: dict[str, list[int]] = {t: [] for t in TOPICS}
        if completed_assess is not None:
            d_rows = conn.execute(
                """
                SELECT topic, is_correct FROM diagnostic_responses
                WHERE assessment_id = ?
                ORDER BY sequence_index ASC
                """,
                (completed_assess["id"],),
            ).fetchall()
            for r in d_rows:
                t = str(r["topic"])
                if t in diag_by_topic:
                    diag_by_topic[t].append(int(r["is_correct"]))
        else:
            # Also check partial diagnostic responses for Model B if needed
            d_rows = conn.execute(
                """
                SELECT topic, is_correct FROM diagnostic_responses
                WHERE student_id = ?
                ORDER BY id ASC
                """,
                (student_id,),
            ).fetchall()
            for r in d_rows:
                t = str(r["topic"])
                if t in diag_by_topic:
                    diag_by_topic[t].append(int(r["is_correct"]))

        prac_rows = conn.execute(
            """
            SELECT question_id, topic, is_correct, answered_at
            FROM practice_responses
            WHERE student_id = ?
            ORDER BY id ASC
            """,
            (student_id,),
        ).fetchall()
        prac_by_topic: dict[str, list[Any]] = {t: [] for t in TOPICS}
        for pr in prac_rows:
            t = str(pr["topic"])
            if t in prac_by_topic:
                prac_by_topic[t].append(pr)

        for model_name in missing_models:
            for topic in TOPICS:
                diag_obs = diag_by_topic[topic]
                step_idx = 0

                if model_name == "model_a":
                    cur_m = bkt.params.p_l0
                    diag_init = None
                    conn.execute(
                        """
                        INSERT INTO mastery_history (
                            student_id, model_name, topic, phase, question_id,
                            step_index, mastery_before, mastery_after, observed_correct, recorded_at
                        ) VALUES (?, 'model_a', ?, 'initial', NULL, 0, ?, ?, NULL, ?)
                        """,
                        (student_id, topic, cur_m, cur_m, now_iso),
                    )
                elif model_name == "model_b":
                    cur_m = bkt.params.p_l0
                    diag_init = None
                    conn.execute(
                        """
                        INSERT INTO mastery_history (
                            student_id, model_name, topic, phase, question_id,
                            step_index, mastery_before, mastery_after, observed_correct, recorded_at
                        ) VALUES (?, 'model_b', ?, 'initial', NULL, 0, ?, ?, NULL, ?)
                        """,
                        (student_id, topic, cur_m, cur_m, now_iso),
                    )
                    for obs in diag_obs:
                        step_idx += 1
                        st = bkt.step(cur_m, obs)
                        conn.execute(
                            """
                            INSERT INTO mastery_history (
                                student_id, model_name, topic, phase, question_id,
                                step_index, mastery_before, mastery_after, observed_correct, recorded_at
                            ) VALUES (?, 'model_b', ?, 'diagnostic', NULL, ?, ?, ?, ?, ?)
                            """,
                            (student_id, topic, step_idx, st.mastery_before, st.mastery_after, obs, now_iso),
                        )
                        cur_m = st.mastery_after
                elif model_name == "model_c":
                    if completed_assess is not None and diag_obs:
                        cur_m = laplace_diagnostic_mastery(sum(diag_obs), len(diag_obs))
                        diag_init = cur_m
                    else:
                        cur_m = bkt.params.p_l0
                        diag_init = None
                    conn.execute(
                        """
                        INSERT INTO mastery_history (
                            student_id, model_name, topic, phase, question_id,
                            step_index, mastery_before, mastery_after, observed_correct, recorded_at
                        ) VALUES (?, 'model_c', ?, 'initial', NULL, 0, ?, ?, NULL, ?)
                        """,
                        (student_id, topic, bkt.params.p_l0, cur_m, now_iso),
                    )
                elif model_name == "model_d":
                    if completed_assess is not None and diag_obs:
                        cur_m = model_d_initial_mastery(
                            sum(diag_obs), len(diag_obs), mu=cfg.mu_global, kappa=cfg.kappa_d
                        )
                        diag_init = cur_m
                    else:
                        cur_m = bkt.params.p_l0
                        diag_init = None
                    conn.execute(
                        """
                        INSERT INTO mastery_history (
                            student_id, model_name, topic, phase, question_id,
                            step_index, mastery_before, mastery_after, observed_correct, recorded_at
                        ) VALUES (?, 'model_d', ?, 'initial', NULL, 0, ?, ?, NULL, ?)
                        """,
                        (student_id, topic, bkt.params.p_l0, cur_m, now_iso),
                    )
                else:  # model_e
                    if completed_assess is not None and diag_obs:
                        e_init = model_e_initial_mastery(
                            diag_obs=diag_obs,
                            mu_q=cfg.mu_q_global,
                            bkt_params=bkt.params,
                            kappa=cfg.kappa_e,
                            weight=cfg.weight_e,
                            epsilon=DEFAULT_EPSILON,
                        )
                        cur_m = e_init.initial_mastery
                        diag_init = cur_m
                    else:
                        cur_m = bkt.params.p_l0
                        diag_init = None
                    conn.execute(
                        """
                        INSERT INTO mastery_history (
                            student_id, model_name, topic, phase, question_id,
                            step_index, mastery_before, mastery_after, observed_correct, recorded_at
                        ) VALUES (?, 'model_e', ?, 'initial', NULL, 0, ?, ?, NULL, ?)
                        """,
                        (student_id, topic, bkt.params.p_l0, cur_m, now_iso),
                    )

                attempts = 0
                corrects = 0
                for pr in prac_by_topic[topic]:
                    obs = int(pr["is_correct"])
                    qid = str(pr["question_id"])
                    ts = str(pr["answered_at"])
                    st = bkt.step(cur_m, obs)
                    step_idx += 1
                    attempts += 1
                    corrects += obs
                    conn.execute(
                        """
                        INSERT INTO mastery_history (
                            student_id, model_name, topic, phase, question_id,
                            step_index, mastery_before, mastery_after, observed_correct, recorded_at
                        ) VALUES (?, ?, ?, 'practice', ?, ?, ?, ?, ?, ?)
                        """,
                        (student_id, model_name, topic, qid, step_idx, st.mastery_before, st.mastery_after, obs, ts),
                    )
                    conn.execute(
                        """
                        INSERT INTO model_predictions (
                            student_id, model_name, topic, phase, question_id,
                            predicted_correct_prob, actual_correct, mastery_before, mastery_after, recorded_at
                        ) VALUES (?, ?, ?, 'practice', ?, ?, ?, ?, ?, ?)
                        """,
                        (student_id, model_name, topic, qid, st.predicted_correct, obs, st.mastery_before, st.mastery_after, ts),
                    )
                    cur_m = st.mastery_after

                conn.execute(
                    """
                    INSERT INTO skill_mastery (
                        student_id, model_name, topic, diagnostic_initial_mastery,
                        current_mastery, attempts_count, correct_count, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (student_id, model_name, topic, diag_init, cur_m, attempts, corrects, now_iso),
                )

    return missing_models


def get_diagnostic_status(student_id: int, db_path: str | Path | None = None) -> dict[str, Any]:
    """Return the student's latest diagnostic assessment status and summary."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT * FROM diagnostic_assessments
            WHERE student_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (student_id,),
        ).fetchone()
        if row is None:
            return {
                "status": "not_started",
                "assessment_id": None,
                "answered_count": 0,
                "total_questions": 15,
                "correct_count": 0,
            }

        answered = conn.execute(
            "SELECT COUNT(*) AS cnt FROM diagnostic_responses WHERE assessment_id = ?",
            (row["id"],),
        ).fetchone()["cnt"]
        return {
            "status": str(row["status"]),
            "assessment_id": int(row["id"]),
            "answered_count": int(answered),
            "total_questions": int(row["total_questions"]),
            "correct_count": int(row["correct_count"]),
            "started_at": str(row["started_at"]),
            "completed_at": row["completed_at"],
            "question_order": json.loads(row["question_order_json"]),
        }
    finally:
        conn.close()


def get_or_start_diagnostic(student_id: int, db_path: str | Path | None = None) -> dict[str, Any]:
    """Resume an existing diagnostic assessment or initialize a new 15-question assessment."""
    status = get_diagnostic_status(student_id, db_path=db_path)
    if status["status"] in ("in_progress", "completed"):
        return status

    now_iso = utc_now_iso()
    with transaction(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM diagnostic_assessments WHERE student_id = ? ORDER BY id DESC LIMIT 1",
            (student_id,),
        ).fetchone()
        if existing is not None:
            answered = conn.execute(
                "SELECT COUNT(*) AS cnt FROM diagnostic_responses WHERE assessment_id = ?",
                (existing["id"],),
            ).fetchone()["cnt"]
            return {
                "status": str(existing["status"]),
                "assessment_id": int(existing["id"]),
                "answered_count": int(answered),
                "total_questions": int(existing["total_questions"]),
                "correct_count": int(existing["correct_count"]),
                "started_at": str(existing["started_at"]),
                "completed_at": existing["completed_at"],
                "question_order": json.loads(existing["question_order_json"]),
            }

        cur_sess = conn.execute(
            """
            INSERT INTO learning_sessions (student_id, session_type, started_at, ended_at)
            VALUES (?, 'diagnostic', ?, NULL)
            """,
            (student_id, now_iso),
        )
        session_id = int(cur_sess.lastrowid)

        question_order = _build_interleaved_diagnostic_order(conn, seed=student_id * 101 + 7)
        cur_assess = conn.execute(
            """
            INSERT INTO diagnostic_assessments (
                student_id, session_id, status, question_order_json,
                total_questions, correct_count, started_at, completed_at
            ) VALUES (?, ?, 'in_progress', ?, ?, 0, ?, NULL)
            """,
            (student_id, session_id, json.dumps(question_order), len(question_order), now_iso),
        )
        return {
            "status": "in_progress",
            "assessment_id": int(cur_assess.lastrowid),
            "answered_count": 0,
            "total_questions": len(question_order),
            "correct_count": 0,
            "started_at": now_iso,
            "completed_at": None,
            "question_order": question_order,
        }


def get_next_diagnostic_question(
    assessment_id: int,
    student_id: int,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return the next unanswered diagnostic question and progress position, or None if done."""
    conn = get_connection(db_path)
    try:
        assess = conn.execute(
            "SELECT * FROM diagnostic_assessments WHERE id = ? AND student_id = ?",
            (assessment_id, student_id),
        ).fetchone()
        if assess is None or assess["status"] == "completed":
            return None

        order = json.loads(assess["question_order_json"])
        answered_rows = conn.execute(
            "SELECT question_id FROM diagnostic_responses WHERE assessment_id = ?",
            (assessment_id,),
        ).fetchall()
        answered_ids = {str(r["question_id"]) for r in answered_rows}

        for idx, qid in enumerate(order):
            if qid not in answered_ids:
                qrow = conn.execute(
                    "SELECT * FROM questions WHERE question_id = ?",
                    (qid,),
                ).fetchone()
                if qrow is None:
                    continue
                qdict = _row_to_question(qrow)
                return {
                    "question": {
                        k: v for k, v in qdict.items() if k not in ("correct_option", "explanation")
                    },
                    "current_number": len(answered_ids) + 1,
                    "total_questions": len(order),
                    "sequence_index": idx + 1,
                }
        return None
    finally:
        conn.close()


def submit_diagnostic_answer(
    assessment_id: int,
    student_id: int,
    question_id: str,
    selected_option: str,
    params: BKTParams | None = None,
    live_config: LiveModelConfig | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Save a single diagnostic response without revealing the answer prematurely.
    - Model B updates sequentially via conventional BKT during diagnostic items.
    - Model A ignores diagnostic items and remains at P(L0).
    - Models C, D, and E initialize per-topic mastery once all diagnostic items complete
      (and never re-process diagnostic items via sequential BKT afterwards).
    """
    choice = selected_option.strip().upper()
    if choice not in ("A", "B", "C", "D"):
        raise ValueError(f"Invalid option '{selected_option}'. Must be A, B, C, or D.")

    cfg = live_config if live_config is not None else get_demonstration_global_config()
    used_params = params if params is not None else cfg.bkt_params
    bkt = BKTModel(used_params)
    now_iso = utc_now_iso()

    ensure_student_all_models_initialized(student_id, live_config=cfg, db_path=db_path)

    with transaction(db_path) as conn:
        assess = conn.execute(
            "SELECT * FROM diagnostic_assessments WHERE id = ? AND student_id = ?",
            (assessment_id, student_id),
        ).fetchone()
        if assess is None:
            raise ValueError("Diagnostic assessment not found for this student.")
        if assess["status"] == "completed":
            raise DuplicateSubmissionError("This diagnostic assessment has already been completed.")

        duplicate = conn.execute(
            "SELECT id FROM diagnostic_responses WHERE assessment_id = ? AND question_id = ?",
            (assessment_id, question_id),
        ).fetchone()
        if duplicate is not None:
            raise DuplicateSubmissionError(
                f"Question {question_id} has already been submitted in this diagnostic assessment."
            )

        qrow = conn.execute("SELECT * FROM questions WHERE question_id = ?", (question_id,)).fetchone()
        if qrow is None or int(qrow["is_diagnostic"]) != 1:
            raise ValueError(f"Invalid diagnostic question_id '{question_id}'.")

        topic = str(qrow["topic"])
        is_correct = 1 if choice == str(qrow["correct_option"]).upper() else 0

        existing_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM diagnostic_responses WHERE assessment_id = ?",
            (assessment_id,),
        ).fetchone()["cnt"]
        seq_idx = int(existing_count) + 1

        conn.execute(
            """
            INSERT INTO diagnostic_responses (
                assessment_id, student_id, question_id, topic,
                selected_option, is_correct, sequence_index, answered_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (assessment_id, student_id, question_id, topic, choice, is_correct, seq_idx, now_iso),
        )

        # Model B: conventional BKT update on diagnostic response
        mb_row = conn.execute(
            """
            SELECT current_mastery FROM skill_mastery
            WHERE student_id = ? AND model_name = 'model_b' AND topic = ?
            """,
            (student_id, topic),
        ).fetchone()
        mb_before = float(mb_row["current_mastery"]) if mb_row else bkt.params.p_l0
        mb_step = bkt.step(mb_before, is_correct)
        mb_step_idx = _next_step_index(conn, student_id, "model_b", topic)

        conn.execute(
            """
            UPDATE skill_mastery
            SET current_mastery = ?, attempts_count = attempts_count + 1,
                correct_count = correct_count + ?, updated_at = ?
            WHERE student_id = ? AND model_name = 'model_b' AND topic = ?
            """,
            (mb_step.mastery_after, is_correct, now_iso, student_id, topic),
        )
        conn.execute(
            """
            INSERT INTO mastery_history (
                student_id, model_name, topic, phase, question_id,
                step_index, mastery_before, mastery_after, observed_correct, recorded_at
            ) VALUES (?, 'model_b', ?, 'diagnostic', ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                topic,
                question_id,
                mb_step_idx,
                mb_step.mastery_before,
                mb_step.mastery_after,
                is_correct,
                now_iso,
            ),
        )
        conn.execute(
            """
            INSERT INTO model_predictions (
                student_id, model_name, topic, phase, question_id,
                predicted_correct_prob, actual_correct, mastery_before, mastery_after, recorded_at
            ) VALUES (?, 'model_b', ?, 'diagnostic', ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                topic,
                question_id,
                mb_step.predicted_correct,
                is_correct,
                mb_step.mastery_before,
                mb_step.mastery_after,
                now_iso,
            ),
        )

        total_expected = int(assess["total_questions"])
        is_completed = seq_idx >= total_expected

        if is_completed:
            all_diag_resps = conn.execute(
                """
                SELECT topic, is_correct FROM diagnostic_responses
                WHERE assessment_id = ?
                ORDER BY sequence_index ASC
                """,
                (assessment_id,),
            ).fetchall()
            total_correct = sum(int(r["is_correct"]) for r in all_diag_resps)

            conn.execute(
                """
                UPDATE diagnostic_assessments
                SET status = 'completed', correct_count = ?, completed_at = ?
                WHERE id = ?
                """,
                (total_correct, now_iso, assessment_id),
            )
            if assess["session_id"] is not None:
                conn.execute(
                    "UPDATE learning_sessions SET ended_at = ? WHERE id = ?",
                    (now_iso, assess["session_id"]),
                )

            topic_obs_map: dict[str, list[int]] = {t: [] for t in TOPICS}
            for r in all_diag_resps:
                t = str(r["topic"])
                if t in topic_obs_map:
                    topic_obs_map[t].append(int(r["is_correct"]))

            for t in TOPICS:
                obs_list = topic_obs_map[t]
                c = sum(obs_list)
                tot = len(obs_list)

                # Also record Model A & B initial post-diagnostic snapshots cleanly
                conn.execute(
                    """
                    UPDATE skill_mastery
                    SET diagnostic_initial_mastery = current_mastery, updated_at = ?
                    WHERE student_id = ? AND model_name IN ('model_a', 'model_b') AND topic = ?
                    """,
                    (now_iso, student_id, t),
                )

                # Model C: Laplace initialization
                m_c = laplace_diagnostic_mastery(c, tot)
                # Model D: Population-informed shrinkage heuristic (global mu)
                m_d = model_d_initial_mastery(c, tot, mu=cfg.mu_global, kappa=cfg.kappa_d)
                # Model E: Reliability-weighted emission-adjusted blend (global mu_q)
                m_e = model_e_initial_mastery(
                    diag_obs=obs_list,
                    mu_q=cfg.mu_q_global,
                    bkt_params=bkt.params,
                    kappa=cfg.kappa_e,
                    weight=cfg.weight_e,
                    epsilon=DEFAULT_EPSILON,
                ).initial_mastery

                for m_name, m_val in (("model_c", m_c), ("model_d", m_d), ("model_e", m_e)):
                    conn.execute(
                        """
                        UPDATE skill_mastery
                        SET diagnostic_initial_mastery = ?, current_mastery = ?, updated_at = ?
                        WHERE student_id = ? AND model_name = ? AND topic = ?
                        """,
                        (m_val, m_val, now_iso, student_id, m_name, t),
                    )
                    step_idx = _next_step_index(conn, student_id, m_name, t)
                    conn.execute(
                        """
                        INSERT INTO mastery_history (
                            student_id, model_name, topic, phase, question_id,
                            step_index, mastery_before, mastery_after, observed_correct, recorded_at
                        ) VALUES (?, ?, ?, 'initial', NULL, ?, ?, ?, NULL, ?)
                        """,
                        (student_id, m_name, t, step_idx, used_params.p_l0, m_val, now_iso),
                    )

        return {
            "saved": True,
            "answered_count": seq_idx,
            "total_questions": total_expected,
            "completed": is_completed,
        }


def get_diagnostic_results(student_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Return full diagnostic breakdown, profile, and Models A-E initial estimates once completed."""
    ensure_student_all_models_initialized(student_id, db_path=db_path)
    conn = get_connection(db_path)
    try:
        assess = conn.execute(
            """
            SELECT * FROM diagnostic_assessments
            WHERE student_id = ? AND status = 'completed'
            ORDER BY id DESC LIMIT 1
            """,
            (student_id,),
        ).fetchone()
        if assess is None:
            return None

        rows = conn.execute(
            """
            SELECT dr.*, q.question_text, q.code_snippet, q.option_a, q.option_b,
                   q.option_c, q.option_d, q.correct_option, q.explanation, q.difficulty
            FROM diagnostic_responses dr
            JOIN questions q ON dr.question_id = q.question_id
            WHERE dr.assessment_id = ?
            ORDER BY dr.sequence_index ASC
            """,
            (assess["id"],),
        ).fetchall()

        resp_dicts = [dict(r) for r in rows]
        profile = compute_diagnostic_profile(resp_dicts, TOPICS)

        # Fetch post-diagnostic initial mastery per topic for Models A-E
        sm_rows = conn.execute(
            """
            SELECT model_name, topic, diagnostic_initial_mastery, current_mastery
            FROM skill_mastery
            WHERE student_id = ?
            """,
            (student_id,),
        ).fetchall()
        init_by_model: dict[str, dict[str, float]] = {m: {t: DEFAULT_P_L0 for t in TOPICS} for m in LIVE_MODEL_KEYS}
        for r in sm_rows:
            m = str(r["model_name"])
            t = str(r["topic"])
            if m in init_by_model and t in init_by_model[m]:
                val = r["diagnostic_initial_mastery"] if r["diagnostic_initial_mastery"] is not None else r["current_mastery"]
                init_by_model[m][t] = float(val)

        return {
            "assessment_id": int(assess["id"]),
            "completed_at": str(assess["completed_at"]),
            "profile": profile,
            "responses": resp_dicts,
            "initial_masteries_all_models": init_by_model,
        }
    finally:
        conn.close()


def get_student_masteries(
    student_id: int,
    model_name: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, float]:
    """Fetch current per-topic mastery probabilities for the specified or active BKT model."""
    ensure_student_all_models_initialized(student_id, db_path=db_path)
    target_model = model_name if model_name is not None else get_student_active_model(student_id, db_path=db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT topic, current_mastery
            FROM skill_mastery
            WHERE student_id = ? AND model_name = ?
            """,
            (student_id, target_model),
        ).fetchall()
        masteries = {t: DEFAULT_P_L0 for t in TOPICS}
        for r in rows:
            masteries[str(r["topic"])] = float(r["current_mastery"])
        return masteries
    finally:
        conn.close()


def get_all_models_masteries(
    student_id: int,
    db_path: str | Path | None = None,
) -> dict[str, dict[str, float]]:
    """Fetch current per-topic mastery probabilities for all 5 live BKT models (A-E)."""
    ensure_student_all_models_initialized(student_id, db_path=db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT model_name, topic, current_mastery
            FROM skill_mastery
            WHERE student_id = ?
            """,
            (student_id,),
        ).fetchall()
        out = {m: {t: DEFAULT_P_L0 for t in TOPICS} for m in LIVE_MODEL_KEYS}
        for r in rows:
            m = str(r["model_name"])
            t = str(r["topic"])
            if m in out and t in out[m]:
                out[m][t] = float(r["current_mastery"])
        return out
    finally:
        conn.close()


def get_recommended_practice_question(
    student_id: int,
    policy: DifficultyPolicy | None = None,
    model_name: str | None = None,
    recent_window: int = 5,
    db_path: str | Path | None = None,
) -> RecommendationResult:
    """Select the next adaptive practice question using ONLY the student's active BKT model masteries."""
    ensure_student_all_models_initialized(student_id, db_path=db_path)
    used_model = model_name if model_name is not None else get_student_active_model(student_id, db_path=db_path)
    if used_model not in LIVE_MODEL_KEYS:
        used_model = DEFAULT_ACTIVE_MODEL

    conn = get_connection(db_path)
    try:
        mastery_rows = conn.execute(
            """
            SELECT topic, current_mastery
            FROM skill_mastery
            WHERE student_id = ? AND model_name = ?
            """,
            (student_id, used_model),
        ).fetchall()
        skill_masteries = {t: DEFAULT_P_L0 for t in TOPICS}
        for r in mastery_rows:
            skill_masteries[str(r["topic"])] = float(r["current_mastery"])

        q_rows = conn.execute(
            "SELECT * FROM questions WHERE is_diagnostic = 0 ORDER BY topic, difficulty, question_id"
        ).fetchall()
        practice_questions = [_row_to_question(r) for r in q_rows]

        recent_rows = conn.execute(
            """
            SELECT question_id FROM practice_responses
            WHERE student_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (student_id, recent_window),
        ).fetchall()
        recent_ids = [str(r["question_id"]) for r in recent_rows]

        attempted_rows = conn.execute(
            "SELECT DISTINCT question_id FROM practice_responses WHERE student_id = ?",
            (student_id,),
        ).fetchall()
        attempted_ids = {str(r["question_id"]) for r in attempted_rows}

        return recommend_next_question(
            skill_masteries=skill_masteries,
            practice_questions=practice_questions,
            recent_question_ids=recent_ids,
            attempted_question_ids=attempted_ids,
            policy=policy,
            topic_order=TOPICS,
        )
    finally:
        conn.close()


def start_or_get_practice_session(student_id: int, db_path: str | Path | None = None) -> int:
    """Return an active practice learning_session id or create one."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT id FROM learning_sessions
            WHERE student_id = ? AND session_type = 'practice' AND ended_at IS NULL
            ORDER BY id DESC LIMIT 1
            """,
            (student_id,),
        ).fetchone()
        if row is not None:
            return int(row["id"])
    finally:
        conn.close()

    now_iso = utc_now_iso()
    with transaction(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO learning_sessions (student_id, session_type, started_at, ended_at)
            VALUES (?, 'practice', ?, NULL)
            """,
            (student_id, now_iso),
        )
        return int(cur.lastrowid)


def submit_practice_answer(
    student_id: int,
    question_id: str,
    selected_option: str,
    recommended_reason: str = "",
    recommended_model: str | None = None,
    session_id: int | None = None,
    params: BKTParams | None = None,
    live_config: LiveModelConfig | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Record a practice response and update Models A–E independently.
    Predictions are computed BEFORE observing correctness and persisted alongside
    mastery before/after values and the model that generated the recommendation.
    """
    choice = selected_option.strip().upper()
    if choice not in ("A", "B", "C", "D"):
        raise ValueError(f"Invalid option '{selected_option}'. Must be A, B, C, or D.")

    cfg = live_config if live_config is not None else get_demonstration_global_config()
    used_params = params if params is not None else cfg.bkt_params
    bkt = BKTModel(used_params)
    now_iso = utc_now_iso()

    ensure_student_all_models_initialized(student_id, live_config=cfg, db_path=db_path)
    rec_model = recommended_model if recommended_model is not None else get_student_active_model(student_id, db_path=db_path)
    if rec_model not in LIVE_MODEL_KEYS:
        rec_model = DEFAULT_ACTIVE_MODEL

    if session_id is None:
        session_id = start_or_get_practice_session(student_id, db_path=db_path)

    with transaction(db_path) as conn:
        qrow = conn.execute("SELECT * FROM questions WHERE question_id = ?", (question_id,)).fetchone()
        if qrow is None or int(qrow["is_diagnostic"]) != 0:
            raise ValueError(f"Invalid practice question_id '{question_id}'.")

        topic = str(qrow["topic"])
        difficulty = str(qrow["difficulty"])
        correct_opt = str(qrow["correct_option"]).upper()
        is_correct = 1 if choice == correct_opt else 0

        prev_attempts = conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM practice_responses
            WHERE student_id = ? AND question_id = ?
            """,
            (student_id, question_id),
        ).fetchone()["cnt"]
        attempt_number = int(prev_attempts) + 1

        conn.execute(
            """
            INSERT INTO practice_responses (
                student_id, session_id, question_id, topic, difficulty,
                selected_option, is_correct, recommended_reason, recommended_model,
                attempt_number, answered_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                session_id,
                question_id,
                topic,
                difficulty,
                choice,
                is_correct,
                recommended_reason,
                rec_model,
                attempt_number,
                now_iso,
            ),
        )

        model_updates: dict[str, dict[str, float]] = {}
        for model_name in LIVE_MODEL_KEYS:
            sm_row = conn.execute(
                """
                SELECT current_mastery FROM skill_mastery
                WHERE student_id = ? AND model_name = ? AND topic = ?
                """,
                (student_id, model_name, topic),
            ).fetchone()
            prior = float(sm_row["current_mastery"]) if sm_row else bkt.params.p_l0
            step = bkt.step(prior, is_correct)
            step_idx = _next_step_index(conn, student_id, model_name, topic)

            conn.execute(
                """
                UPDATE skill_mastery
                SET current_mastery = ?, attempts_count = attempts_count + 1,
                    correct_count = correct_count + ?, updated_at = ?
                WHERE student_id = ? AND model_name = ? AND topic = ?
                """,
                (step.mastery_after, is_correct, now_iso, student_id, model_name, topic),
            )
            conn.execute(
                """
                INSERT INTO mastery_history (
                    student_id, model_name, topic, phase, question_id,
                    step_index, mastery_before, mastery_after, observed_correct, recorded_at
                ) VALUES (?, ?, ?, 'practice', ?, ?, ?, ?, ?, ?)
                """,
                (
                    student_id,
                    model_name,
                    topic,
                    question_id,
                    step_idx,
                    step.mastery_before,
                    step.mastery_after,
                    is_correct,
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT INTO model_predictions (
                    student_id, model_name, topic, phase, question_id,
                    predicted_correct_prob, actual_correct, mastery_before, mastery_after, recorded_at
                ) VALUES (?, ?, ?, 'practice', ?, ?, ?, ?, ?, ?)
                """,
                (
                    student_id,
                    model_name,
                    topic,
                    question_id,
                    step.predicted_correct,
                    is_correct,
                    step.mastery_before,
                    step.mastery_after,
                    now_iso,
                ),
            )
            model_updates[model_name] = {
                "mastery_before": step.mastery_before,
                "mastery_after": step.mastery_after,
                "predicted_correct": step.predicted_correct,
                "posterior_mastery": step.posterior_mastery,
            }

        return {
            "question_id": question_id,
            "topic": topic,
            "difficulty": difficulty,
            "selected_option": choice,
            "correct_option": correct_opt,
            "is_correct": bool(is_correct),
            "explanation": str(qrow["explanation"]),
            "attempt_number": attempt_number,
            "active_model": rec_model,
            "model_updates": model_updates,
        }


def seed_demo_scripted_profile(
    student_id: int,
    active_model: str = DEFAULT_ACTIVE_MODEL,
    live_config: LiveModelConfig | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Generate a pre-populated demonstration profile strictly for a verified demo account (is_demo = 1)
    by executing genuine diagnostic and practice submissions through normal assessment services.
    """
    reset_demo_student_data(student_id, db_path=db_path)
    set_student_active_model(student_id, active_model, db_path=db_path)

    cfg = live_config if live_config is not None else get_demonstration_global_config()
    assess = get_or_start_diagnostic(student_id, db_path=db_path)

    conn = get_connection(db_path)
    try:
        answer_key = {
            str(r["question_id"]): (str(r["correct_option"]), str(r["topic"]))
            for r in conn.execute("SELECT question_id, topic, correct_option FROM questions").fetchall()
        }
    finally:
        conn.close()

    # Deterministic scripted accuracy pattern across topics so strengths/weaknesses emerge cleanly:
    # Strong: Variables and Data Types (3/3), Operators and Expressions (2/3)
    # Moderate: Conditional Statements (2/3)
    # Weak: Loops (0/3), Arrays (1/3)
    topic_target_correct = {
        "Variables and Data Types": [1, 1, 1],
        "Operators and Expressions": [1, 0, 1],
        "Conditional Statements": [1, 1, 0],
        "Loops": [0, 0, 0],
        "Arrays": [1, 0, 0],
    }
    topic_seen = {t: 0 for t in TOPICS}

    for _ in range(15):
        nxt = get_next_diagnostic_question(assess["assessment_id"], student_id, db_path=db_path)
        if nxt is None:
            break
        qid = str(nxt["question"]["question_id"])
        correct_opt, top = answer_key[qid]
        idx = topic_seen[top]
        topic_seen[top] += 1
        want_correct = topic_target_correct[top][idx] if idx < 3 else 1
        chosen = correct_opt if want_correct else next(o for o in ("A", "B", "C", "D") if o != correct_opt)
        submit_diagnostic_answer(
            assessment_id=assess["assessment_id"],
            student_id=student_id,
            question_id=qid,
            selected_option=chosen,
            live_config=cfg,
            db_path=db_path,
        )

    # Submit 6 scripted practice interactions (realistic mix of 4 correct, 2 incorrect)
    prac_outcomes = [1, 1, 0, 1, 0, 1]
    sess_id = start_or_get_practice_session(student_id, db_path=db_path)
    for want_ok in prac_outcomes:
        rec = get_recommended_practice_question(student_id, model_name=active_model, db_path=db_path)
        qid = str(rec.question["question_id"])
        correct_opt = str(rec.question["correct_option"]).upper()
        chosen = correct_opt if want_ok else next(o for o in ("A", "B", "C", "D") if o != correct_opt)
        submit_practice_answer(
            student_id=student_id,
            question_id=qid,
            selected_option=chosen,
            recommended_reason=f"[Scripted Demo] {rec.reason}",
            recommended_model=active_model,
            session_id=sess_id,
            live_config=cfg,
            db_path=db_path,
        )

    return {
        "seeded": True,
        "diagnostic_submitted": 15,
        "practice_submitted": len(prac_outcomes),
        "active_model": active_model,
    }

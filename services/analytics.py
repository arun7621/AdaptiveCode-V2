from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from database.db import TOPICS, get_connection
from models.bkt import DEFAULT_P_L0
from models.enhanced_diagnostic import V2_MODEL_LABELS
from services.assessment import (
    ensure_student_all_models_initialized,
    get_diagnostic_status,
    get_recommended_practice_question,
)
from services.authentication import get_student_active_model
from services.live_models import LIVE_MODEL_KEYS


def get_dashboard_summary(
    student_id: int,
    model_name: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Compute live student dashboard statistics directly from stored SQLite interactions.
    Clearly separates estimated BKT mastery (for the active model) from observed response accuracy.
    """
    ensure_student_all_models_initialized(student_id, db_path=db_path)
    active_model = model_name if model_name in LIVE_MODEL_KEYS else get_student_active_model(student_id, db_path=db_path)

    conn = get_connection(db_path)
    try:
        diag_status = get_diagnostic_status(student_id, db_path=db_path)

        diag_rows = conn.execute(
            "SELECT topic, is_correct, answered_at, question_id FROM diagnostic_responses WHERE student_id = ?",
            (student_id,),
        ).fetchall()
        prac_rows = conn.execute(
            "SELECT topic, difficulty, is_correct, answered_at, question_id FROM practice_responses WHERE student_id = ?",
            (student_id,),
        ).fetchall()

        total_diag = len(diag_rows)
        total_prac = len(prac_rows)
        total_attempts = total_diag + total_prac
        total_correct = sum(int(r["is_correct"]) for r in diag_rows) + sum(
            int(r["is_correct"]) for r in prac_rows
        )
        observed_accuracy = (total_correct / total_attempts) if total_attempts > 0 else 0.0

        sm_rows = conn.execute(
            """
            SELECT model_name, topic, diagnostic_initial_mastery, current_mastery, attempts_count, correct_count
            FROM skill_mastery
            WHERE student_id = ?
            """,
            (student_id,),
        ).fetchall()

        mastery_map: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in TOPICS}
        for r in sm_rows:
            t = str(r["topic"])
            m = str(r["model_name"])
            if t in mastery_map:
                mastery_map[t][m] = {
                    "diagnostic_initial": r["diagnostic_initial_mastery"],
                    "current_mastery": float(r["current_mastery"]),
                    "attempts_count": int(r["attempts_count"]),
                    "correct_count": int(r["correct_count"]),
                }

        active_suffix = active_model.replace("model_", "")
        topic_stats: list[dict[str, Any]] = []
        for t in TOPICS:
            t_diag = [r for r in diag_rows if r["topic"] == t]
            t_prac = [r for r in prac_rows if r["topic"] == t]
            t_total = len(t_diag) + len(t_prac)
            t_corr = sum(int(r["is_correct"]) for r in t_diag) + sum(
                int(r["is_correct"]) for r in t_prac
            )
            per_model_vals = {
                f"mastery_{mk.replace('model_', '')}": float(mastery_map[t].get(mk, {}).get("current_mastery", DEFAULT_P_L0))
                for mk in LIVE_MODEL_KEYS
            }
            per_model_init = {
                f"diag_init_{mk.replace('model_', '')}": mastery_map[t].get(mk, {}).get("diagnostic_initial")
                for mk in LIVE_MODEL_KEYS
            }
            active_info = mastery_map[t].get(active_model, {})
            diag_init_fallback = active_info.get("diagnostic_initial")
            if diag_init_fallback is None:
                diag_init_fallback = mastery_map[t].get("model_c", {}).get("diagnostic_initial")

            topic_stats.append(
                {
                    "topic": t,
                    **per_model_vals,
                    **per_model_init,
                    "mastery_active": per_model_vals[f"mastery_{active_suffix}"],
                    "diagnostic_initial": diag_init_fallback,
                    "practice_attempts": len(t_prac),
                    "diagnostic_attempts": len(t_diag),
                    "total_attempts": t_total,
                    "observed_accuracy": (t_corr / t_total) if t_total > 0 else None,
                }
            )

        overall_mastery = sum(x["mastery_active"] for x in topic_stats) / len(topic_stats)
        sorted_by_mastery = sorted(topic_stats, key=lambda x: (x["mastery_active"], x["topic"]))
        weakest_topic = sorted_by_mastery[0]
        strongest_topic = sorted_by_mastery[-1]

        recent_rows = conn.execute(
            """
            SELECT 'Diagnostic' AS source, dr.question_id, dr.topic, q.difficulty,
                   dr.is_correct, dr.answered_at
            FROM diagnostic_responses dr
            JOIN questions q ON dr.question_id = q.question_id
            WHERE dr.student_id = ?
            UNION ALL
            SELECT 'Practice' AS source, pr.question_id, pr.topic, pr.difficulty,
                   pr.is_correct, pr.answered_at
            FROM practice_responses pr
            WHERE pr.student_id = ?
            ORDER BY answered_at DESC
            LIMIT 12
            """,
            (student_id, student_id),
        ).fetchall()
        recent_activities = [dict(r) for r in recent_rows]

        rec = get_recommended_practice_question(student_id, model_name=active_model, db_path=db_path)

        return {
            "active_model": active_model,
            "active_model_label": V2_MODEL_LABELS.get(active_model, active_model),
            "overall_mastery": overall_mastery,
            "total_attempts": total_attempts,
            "diagnostic_attempts": total_diag,
            "practice_attempts": total_prac,
            "total_correct": total_correct,
            "observed_accuracy": observed_accuracy,
            "diagnostic_status": diag_status,
            "topic_stats": topic_stats,
            "weakest_topic": weakest_topic,
            "strongest_topic": strongest_topic,
            "recent_activities": recent_activities,
            "recommended_next": rec,
        }
    finally:
        conn.close()


def get_analytics_data(
    student_id: int,
    model_name: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load real database tables formatted as DataFrames for Plotly visualizations across Models A-E."""
    summary = get_dashboard_summary(student_id, model_name=model_name, db_path=db_path)
    conn = get_connection(db_path)
    try:
        topic_df = pd.DataFrame(summary["topic_stats"])

        history_rows = conn.execute(
            """
            SELECT id, model_name, topic, phase, question_id, step_index,
                   mastery_before, mastery_after, observed_correct, recorded_at
            FROM mastery_history
            WHERE student_id = ?
            ORDER BY id ASC
            """,
            (student_id,),
        ).fetchall()
        history_df = pd.DataFrame([dict(r) for r in history_rows])
        if not history_df.empty:
            history_df["model_label"] = history_df["model_name"].map(V2_MODEL_LABELS)
            history_df["interaction_order"] = (
                history_df.groupby(["model_name", "topic"]).cumcount()
            )

        prac_cols = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(practice_responses)").fetchall()
        }
        rec_model_expr = "recommended_model" if "recommended_model" in prac_cols else "'model_c' AS recommended_model"
        practice_rows = conn.execute(
            f"""
            SELECT id, question_id, topic, difficulty, selected_option, is_correct,
                   recommended_reason, {rec_model_expr}, attempt_number, answered_at
            FROM practice_responses
            WHERE student_id = ?
            ORDER BY id ASC
            """,
            (student_id,),
        ).fetchall()
        practice_df = pd.DataFrame([dict(r) for r in practice_rows])

        all_resp_rows = conn.execute(
            """
            SELECT 'Diagnostic' AS phase, dr.question_id, dr.topic, q.difficulty,
                   dr.is_correct, dr.answered_at
            FROM diagnostic_responses dr
            JOIN questions q ON dr.question_id = q.question_id
            WHERE dr.student_id = ?
            UNION ALL
            SELECT 'Practice' AS phase, pr.question_id, pr.topic, pr.difficulty,
                   pr.is_correct, pr.answered_at
            FROM practice_responses pr
            WHERE pr.student_id = ?
            ORDER BY answered_at ASC
            """,
            (student_id, student_id),
        ).fetchall()
        all_responses_df = pd.DataFrame([dict(r) for r in all_resp_rows])

        pred_rows = conn.execute(
            """
            SELECT model_name, topic, phase, question_id, predicted_correct_prob,
                   actual_correct, mastery_before, mastery_after, recorded_at
            FROM model_predictions
            WHERE student_id = ?
            ORDER BY id ASC
            """,
            (student_id,),
        ).fetchall()
        predictions_df = pd.DataFrame([dict(r) for r in pred_rows])

        return {
            "summary": summary,
            "topic_df": topic_df,
            "history_df": history_df,
            "practice_df": practice_df,
            "all_responses_df": all_responses_df,
            "predictions_df": predictions_df,
        }
    finally:
        conn.close()

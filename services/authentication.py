from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from database.db import TOPICS, get_connection, transaction
from models.bkt import DEFAULT_P_L0
from services.live_models import DEFAULT_ACTIVE_MODEL, LIVE_MODEL_KEYS

DEMO_USERNAME = "demo_student"
DEMO_FULL_NAME = "Demo Student (Examiner)"
DEMO_EMAIL = "demo@adaptivecode.edu"
_EPHEMERAL_DEMO_PASSWORD: str | None = None


def get_demo_password() -> str:
    """Return configured demo password or a process-local ephemeral secret (avoids hardcoded credentials)."""
    env_pw = os.environ.get("ADAPTIVECODE_DEMO_PASSWORD")
    if env_pw:
        return env_pw
    global _EPHEMERAL_DEMO_PASSWORD
    if _EPHEMERAL_DEMO_PASSWORD is None:
        _EPHEMERAL_DEMO_PASSWORD = secrets.token_urlsafe(16)
    return _EPHEMERAL_DEMO_PASSWORD

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_]{3,30}$")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random 16-byte hex salt."""
    if not password:
        raise ValueError("Password cannot be empty.")
    used_salt = salt if salt is not None else secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        used_salt.encode("utf-8"),
        200_000,
    ).hex()
    return digest, used_salt


def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    """Verify a plaintext password against stored PBKDF2 hash and salt."""
    if not password or not stored_hash or not salt:
        return False
    candidate_hash, _ = hash_password(password, salt=salt)
    return hmac.compare_digest(candidate_hash, stored_hash)


def _initialize_student_mastery(conn: Any, student_id: int, now_iso: str) -> None:
    """Seed baseline skill_mastery and initial mastery_history rows for all live models (A-E) and topics."""
    for model_name in LIVE_MODEL_KEYS:
        for topic in TOPICS:
            conn.execute(
                """
                INSERT INTO skill_mastery (
                    student_id, model_name, topic, diagnostic_initial_mastery,
                    current_mastery, attempts_count, correct_count, updated_at
                ) VALUES (?, ?, ?, NULL, ?, 0, 0, ?)
                """,
                (student_id, model_name, topic, DEFAULT_P_L0, now_iso),
            )
            conn.execute(
                """
                INSERT INTO mastery_history (
                    student_id, model_name, topic, phase, question_id,
                    step_index, mastery_before, mastery_after, observed_correct, recorded_at
                ) VALUES (?, ?, ?, 'initial', NULL, 0, ?, ?, NULL, ?)
                """,
                (student_id, model_name, topic, DEFAULT_P_L0, DEFAULT_P_L0, now_iso),
            )


def _row_to_student_dict(row: Any) -> dict[str, Any]:
    keys = row.keys()
    active_m = str(row["active_model"]) if "active_model" in keys and row["active_model"] else DEFAULT_ACTIVE_MODEL
    if active_m not in LIVE_MODEL_KEYS:
        active_m = DEFAULT_ACTIVE_MODEL
    return {
        "id": int(row["id"]),
        "username": str(row["username"]),
        "full_name": str(row["full_name"]),
        "email": str(row["email"]),
        "is_demo": bool(row["is_demo"]),
        "active_model": active_m,
        "created_at": str(row["created_at"]),
        "last_login_at": row["last_login_at"],
    }


def register_student(
    username: str,
    full_name: str,
    email: str,
    password: str,
    is_demo: bool = False,
    active_model: str = DEFAULT_ACTIVE_MODEL,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Register a new student account with salted password hash and initial 5-model mastery rows."""
    clean_user = username.strip().lower()
    clean_name = full_name.strip()
    clean_email = email.strip().lower()

    if active_model not in LIVE_MODEL_KEYS:
        raise ValueError(f"Unsupported active_model '{active_model}'. Must be one of {LIVE_MODEL_KEYS}.")
    if not USERNAME_PATTERN.match(clean_user):
        raise ValueError(
            "Username must be 3-30 characters and contain only letters, numbers, or underscores."
        )
    if not clean_name:
        raise ValueError("Full name cannot be empty.")
    if not EMAIL_PATTERN.match(clean_email):
        raise ValueError("Please enter a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")

    pwd_hash, salt = hash_password(password)
    now_iso = utc_now_iso()

    with transaction(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM students WHERE username = ? OR email = ?",
            (clean_user, clean_email),
        ).fetchone()
        if existing is not None:
            raise ValueError("An account with that username or email already exists.")

        cur = conn.execute(
            """
            INSERT INTO students (
                username, full_name, email, password_hash, password_salt,
                is_demo, active_model, created_at, last_login_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
            """,
            (clean_user, clean_name, clean_email, pwd_hash, salt, 1 if is_demo else 0, active_model, now_iso),
        )
        student_id = int(cur.lastrowid)
        _initialize_student_mastery(conn, student_id, now_iso)

        row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
        return _row_to_student_dict(row)


def authenticate_student(
    username_or_email: str,
    password: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Authenticate a student by username or email and return profile dict on success."""
    identifier = username_or_email.strip().lower()
    if not identifier or not password:
        return None

    with transaction(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM students WHERE username = ? OR email = ?",
            (identifier, identifier),
        ).fetchone()
        if row is None:
            return None
        if not verify_password(password, row["password_hash"], row["password_salt"]):
            return None

        now_iso = utc_now_iso()
        conn.execute(
            "UPDATE students SET last_login_at = ? WHERE id = ?",
            (now_iso, row["id"]),
        )
        updated = conn.execute("SELECT * FROM students WHERE id = ?", (row["id"],)).fetchone()
        return _row_to_student_dict(updated)


def get_student_by_id(student_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Fetch a student profile by primary key."""
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
        return _row_to_student_dict(row) if row is not None else None
    finally:
        conn.close()


def get_student_active_model(student_id: int, db_path: str | Path | None = None) -> str:
    """Fetch the student's persisted active knowledge-tracing model key."""
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT active_model FROM students WHERE id = ?", (student_id,)).fetchone()
        if row is None or not row["active_model"]:
            return DEFAULT_ACTIVE_MODEL
        val = str(row["active_model"])
        return val if val in LIVE_MODEL_KEYS else DEFAULT_ACTIVE_MODEL
    finally:
        conn.close()


def set_student_active_model(
    student_id: int,
    model_name: str,
    db_path: str | Path | None = None,
) -> str:
    """Safely switch and persist a student's active knowledge-tracing model without modifying history."""
    if model_name not in LIVE_MODEL_KEYS:
        raise ValueError(f"Unsupported model_name '{model_name}'. Must be one of {LIVE_MODEL_KEYS}.")

    with transaction(db_path) as conn:
        row = conn.execute("SELECT id FROM students WHERE id = ?", (student_id,)).fetchone()
        if row is None:
            raise ValueError(f"Student id {student_id} not found.")
        conn.execute(
            "UPDATE students SET active_model = ? WHERE id = ?",
            (model_name, student_id),
        )
    return model_name


def ensure_demo_student(db_path: str | Path | None = None) -> dict[str, Any]:
    """Ensure the examination demo student account exists in SQLite."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM students WHERE username = ?",
            (DEMO_USERNAME,),
        ).fetchone()
        if row is not None:
            return _row_to_student_dict(row)
    finally:
        conn.close()

    return register_student(
        username=DEMO_USERNAME,
        full_name=DEMO_FULL_NAME,
        email=DEMO_EMAIL,
        password=get_demo_password(),
        is_demo=True,
        active_model=DEFAULT_ACTIVE_MODEL,
        db_path=db_path,
    )


def create_or_get_session_demo_student(
    session_token: str,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Create or retrieve a visitor-isolated demo account (`demo_<token>`) so concurrent
    public cloud visitors cannot reset or overwrite each other's demo learning history.
    """
    clean_tok = re.sub(r"[^a-zA-Z0-9]", "", session_token or "")[:12].lower()
    if len(clean_tok) < 6:
        clean_tok = secrets.token_hex(6)
    demo_user = f"demo_{clean_tok}"

    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM students WHERE username = ?",
            (demo_user,),
        ).fetchone()
        if row is not None:
            return _row_to_student_dict(row)
    finally:
        conn.close()

    return register_student(
        username=demo_user,
        full_name=f"Examiner Demo ({clean_tok[:6]})",
        email=f"{demo_user}@demo.adaptivecode.local",
        password=secrets.token_urlsafe(24),
        is_demo=True,
        active_model=DEFAULT_ACTIVE_MODEL,
        db_path=db_path,
    )


def reset_demo_student_data(student_id: int, db_path: str | Path | None = None) -> None:
    """
    Safely reset learning data ONLY for a verified demo account (is_demo = 1).
    Never modifies any other student's records.
    """
    now_iso = utc_now_iso()
    with transaction(db_path) as conn:
        row = conn.execute("SELECT id, is_demo FROM students WHERE id = ?", (student_id,)).fetchone()
        if row is None:
            raise ValueError(f"Student id {student_id} not found.")
        if int(row["is_demo"]) != 1:
            raise PermissionError("Reset is strictly restricted to demo accounts.")

        conn.execute("DELETE FROM diagnostic_responses WHERE student_id = ?", (student_id,))
        conn.execute("DELETE FROM diagnostic_assessments WHERE student_id = ?", (student_id,))
        conn.execute("DELETE FROM practice_responses WHERE student_id = ?", (student_id,))
        conn.execute("DELETE FROM mastery_history WHERE student_id = ?", (student_id,))
        conn.execute("DELETE FROM model_predictions WHERE student_id = ?", (student_id,))
        conn.execute("DELETE FROM learning_sessions WHERE student_id = ?", (student_id,))
        conn.execute("DELETE FROM skill_mastery WHERE student_id = ?", (student_id,))

        _initialize_student_mastery(conn, student_id, now_iso)

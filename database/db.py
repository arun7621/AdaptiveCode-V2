from __future__ import annotations

import csv
import os
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "adaptivecode.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
DEFAULT_QUESTIONS_CSV = PROJECT_ROOT / "data" / "questions.csv"

TOPICS = [
    "Variables and Data Types",
    "Operators and Expressions",
    "Conditional Statements",
    "Loops",
    "Arrays",
]
DIFFICULTIES = ("Easy", "Medium", "Hard")
QUESTION_TYPES = ("Multiple Choice", "Code Output", "Conceptual")
VALID_OPTIONS = ("A", "B", "C", "D")

REQUIRED_QUESTION_COLUMNS = [
    "question_id",
    "topic",
    "difficulty",
    "question_type",
    "is_diagnostic",
    "question_text",
    "code_snippet",
    "option_a",
    "option_b",
    "option_c",
    "option_d",
    "correct_option",
    "explanation",
]


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite database path, honoring explicit path or env var."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.environ.get("ADAPTIVECODE_DB_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and dict-like rows."""
    resolved = resolve_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def transaction(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager providing an atomic SQLite transaction."""
    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def validate_questions_csv(csv_path: str | Path = DEFAULT_QUESTIONS_CSV) -> list[dict[str, Any]]:
    """Validate the programming question bank CSV before loading into SQLite."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Question bank CSV not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("Question bank CSV is empty or missing headers.")
        missing_cols = [c for c in REQUIRED_QUESTION_COLUMNS if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Question bank CSV missing required columns: {missing_cols}")

        rows = list(reader)

    if len(rows) < 100:
        raise ValueError(f"Question bank must contain at least 100 questions; found {len(rows)}.")

    seen_ids: set[str] = set()
    diag_counts: dict[str, int] = {t: 0 for t in TOPICS}
    practice_counts: dict[str, int] = {t: 0 for t in TOPICS}
    validated: list[dict[str, Any]] = []

    for idx, row in enumerate(rows, start=2):
        qid = (row.get("question_id") or "").strip()
        if not qid:
            raise ValueError(f"Row {idx}: question_id cannot be empty.")
        if qid in seen_ids:
            raise ValueError(f"Row {idx}: duplicate question_id '{qid}'.")
        seen_ids.add(qid)

        topic = (row.get("topic") or "").strip()
        if topic not in TOPICS:
            raise ValueError(f"Row {idx} ({qid}): invalid topic '{topic}'.")

        difficulty = (row.get("difficulty") or "").strip()
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"Row {idx} ({qid}): invalid difficulty '{difficulty}'.")

        qtype = (row.get("question_type") or "").strip()
        if qtype not in QUESTION_TYPES:
            raise ValueError(f"Row {idx} ({qid}): invalid question_type '{qtype}'.")

        raw_diag = (row.get("is_diagnostic") or "").strip()
        if raw_diag not in ("0", "1"):
            raise ValueError(f"Row {idx} ({qid}): is_diagnostic must be 0 or 1, got '{raw_diag}'.")
        is_diag = int(raw_diag)

        qtext = (row.get("question_text") or "").strip()
        if not qtext:
            raise ValueError(f"Row {idx} ({qid}): question_text cannot be empty.")

        options = {}
        for opt_key in ("option_a", "option_b", "option_c", "option_d"):
            val = (row.get(opt_key) or "").strip()
            if not val:
                raise ValueError(f"Row {idx} ({qid}): {opt_key} cannot be empty.")
            options[opt_key] = val

        correct_opt = (row.get("correct_option") or "").strip().upper()
        if correct_opt not in VALID_OPTIONS:
            raise ValueError(f"Row {idx} ({qid}): correct_option must be A/B/C/D, got '{correct_opt}'.")

        explanation = (row.get("explanation") or "").strip()
        if not explanation:
            raise ValueError(f"Row {idx} ({qid}): explanation cannot be empty.")

        if is_diag == 1:
            diag_counts[topic] += 1
        else:
            practice_counts[topic] += 1

        validated.append(
            {
                "question_id": qid,
                "topic": topic,
                "difficulty": difficulty,
                "question_type": qtype,
                "is_diagnostic": is_diag,
                "question_text": qtext,
                "code_snippet": (row.get("code_snippet") or "").rstrip(),
                **options,
                "correct_option": correct_opt,
                "explanation": explanation,
            }
        )

    for topic in TOPICS:
        if diag_counts[topic] != 3:
            raise ValueError(
                f"Diagnostic bank must contain exactly 3 questions for '{topic}', found {diag_counts[topic]}."
            )
        if practice_counts[topic] < 5:
            raise ValueError(
                f"Practice bank must contain sufficient questions for '{topic}', found {practice_counts[topic]}."
            )

    return validated


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name});").fetchall()
    return {str(r["name"]) for r in rows}


def _table_ddl(conn: sqlite3.Connection, table_name: str) -> str:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return str(row["sql"] or "") if row else ""


def _needs_v2_migration(conn: sqlite3.Connection) -> bool:
    """Detect whether an existing V1 SQLite schema requires backward-compatible V2 migration."""
    existing_tables = {
        str(r["name"])
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    }
    if "students" not in existing_tables:
        return False

    if "active_model" not in _table_columns(conn, "students"):
        return True
    if "practice_responses" in existing_tables and "recommended_model" not in _table_columns(conn, "practice_responses"):
        return True

    for tbl in ("skill_mastery", "mastery_history", "model_predictions"):
        if tbl in existing_tables and "'model_e'" not in _table_ddl(conn, tbl):
            return True
    return False


def migrate_v1_to_v2_if_needed(conn: sqlite3.Connection, resolved_db_path: Path | None = None) -> bool:
    """
    Safely upgrade a V1 AdaptiveCode SQLite database to V2 (5 BKT models, persisted active_model,
    recommended_model tracking) without deleting or altering existing student records.
    Returns True if migration ran, False if already at V2 schema.
    """
    if not _needs_v2_migration(conn):
        return False

    # Back up existing DB file before structural migration
    if resolved_db_path is not None and resolved_db_path.exists():
        backup_path = resolved_db_path.with_name(f"{resolved_db_path.name}.bak_v1_to_v2")
        if not backup_path.exists():
            shutil.copy2(resolved_db_path, backup_path)

    conn.execute("PRAGMA foreign_keys = OFF;")
    try:
        conn.execute("BEGIN;")

        if "active_model" not in _table_columns(conn, "students"):
            conn.execute(
                "ALTER TABLE students ADD COLUMN active_model TEXT NOT NULL DEFAULT 'model_b' "
                "CHECK(active_model IN ('model_a', 'model_b', 'model_c', 'model_d', 'model_e'));"
            )

        if "recommended_model" not in _table_columns(conn, "practice_responses"):
            # Historical V1 rows were recommended by Model C
            conn.execute(
                "ALTER TABLE practice_responses ADD COLUMN recommended_model TEXT NOT NULL DEFAULT 'model_c';"
            )

        if "'model_e'" not in _table_ddl(conn, "skill_mastery"):
            conn.execute(
                """
                CREATE TABLE skill_mastery_v2 (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
                    model_name TEXT NOT NULL CHECK(model_name IN ('model_a', 'model_b', 'model_c', 'model_d', 'model_e')),
                    topic TEXT NOT NULL,
                    diagnostic_initial_mastery REAL CHECK(diagnostic_initial_mastery IS NULL OR (diagnostic_initial_mastery >= 0.0 AND diagnostic_initial_mastery <= 1.0)),
                    current_mastery REAL NOT NULL CHECK(current_mastery >= 0.0 AND current_mastery <= 1.0),
                    attempts_count INTEGER NOT NULL DEFAULT 0,
                    correct_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    UNIQUE(student_id, model_name, topic)
                );
                """
            )
            conn.execute(
                """
                INSERT INTO skill_mastery_v2 (
                    id, student_id, model_name, topic, diagnostic_initial_mastery,
                    current_mastery, attempts_count, correct_count, updated_at
                )
                SELECT id, student_id, model_name, topic, diagnostic_initial_mastery,
                       current_mastery, attempts_count, correct_count, updated_at
                FROM skill_mastery;
                """
            )
            conn.execute("DROP TABLE skill_mastery;")
            conn.execute("ALTER TABLE skill_mastery_v2 RENAME TO skill_mastery;")

        if "'model_e'" not in _table_ddl(conn, "mastery_history"):
            conn.execute(
                """
                CREATE TABLE mastery_history_v2 (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
                    model_name TEXT NOT NULL CHECK(model_name IN ('model_a', 'model_b', 'model_c', 'model_d', 'model_e')),
                    topic TEXT NOT NULL,
                    phase TEXT NOT NULL CHECK(phase IN ('initial', 'diagnostic', 'practice')),
                    question_id TEXT,
                    step_index INTEGER NOT NULL,
                    mastery_before REAL NOT NULL CHECK(mastery_before >= 0.0 AND mastery_before <= 1.0),
                    mastery_after REAL NOT NULL CHECK(mastery_after >= 0.0 AND mastery_after <= 1.0),
                    observed_correct INTEGER CHECK(observed_correct IS NULL OR observed_correct IN (0, 1)),
                    recorded_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                INSERT INTO mastery_history_v2 (
                    id, student_id, model_name, topic, phase, question_id,
                    step_index, mastery_before, mastery_after, observed_correct, recorded_at
                )
                SELECT id, student_id, model_name, topic, phase, question_id,
                       step_index, mastery_before, mastery_after, observed_correct, recorded_at
                FROM mastery_history;
                """
            )
            conn.execute("DROP TABLE mastery_history;")
            conn.execute("ALTER TABLE mastery_history_v2 RENAME TO mastery_history;")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_mastery_history_student ON mastery_history(student_id, model_name, id);")

        if "'model_e'" not in _table_ddl(conn, "model_predictions"):
            conn.execute(
                """
                CREATE TABLE model_predictions_v2 (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
                    model_name TEXT NOT NULL CHECK(model_name IN ('model_a', 'model_b', 'model_c', 'model_d', 'model_e')),
                    topic TEXT NOT NULL,
                    phase TEXT NOT NULL CHECK(phase IN ('diagnostic', 'practice')),
                    question_id TEXT NOT NULL,
                    predicted_correct_prob REAL NOT NULL CHECK(predicted_correct_prob >= 0.0 AND predicted_correct_prob <= 1.0),
                    actual_correct INTEGER NOT NULL CHECK(actual_correct IN (0, 1)),
                    mastery_before REAL NOT NULL CHECK(mastery_before >= 0.0 AND mastery_before <= 1.0),
                    mastery_after REAL NOT NULL CHECK(mastery_after >= 0.0 AND mastery_after <= 1.0),
                    recorded_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                INSERT INTO model_predictions_v2 (
                    id, student_id, model_name, topic, phase, question_id,
                    predicted_correct_prob, actual_correct, mastery_before, mastery_after, recorded_at
                )
                SELECT id, student_id, model_name, topic, phase, question_id,
                       predicted_correct_prob, actual_correct, mastery_before, mastery_after, recorded_at
                FROM model_predictions;
                """
            )
            conn.execute("DROP TABLE model_predictions;")
            conn.execute("ALTER TABLE model_predictions_v2 RENAME TO model_predictions;")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_model_preds_student ON model_predictions(student_id, model_name, phase);")

        fk_issues = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_issues:
            raise RuntimeError(f"Foreign key check failed after V2 migration: {len(fk_issues)} violations.")

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON;")

    return True


def init_db(
    db_path: str | Path | None = None,
    questions_csv_path: str | Path = DEFAULT_QUESTIONS_CSV,
) -> None:
    """Initialize SQLite schema, migrate legacy V1 schemas safely, and sync question bank."""
    resolved = resolve_db_path(db_path)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    validated_questions = validate_questions_csv(questions_csv_path)

    conn = get_connection(resolved)
    try:
        conn.executescript(schema_sql)
        migrate_v1_to_v2_if_needed(conn, resolved_db_path=resolved)
        with conn:
            conn.executemany(
                """
                INSERT INTO questions (
                    question_id, topic, difficulty, question_type, is_diagnostic,
                    question_text, code_snippet, option_a, option_b, option_c,
                    option_d, correct_option, explanation
                ) VALUES (
                    :question_id, :topic, :difficulty, :question_type, :is_diagnostic,
                    :question_text, :code_snippet, :option_a, :option_b, :option_c,
                    :option_d, :correct_option, :explanation
                )
                ON CONFLICT(question_id) DO UPDATE SET
                    topic = excluded.topic,
                    difficulty = excluded.difficulty,
                    question_type = excluded.question_type,
                    is_diagnostic = excluded.is_diagnostic,
                    question_text = excluded.question_text,
                    code_snippet = excluded.code_snippet,
                    option_a = excluded.option_a,
                    option_b = excluded.option_b,
                    option_c = excluded.option_c,
                    option_d = excluded.option_d,
                    correct_option = excluded.correct_option,
                    explanation = excluded.explanation
                """,
                validated_questions,
            )
    finally:
        conn.close()

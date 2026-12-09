PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    password_salt TEXT NOT NULL,
    is_demo INTEGER NOT NULL DEFAULT 0 CHECK(is_demo IN (0, 1)),
    active_model TEXT NOT NULL DEFAULT 'model_b' CHECK(active_model IN ('model_a', 'model_b', 'model_c', 'model_d', 'model_e')),
    created_at TEXT NOT NULL,
    last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS questions (
    question_id TEXT PRIMARY KEY,
    topic TEXT NOT NULL CHECK(topic IN (
        'Variables and Data Types',
        'Operators and Expressions',
        'Conditional Statements',
        'Loops',
        'Arrays'
    )),
    difficulty TEXT NOT NULL CHECK(difficulty IN ('Easy', 'Medium', 'Hard')),
    question_type TEXT NOT NULL CHECK(question_type IN ('Multiple Choice', 'Code Output', 'Conceptual')),
    is_diagnostic INTEGER NOT NULL CHECK(is_diagnostic IN (0, 1)),
    question_text TEXT NOT NULL,
    code_snippet TEXT NOT NULL DEFAULT '',
    option_a TEXT NOT NULL,
    option_b TEXT NOT NULL,
    option_c TEXT NOT NULL,
    option_d TEXT NOT NULL,
    correct_option TEXT NOT NULL CHECK(correct_option IN ('A', 'B', 'C', 'D')),
    explanation TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS learning_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    session_type TEXT NOT NULL CHECK(session_type IN ('diagnostic', 'practice')),
    started_at TEXT NOT NULL,
    ended_at TEXT
);

CREATE TABLE IF NOT EXISTS diagnostic_assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    session_id INTEGER REFERENCES learning_sessions(id) ON DELETE SET NULL,
    status TEXT NOT NULL CHECK(status IN ('in_progress', 'completed')),
    question_order_json TEXT NOT NULL,
    total_questions INTEGER NOT NULL DEFAULT 15,
    correct_count INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS diagnostic_responses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id INTEGER NOT NULL REFERENCES diagnostic_assessments(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    question_id TEXT NOT NULL REFERENCES questions(question_id),
    topic TEXT NOT NULL,
    selected_option TEXT NOT NULL CHECK(selected_option IN ('A', 'B', 'C', 'D')),
    is_correct INTEGER NOT NULL CHECK(is_correct IN (0, 1)),
    sequence_index INTEGER NOT NULL,
    answered_at TEXT NOT NULL,
    UNIQUE(assessment_id, question_id)
);

CREATE TABLE IF NOT EXISTS practice_responses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    session_id INTEGER REFERENCES learning_sessions(id) ON DELETE SET NULL,
    question_id TEXT NOT NULL REFERENCES questions(question_id),
    topic TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    selected_option TEXT NOT NULL CHECK(selected_option IN ('A', 'B', 'C', 'D')),
    is_correct INTEGER NOT NULL CHECK(is_correct IN (0, 1)),
    recommended_reason TEXT NOT NULL DEFAULT '',
    recommended_model TEXT NOT NULL DEFAULT 'model_c',
    attempt_number INTEGER NOT NULL DEFAULT 1,
    answered_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS skill_mastery (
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

CREATE TABLE IF NOT EXISTS mastery_history (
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

CREATE TABLE IF NOT EXISTS model_predictions (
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

CREATE INDEX IF NOT EXISTS idx_diag_resp_student ON diagnostic_responses(student_id, assessment_id);
CREATE INDEX IF NOT EXISTS idx_prac_resp_student ON practice_responses(student_id, answered_at);
CREATE INDEX IF NOT EXISTS idx_mastery_history_student ON mastery_history(student_id, model_name, id);
CREATE INDEX IF NOT EXISTS idx_model_preds_student ON model_predictions(student_id, model_name, phase);

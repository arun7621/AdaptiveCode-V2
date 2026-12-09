from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd

REQUIRED_CANONICAL_COLUMNS = [
    "student_id",
    "question_id",
    "skill",
    "correct",
    "order_col",
]

CODEWORKOUT_GUIDANCE = (
    "External Dataset Integration Note (e.g., CodeWorkout): Public programming datasets "
    "often store problem/exercise IDs rather than explicit topic labels and may name columns "
    "differently (e.g., 'SubjectID', 'ProblemID', 'Score', 'ServerTimestamp'). Use the column "
    "mapper to assign canonical fields, and join or validate explicit skill/topic tags before "
    "running BKT evaluation."
)


@dataclass(frozen=True)
class PreprocessingReport:
    raw_rows: int
    valid_rows: int
    dropped_missing_rows: int
    duplicate_rows_detected: int
    duplicate_rows_removed: int
    unique_students: int
    unique_questions: int
    unique_skills: int
    overall_correct_rate: float
    order_mode: str
    warnings: list[str]


def _coerce_binary_correct(series: pd.Series) -> pd.Series:
    """Convert common correctness encodings (0/1, True/False, yes/no, correct/incorrect) to {0, 1}."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        valid = numeric.where(numeric.isin([0, 1]))
        return valid

    mapping = {
        "1": 1,
        "true": 1,
        "t": 1,
        "yes": 1,
        "y": 1,
        "correct": 1,
        "0": 0,
        "false": 0,
        "f": 0,
        "no": 0,
        "n": 0,
        "incorrect": 0,
    }
    cleaned = series.astype(str).str.strip().str.lower()
    mapped = cleaned.map(mapping)
    # Fallback for numeric strings like "1.0" / "0.0"
    num_fallback = pd.to_numeric(series, errors="coerce")
    num_fallback = num_fallback.where(num_fallback.isin([0, 1]))
    return mapped.combine_first(num_fallback)


def preprocess_interaction_dataset(
    df_raw: pd.DataFrame,
    column_mapping: Mapping[str, str],
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, PreprocessingReport]:
    """
    Validate, clean, deduplicate, and chronologically sort an external interaction CSV.

    column_mapping keys:
      - student_id: source column name
      - question_id: source column name
      - skill: source column name
      - correct: source column name
      - order_col: source column name (timestamp or numeric sequence_index)
    """
    warnings: list[str] = []
    for req in REQUIRED_CANONICAL_COLUMNS:
        src = column_mapping.get(req)
        if not src or src not in df_raw.columns:
            raise ValueError(f"Missing or invalid column mapping for '{req}': '{src}'.")

    raw_count = len(df_raw)
    if raw_count == 0:
        raise ValueError("Uploaded dataset has 0 rows.")

    df = pd.DataFrame(
        {
            "student_id": df_raw[column_mapping["student_id"]],
            "question_id": df_raw[column_mapping["question_id"]],
            "skill": df_raw[column_mapping["skill"]],
            "correct_raw": df_raw[column_mapping["correct"]],
            "order_raw": df_raw[column_mapping["order_col"]],
        }
    )

    # Trim strings and turn blank strings into NA
    for col in ("student_id", "question_id", "skill", "order_raw"):
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype(str).str.strip()
            df.loc[df[col].isin(["", "nan", "None", "NA", "null"]), col] = pd.NA

    df["correct"] = _coerce_binary_correct(df["correct_raw"])

    # Determine ordering mode: numeric sequence_index vs parseable timestamp
    numeric_order = pd.to_numeric(df["order_raw"], errors="coerce")
    if numeric_order.notna().mean() >= 0.9:
        order_mode = "sequence_index"
        df["order_key"] = numeric_order
    else:
        parsed_ts = pd.to_datetime(df["order_raw"], errors="coerce", utc=True)
        order_mode = "timestamp"
        df["order_key"] = parsed_ts

    required_clean_cols = ["student_id", "question_id", "skill", "correct", "order_key"]
    valid_mask = df[required_clean_cols].notna().all(axis=1)
    dropped_missing = int((~valid_mask).sum())
    if dropped_missing > 0:
        warnings.append(
            f"Removed {dropped_missing} row(s) with missing values, invalid correctness labels, or unparseable {order_mode}."
        )

    df = df.loc[valid_mask].copy()
    if df.empty:
        raise ValueError("No valid rows remain after missing-value and type validation.")

    df["student_id"] = df["student_id"].astype(str)
    df["question_id"] = df["question_id"].astype(str)
    df["skill"] = df["skill"].astype(str)
    df["correct"] = df["correct"].astype(int)

    # Detect duplicates on (student_id, question_id, skill, order_key)
    dup_mask = df.duplicated(subset=["student_id", "question_id", "skill", "order_key"], keep="first")
    dup_detected = int(dup_mask.sum())
    dup_removed = 0
    if dup_detected > 0:
        if drop_duplicates:
            df = df.loc[~dup_mask].copy()
            dup_removed = dup_detected
            warnings.append(f"Removed {dup_removed} duplicate interaction row(s).")
        else:
            warnings.append(f"Detected {dup_detected} duplicate interaction row(s) (kept).")

    # Chronological ordering per student (mergesort preserves deterministic ties)
    df = df.sort_values(
        by=["student_id", "order_key", "skill", "question_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    df["sequence_index"] = df.groupby(["student_id", "skill"]).cumcount() + 1

    report = PreprocessingReport(
        raw_rows=raw_count,
        valid_rows=len(df),
        dropped_missing_rows=dropped_missing,
        duplicate_rows_detected=dup_detected,
        duplicate_rows_removed=dup_removed,
        unique_students=int(df["student_id"].nunique()),
        unique_questions=int(df["question_id"].nunique()),
        unique_skills=int(df["skill"].nunique()),
        overall_correct_rate=float(df["correct"].mean()),
        order_mode=order_mode,
        warnings=warnings,
    )

    clean_df = df[["student_id", "question_id", "skill", "correct", "order_raw", "sequence_index"]].rename(
        columns={"order_raw": "original_order_value"}
    )
    return clean_df, report

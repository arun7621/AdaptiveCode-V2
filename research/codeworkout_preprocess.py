from __future__ import annotations

import json
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARCHIVE_PATH = PROJECT_ROOT / "data" / "raw" / "S19_All_Release_2_10_22.zip"
DEFAULT_S19_ARCHIVE = PROJECT_ROOT / "data" / "raw" / "S19_All_Release_2_10_22.zip"
DEFAULT_F19_ARCHIVE = PROJECT_ROOT / "data" / "raw" / "F19_Release_All_05_23_22.zip"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_DOCS_REPORT_PATH = PROJECT_ROOT / "docs" / "codeworkout_inspection_report.md"

REQUIRED_MAIN_COLUMNS = [
    "Order",
    "SubjectID",
    "ServerTimestamp",
    "AssignmentID",
    "ProblemID",
    "IsEventOrderingConsistent",
    "EventType",
    "Score",
    "EventID",
]

SKILL_PROXY_NOTE = (
    "LIMITATION — ASSIGNMENT PROXY SKILLS ONLY: Verified problem-level programming concept "
    "(knowledge component) annotations are not present in the CodeWorkout archive. "
    "The 'skill' column uses assignment-level proxy groups (AssignmentGroup_<AssignmentID>) "
    "and MUST NOT be treated as verified conceptual topics. A separate manual mapping template "
    "is maintained at data/processed/codeworkout_problem_skill_template.csv."
)

LEAKAGE_EXCLUSION_NOTE = (
    "LEAKAGE PREVENTION: Final grades (Subject.csv X-Grade) and future-derived labels/counts "
    "(early.csv / late.csv Attempts, CorrectEventually, Label) are strictly excluded from "
    "processed modeling inputs."
)


@dataclass(frozen=True)
class CodeWorkoutInspectionReport:
    archive_path: str
    generated_at_utc: str
    cohort: str
    maintable_member: str
    total_maintable_events: int
    event_type_counts: dict[str, int]
    run_program_events: int
    student_count: int
    problem_count: int
    assignment_count: int
    assignment_problem_counts: dict[str, int]
    missing_values_in_run_program: dict[str, int]
    score_min: float
    score_max: float
    full_score_attempts: int
    partial_score_attempts: int
    zero_score_attempts: int
    all_attempts_correct_rate: float
    first_attempts_count: int
    first_attempts_correct_count: int
    first_attempts_correct_rate: float
    repeated_attempt_pairs: int
    max_attempts_per_student_problem: int
    mean_attempts_per_student_problem: float
    median_attempts_per_student_problem: float
    metadata_properties: dict[str, str]
    timezone_values: list[str]
    timestamp_min: str
    timestamp_max: str
    unparseable_timestamps: int
    student_timestamp_ties: int
    student_problem_timestamp_ties: int
    student_problem_timestamp_order_ties: int
    order_timestamp_inversion_groups: int
    skill_annotations_found: bool
    skill_inspection_summary: dict[str, list[str]]
    limitations: list[str]


def _clean_id(series: pd.Series) -> pd.Series:
    """Convert numeric or string IDs (e.g., 439.0 -> '439') cleanly without trailing '.0'."""
    if pd.api.types.is_numeric_dtype(series):
        non_null = series.dropna()
        if (non_null % 1 == 0).all():
            return series.astype("Int64").astype(str)
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def infer_cohort_from_path(archive_path: str | Path) -> str:
    """Infer cohort label ('S19' or 'F19') from archive filename when not specified."""
    name = Path(archive_path).name.upper()
    if "S19" in name:
        return "S19"
    if "F19" in name:
        return "F19"
    return "UNKNOWN"


def locate_archive_member(namelist: list[str], suffix: str) -> str | None:
    """
    Locate an archive member ending with `suffix` (case-normalized on forward slashes),
    supporting both root `Data/...` (S19) and nested `All/Data/...` (F19) layouts.
    """
    norm_suffix = suffix.lstrip("/")
    matches = [
        name
        for name in namelist
        if not name.endswith("/") and (name == norm_suffix or name.endswith("/" + norm_suffix))
    ]
    if not matches:
        return None
    # Prefer shortest path if multiple matches exist
    matches.sort(key=lambda s: (len(s.split("/")), s))
    return matches[0]


def _inspect_archive_files(z: zipfile.ZipFile) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Read DatasetMetadata.csv and inspect columns of all CSVs in the archive without modifying them."""
    namelist = z.namelist()
    meta_props: dict[str, str] = {}
    meta_member = locate_archive_member(namelist, "Data/DatasetMetadata.csv")
    if meta_member is not None:
        with z.open(meta_member) as f:
            meta_df = pd.read_csv(f)
            if {"Property", "Value"}.issubset(meta_df.columns):
                meta_props = {
                    str(row["Property"]): str(row["Value"])
                    for _, row in meta_df.iterrows()
                }

    csv_columns: dict[str, list[str]] = {}
    for name in sorted(namelist):
        if name.lower().endswith(".csv"):
            with z.open(name) as f:
                header_df = pd.read_csv(f, nrows=0)
                csv_columns[name] = header_df.columns.tolist()

    return meta_props, csv_columns


def load_maintable_from_archive(
    archive_path: str | Path = DEFAULT_ARCHIVE_PATH,
) -> tuple[pd.DataFrame, dict[str, str], dict[str, list[str]], str]:
    """
    Automatically locate and read MainTable.csv and archive metadata read-only
    from a CodeWorkout release zip (supporting Data/MainTable.csv or <prefix>/Data/MainTable.csv).
    """
    zpath = Path(archive_path)
    if not zpath.exists():
        raise FileNotFoundError(f"CodeWorkout archive not found: {zpath}")

    with zipfile.ZipFile(zpath, "r") as z:
        maintable_member = locate_archive_member(z.namelist(), "Data/MainTable.csv")
        if maintable_member is None:
            raise FileNotFoundError(f"Data/MainTable.csv not found inside {zpath}")
        meta_props, csv_columns = _inspect_archive_files(z)
        with z.open(maintable_member) as f:
            maintable = pd.read_csv(f)

    missing_cols = [c for c in REQUIRED_MAIN_COLUMNS if c not in maintable.columns]
    if missing_cols:
        raise ValueError(f"{maintable_member} missing required columns: {missing_cols}")

    return maintable, meta_props, csv_columns, maintable_member


def preprocess_codeworkout_dataframe(
    maintable: pd.DataFrame,
    meta_props: dict[str, str] | None = None,
    csv_columns: dict[str, list[str]] | None = None,
    archive_label: str = str(DEFAULT_ARCHIVE_PATH),
    cohort: str | None = None,
    namespace_student_ids: bool = True,
    maintable_member: str = "Data/MainTable.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, CodeWorkoutInspectionReport]:
    """
    Filter Run.Program events, map canonical columns, validate scores & chronology,
    create all-attempts and first-attempt variants, and build a problem-skill template.

    When `cohort` is specified (e.g., 'S19' or 'F19'):
      - Adds a `cohort` column containing the cohort tag.
      - Namespaces `student_id` as `<cohort>_<raw_student_id>` when `namespace_student_ids=True`
        to prevent cross-cohort student identifier collisions, while preserving `raw_student_id`.
    """
    meta_props = meta_props or {}
    csv_columns = csv_columns or {}
    cohort_label = cohort.strip().upper() if cohort else ""

    total_events = len(maintable)
    event_counts = {str(k): int(v) for k, v in maintable["EventType"].value_counts(dropna=False).items()}

    rp = maintable[maintable["EventType"] == "Run.Program"].copy()
    if rp.empty:
        raise ValueError("No rows found with EventType == 'Run.Program'.")

    tracked_cols = [
        "SubjectID",
        "ProblemID",
        "ServerTimestamp",
        "AssignmentID",
        "EventID",
        "Order",
        "Score",
        "IsEventOrderingConsistent",
    ]
    missing_counts = {col: int(rp[col].isna().sum()) for col in tracked_cols if col in rp.columns}

    # Validate required fields have no missing values
    for req_col in ("SubjectID", "ProblemID", "ServerTimestamp", "AssignmentID", "EventID", "Order"):
        if rp[req_col].isna().any():
            raise ValueError(f"Found missing values in required field '{req_col}' among Run.Program events.")

    # Validate Score range [0.0, 1.0]
    rp["original_score"] = pd.to_numeric(rp["Score"], errors="coerce")
    if rp["original_score"].isna().any():
        raise ValueError("Found missing or non-numeric Score values among Run.Program events.")
    if ((rp["original_score"] < 0.0) | (rp["original_score"] > 1.0)).any():
        raise ValueError("Found Score values outside valid range [0.0, 1.0].")

    raw_student_ids = rp["SubjectID"].astype(str).str.strip()
    if cohort_label and namespace_student_ids:
        namespaced_ids = cohort_label + "_" + raw_student_ids
    else:
        namespaced_ids = raw_student_ids

    mapped = pd.DataFrame(
        {
            "student_id": namespaced_ids,
            "raw_student_id": raw_student_ids,
            "question_id": _clean_id(rp["ProblemID"]),
            "timestamp": rp["ServerTimestamp"].astype(str).str.strip(),
            "assignment_id": _clean_id(rp["AssignmentID"]),
            "event_id": _clean_id(rp["EventID"]),
            "source_order": pd.to_numeric(rp["Order"], errors="raise").astype(int),
            "original_score": rp["original_score"].astype(float),
        }
    )
    if cohort_label:
        mapped["cohort"] = cohort_label
    mapped["correct"] = (mapped["original_score"] == 1.0).astype(int)

    # Assignment-level proxy skill (NOT verified conceptual skill)
    mapped["skill"] = "AssignmentGroup_" + mapped["assignment_id"]
    mapped["skill_type"] = "ASSIGNMENT_PROXY_NOT_VERIFIED_CONCEPT"

    # Parse timestamps for chronological ordering
    parsed_ts = pd.to_datetime(mapped["timestamp"], errors="coerce", utc=True)
    unparseable_ts = int(parsed_ts.isna().sum())
    if unparseable_ts > 0:
        raise ValueError(f"Found {unparseable_ts} unparseable ServerTimestamp values.")
    mapped["_ts_utc"] = parsed_ts

    # Chronology diagnostics before sorting
    student_ts_ties = int(mapped.duplicated(subset=["student_id", "_ts_utc"], keep=False).sum())
    sp_ts_ties = int(mapped.duplicated(subset=["student_id", "question_id", "_ts_utc"], keep=False).sum())
    spo_ties = int(
        mapped.duplicated(subset=["student_id", "question_id", "_ts_utc", "source_order"], keep=False).sum()
    )

    inversions = 0
    for (_, _, _), grp in mapped.groupby(["student_id", "assignment_id", "question_id"], sort=False):
        g_ts = grp.sort_values(["_ts_utc", "source_order", "event_id"], kind="mergesort")
        if not g_ts["source_order"].is_monotonic_increasing:
            inversions += 1

    # Global chronological sort per student: timestamp primary, source_order + event_id deterministic tie-breakers
    all_attempts = mapped.sort_values(
        by=["student_id", "_ts_utc", "source_order", "event_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    all_attempts["attempt_number"] = all_attempts.groupby(["student_id", "question_id"]).cumcount() + 1
    all_attempts["sequence_index"] = all_attempts.groupby(["student_id", "skill"]).cumcount() + 1
    all_attempts["global_student_seq"] = all_attempts.groupby("student_id").cumcount() + 1

    # Variant 2: First chronological attempt per (student_id, question_id)
    first_attempts = (
        all_attempts.groupby(["student_id", "question_id"], sort=False, as_index=False)
        .first()
        .sort_values(by=["student_id", "_ts_utc", "source_order", "event_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    first_attempts["sequence_index"] = first_attempts.groupby(["student_id", "skill"]).cumcount() + 1
    first_attempts["global_student_seq"] = first_attempts.groupby("student_id").cumcount() + 1

    sp_counts = all_attempts.groupby(["student_id", "question_id"]).size()
    repeated_pairs = int((sp_counts > 1).sum())

    # Problem-to-skill manual mapping template (no fabricated concept labels)
    prob_stats = (
        first_attempts.groupby(["assignment_id", "question_id"], as_index=False)
        .agg(
            unique_students=("student_id", "nunique"),
            first_attempt_correct_rate=("correct", "mean"),
        )
    )
    total_att_by_prob = (
        all_attempts.groupby("question_id", as_index=False)
        .agg(
            total_run_program_attempts=("event_id", "count"),
            all_attempt_correct_rate=("correct", "mean"),
        )
    )
    template_df = prob_stats.merge(total_att_by_prob, on="question_id", how="left")
    template_df["assignment_proxy_skill"] = "AssignmentGroup_" + template_df["assignment_id"]
    template_df["verified_concept_skill"] = ""
    template_df["validation_status"] = "PENDING_MANUAL_VALIDATION"
    template_df["notes"] = f"No concept/KC annotation provided in {Path(archive_label).name}"
    template_df["_sort_aid"] = pd.to_numeric(template_df["assignment_id"], errors="coerce").fillna(0)
    template_df["_sort_qid"] = pd.to_numeric(template_df["question_id"], errors="coerce").fillna(0)
    template_df = (
        template_df.sort_values(by=["_sort_aid", "_sort_qid", "question_id"], kind="mergesort")
        .drop(columns=["_sort_aid", "_sort_qid"])
        .reset_index(drop=True)
    )

    concept_keywords = ("skill", "kc", "concept", "knowledge_component", "topic")
    skill_annotations_found = any(
        any(kw in col.lower() for kw in concept_keywords)
        for cols in csv_columns.values()
        for col in cols
    )

    tz_vals = (
        sorted(rp["ServerTimezone"].dropna().astype(str).unique().tolist())
        if "ServerTimezone" in rp.columns
        else []
    )
    assign_prob_counts = {
        str(k): int(v)
        for k, v in all_attempts.groupby("assignment_id")["question_id"].nunique().items()
    }

    full_count = int((all_attempts["original_score"] == 1.0).sum())
    partial_count = int(((all_attempts["original_score"] > 0.0) & (all_attempts["original_score"] < 1.0)).sum())
    zero_count = int((all_attempts["original_score"] == 0.0).sum())

    export_cols = [
        "student_id",
        "question_id",
        "skill",
        "skill_type",
        "assignment_id",
        "correct",
        "original_score",
        "timestamp",
        "source_order",
        "event_id",
        "attempt_number",
        "sequence_index",
        "global_student_seq",
    ]
    if cohort_label:
        export_cols = ["cohort", "raw_student_id"] + export_cols

    all_out = all_attempts[export_cols].copy()
    first_out = first_attempts[export_cols].copy()

    report = CodeWorkoutInspectionReport(
        archive_path=archive_label,
        generated_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        cohort=cohort_label or "UNSPECIFIED",
        maintable_member=maintable_member,
        total_maintable_events=total_events,
        event_type_counts=event_counts,
        run_program_events=len(all_out),
        student_count=int(all_out["student_id"].nunique()),
        problem_count=int(all_out["question_id"].nunique()),
        assignment_count=int(all_out["assignment_id"].nunique()),
        assignment_problem_counts=assign_prob_counts,
        missing_values_in_run_program=missing_counts,
        score_min=float(all_out["original_score"].min()),
        score_max=float(all_out["original_score"].max()),
        full_score_attempts=full_count,
        partial_score_attempts=partial_count,
        zero_score_attempts=zero_count,
        all_attempts_correct_rate=float(all_out["correct"].mean()),
        first_attempts_count=len(first_out),
        first_attempts_correct_count=int(first_out["correct"].sum()),
        first_attempts_correct_rate=float(first_out["correct"].mean()),
        repeated_attempt_pairs=repeated_pairs,
        max_attempts_per_student_problem=int(sp_counts.max()),
        mean_attempts_per_student_problem=float(sp_counts.mean()),
        median_attempts_per_student_problem=float(sp_counts.median()),
        metadata_properties=meta_props,
        timezone_values=tz_vals,
        timestamp_min=str(all_attempts["_ts_utc"].min()),
        timestamp_max=str(all_attempts["_ts_utc"].max()),
        unparseable_timestamps=unparseable_ts,
        student_timestamp_ties=student_ts_ties,
        student_problem_timestamp_ties=sp_ts_ties,
        student_problem_timestamp_order_ties=spo_ties,
        order_timestamp_inversion_groups=inversions,
        skill_annotations_found=skill_annotations_found,
        skill_inspection_summary=csv_columns,
        limitations=[
            SKILL_PROXY_NOTE,
            LEAKAGE_EXCLUSION_NOTE,
            (
                f"CHRONOLOGY NOTE: DatasetMetadata specifies EventOrderScope=Restricted "
                f"({meta_props.get('EventOrderScopeColumns', 'SubjectID;AssignmentID;ProblemID')}). "
                f"ServerTimestamp is used for cross-problem ordering, with source_order and event_id "
                f"breaking {sp_ts_ties} same-second timestamp ties; {inversions} restricted groups showed "
                f"minor order-vs-timestamp inversions."
            ),
            (
                f"PARTIAL SCORE BINARIZATION: {partial_count} Run.Program events had partial scores "
                f"(0 < Score < 1.0) and were mapped to binary correct=0 under strict Score == 1.0."
            ),
        ],
    )
    return all_out, first_out, template_df, report


def _render_markdown_report(report: CodeWorkoutInspectionReport) -> str:
    lines = [
        f"# CodeWorkout ({report.cohort}) Dataset Inspection & Preprocessing Report",
        "",
        f"- **Archive:** `{report.archive_path}` (`{report.maintable_member}`, read-only)",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        "",
        "## 1. Verified Dataset Statistics",
        "",
        f"- **Total events in `MainTable.csv`:** {report.total_maintable_events:,}",
        f"- **Event types:** {report.event_type_counts}",
        f"- **Valid `Run.Program` interactions:** {report.run_program_events:,} (`Compile` and `Compile.Error` excluded)",
        f"- **Unique students (`SubjectID`):** {report.student_count:,}",
        f"- **Unique programming problems (`ProblemID`):** {report.problem_count}",
        f"- **Assignments (`AssignmentID`):** {report.assignment_count} ({report.assignment_problem_counts} problems per assignment)",
        "",
        "## 2. Correctness & Score Distribution",
        "",
        f"- **Score range:** `[{report.score_min}, {report.score_max}]` (missing scores: {report.missing_values_in_run_program.get('Score', 0)})",
        f"- **Full-score attempts (`Score == 1.0` -> `correct = 1`):** {report.full_score_attempts:,} ({report.all_attempts_correct_rate * 100:.2f}%)",
        f"- **Partial-score attempts (`0 < Score < 1.0` -> `correct = 0`):** {report.partial_score_attempts:,}",
        f"- **Zero-score attempts (`Score == 0.0` -> `correct = 0`):** {report.zero_score_attempts:,}",
        "",
        "## 3. Comparison of Preprocessing Variants (Repeated-Attempt Impact)",
        "",
        "| Variant | Rows | Correct (`Score == 1.0`) | Correctness Rate | Mean Interactions / (Student, Assignment) |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| **All Valid `Run.Program` Attempts** | {report.run_program_events:,} | {report.full_score_attempts:,} | {report.all_attempts_correct_rate * 100:.2f}% | {report.run_program_events / max(report.student_count * report.assignment_count, 1):.2f} |",
        f"| **First Attempt per `(Student, Problem)`** | {report.first_attempts_count:,} | {report.first_attempts_correct_count:,} | {report.first_attempts_correct_rate * 100:.2f}% | {report.first_attempts_count / max(report.student_count * report.assignment_count, 1):.2f} |",
        "",
        f"- **Unique `(student_id, question_id)` pairs:** {report.first_attempts_count:,}",
        f"- **Pairs with repeated attempts (> 1 `Run.Program`):** {report.repeated_attempt_pairs:,}",
        f"- **Attempts per `(student, problem)`:** mean = {report.mean_attempts_per_student_problem:.3f}, median = {report.median_attempts_per_student_problem:.1f}, max = {report.max_attempts_per_student_problem}",
        "",
        "## 4. Missing-Value Audit (`Run.Program` Required Columns)",
        "",
        f"- Missing counts: `{report.missing_values_in_run_program}`",
        "",
        "## 5. Chronology Validation",
        "",
        f"- **Metadata:** `{report.metadata_properties}`",
        f"- **Timestamp span (UTC):** `{report.timestamp_min}` to `{report.timestamp_max}` (timezones observed: {report.timezone_values}; unparseable: {report.unparseable_timestamps})",
        f"- **Rows sharing `(student_id, timestamp)`:** {report.student_timestamp_ties}",
        f"- **Rows sharing `(student_id, question_id, timestamp)`:** {report.student_problem_timestamp_ties}",
        f"- **Rows sharing `(student_id, question_id, timestamp, source_order)`:** {report.student_problem_timestamp_order_ties}",
        f"- **Restricted groups with `source_order` vs `timestamp` inversions:** {report.order_timestamp_inversion_groups}",
        "",
        "## 6. Skill Annotation Inspection & Limitations",
        "",
        f"- **Verified concept/KC annotations found in archive:** `{report.skill_annotations_found}`",
        "- **Inspected archive CSV schemas:**",
    ]
    for fname, cols in report.skill_inspection_summary.items():
        lines.append(f"  - `{fname}`: `{cols}`")
    lines.extend(["", "## 7. Preprocessing Decisions & Documented Limitations", ""])
    for lim in report.limitations:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def run_codeworkout_preprocessing(
    archive_path: str | Path = DEFAULT_ARCHIVE_PATH,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    docs_report_path: str | Path | None = DEFAULT_DOCS_REPORT_PATH,
    cohort: str | None = None,
    file_prefix: str = "codeworkout",
    namespace_student_ids: bool = True,
    write_template: bool = True,
) -> CodeWorkoutInspectionReport:
    """
    Execute end-to-end CodeWorkout extraction, preprocessing, and report generation
    for a single cohort archive.
    """
    maintable, meta_props, csv_columns, maintable_member = load_maintable_from_archive(archive_path)
    resolved_cohort = cohort or (infer_cohort_from_path(archive_path) if file_prefix != "codeworkout" else None)

    all_out, first_out, template_df, report = preprocess_codeworkout_dataframe(
        maintable=maintable,
        meta_props=meta_props,
        csv_columns=csv_columns,
        archive_label=str(archive_path),
        cohort=resolved_cohort,
        namespace_student_ids=namespace_student_ids,
        maintable_member=maintable_member,
    )

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_out.to_csv(out_dir / f"{file_prefix}_all_attempts.csv", index=False)
    first_out.to_csv(out_dir / f"{file_prefix}_first_attempts.csv", index=False)
    if write_template:
        template_df.to_csv(out_dir / f"{file_prefix}_problem_skill_template.csv", index=False)
    (out_dir / f"{file_prefix}_inspection_report.json").write_text(
        json.dumps(asdict(report), indent=2),
        encoding="utf-8",
    )

    if docs_report_path is not None:
        doc_path = Path(docs_report_path)
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(_render_markdown_report(report), encoding="utf-8")

    return report


def run_cohort_preprocessing(
    cohort: str,
    archive_path: str | Path,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
) -> CodeWorkoutInspectionReport:
    """Generate cohort-prefixed V2 processed datasets (e.g., codeworkout_s19_*.csv or codeworkout_f19_*.csv)."""
    c_upper = cohort.strip().upper()
    c_lower = c_upper.lower()
    return run_codeworkout_preprocessing(
        archive_path=archive_path,
        processed_dir=processed_dir,
        docs_report_path=None,
        cohort=c_upper,
        file_prefix=f"codeworkout_{c_lower}",
        namespace_student_ids=True,
        write_template=False,
    )


if __name__ == "__main__":
    rep = run_codeworkout_preprocessing()
    print(
        f"Processed CodeWorkout ({rep.cohort}): {rep.run_program_events} all attempts, "
        f"{rep.first_attempts_count} first attempts, {rep.student_count} students, "
        f"{rep.problem_count} problems across {rep.assignment_count} assignment groups."
    )

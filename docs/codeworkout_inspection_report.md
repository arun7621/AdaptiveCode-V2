# CodeWorkout Spring 2019 (S19) Dataset Inspection & Preprocessing Report

- **Archive:** `data\raw\S19_All_Release_2_10_22.zip` (read-only; original archive unmodified)
- **Generated (UTC):** `2026-12-03T12:20:56+00:00`

## 1. Verified Dataset Statistics

- **Total events in `Data/MainTable.csv`:** 201,570
- **Event types:** {'Run.Program': 69627, 'Compile': 69627, 'Compile.Error': 62316}
- **Valid `Run.Program` interactions:** 69,627 (`Compile` and `Compile.Error` excluded)
- **Unique students (`SubjectID`):** 413
- **Unique programming problems (`ProblemID`):** 50
- **Assignments (`AssignmentID`):** 5 ({'439': 10, '487': 10, '492': 10, '494': 10, '502': 10} problems per assignment)

## 2. Correctness & Score Distribution

- **Score range:** `[0.0, 1.0]` (missing scores: 0)
- **Full-score attempts (`Score == 1.0` -> `correct = 1`):** 16,490 (23.68%)
- **Partial-score attempts (`0 < Score < 1.0` -> `correct = 0`):** 23,298
- **Zero-score attempts (`Score == 0.0` -> `correct = 0`):** 29,839

## 3. Comparison of Preprocessing Variants (Repeated-Attempt Impact)

| Variant | Rows | Correct (`Score == 1.0`) | Correctness Rate | Mean Interactions / (Student, Assignment) |
| :--- | ---: | ---: | ---: | ---: |
| **All Valid `Run.Program` Attempts** | 69,627 | 16,490 | 23.68% | 33.72 |
| **First Attempt per `(Student, Problem)`** | 16,179 | 6,515 | 40.27% | 7.83 |

- **Unique `(student_id, question_id)` pairs:** 16,179
- **Pairs with repeated attempts (> 1 `Run.Program`):** 9,866
- **Attempts per `(student, problem)`:** mean = 4.304, median = 2.0, max = 93

## 4. Missing-Value Audit (`Run.Program` Required Columns)

- Missing counts: `{'SubjectID': 0, 'ProblemID': 0, 'ServerTimestamp': 0, 'AssignmentID': 0, 'EventID': 0, 'Order': 0, 'Score': 0, 'IsEventOrderingConsistent': 0}`

## 5. Chronology Validation

- **Metadata:** `{'Version': '6', 'IsEventOrderingConsistent': 'TRUE', 'EventOrderScope': 'Restricted', 'EventOrderScopeColumns': 'SubjectID;AssignmentID;ProblemID', 'CodeStateRepresentation': 'Table'}`
- **Timestamp span (UTC):** `2019-02-20 17:40:39+00:00` to `2019-05-06 03:58:44+00:00` (timezones observed: ['0', 'UTC']; unparseable: 0)
- **Rows sharing `(student_id, timestamp)`:** 673
- **Rows sharing `(student_id, question_id, timestamp)`:** 673
- **Rows sharing `(student_id, question_id, timestamp, source_order)`:** 0
- **Restricted groups with `source_order` vs `timestamp` inversions:** 3

Because `EventOrderScope` is `Restricted` to `SubjectID;AssignmentID;ProblemID`, `ServerTimestamp` is used as the primary global sequence key, with `source_order` and `event_id` breaking same-second ties deterministically.

## 6. Skill Annotation Inspection & Limitations

- **Verified concept/KC annotations found in archive:** `False`
- **Inspected archive CSV schemas:**
  - `Data/CodeStates/CodeStates.csv`: `['CodeStateID', 'Code']`
  - `Data/DatasetMetadata.csv`: `['Property', 'Value']`
  - `Data/LinkTables/Subject.csv`: `['SubjectID', 'X-Grade']`
  - `Data/MainTable.csv`: `['Order', 'SubjectID', 'ToolInstances', 'ServerTimestamp', 'ServerTimezone', 'CourseID', 'CourseSectionID', 'AssignmentID', 'ProblemID', 'CodeStateID', 'IsEventOrderingConsistent', 'EventType', 'Score', 'Compile.Result', 'CompileMessageType', 'CompileMessageData', 'EventID', 'ParentEventID', 'SourceLocation']`
  - `early.csv`: `['SubjectID', 'AssignmentID', 'ProblemID', 'Attempts', 'CorrectEventually', 'Label']`
  - `late.csv`: `['SubjectID', 'AssignmentID', 'ProblemID', 'Attempts', 'CorrectEventually', 'Label']`

## 7. Preprocessing Decisions & Documented Limitations

- LIMITATION — ASSIGNMENT PROXY SKILLS ONLY: Verified problem-level programming concept (knowledge component) annotations are not present in S19_All_Release_2_10_22.zip. The 'skill' column uses assignment-level proxy groups (AssignmentGroup_<AssignmentID>) and MUST NOT be treated as verified conceptual topics. A separate manual mapping template is generated at data/processed/codeworkout_problem_skill_template.csv.
- LEAKAGE PREVENTION: Final grades (Subject.csv X-Grade) and future-derived labels/counts (early.csv / late.csv Attempts, CorrectEventually, Label) are strictly excluded from processed modeling inputs.
- CHRONOLOGY NOTE: DatasetMetadata specifies EventOrderScope=Restricted (SubjectID;AssignmentID;ProblemID). ServerTimestamp is used for cross-problem ordering, with source_order and event_id breaking 673 same-second timestamp ties; 3 restricted groups showed minor order-vs-timestamp inversions.
- PARTIAL SCORE BINARIZATION: 23298 Run.Program events had partial scores (0 < Score < 1.0) and were mapped to binary correct=0 under strict Score == 1.0.

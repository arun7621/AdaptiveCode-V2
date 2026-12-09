# AdaptiveCode V2 — Multi-Cohort Preprocessing Report

- **Generated (UTC):** `2026-12-08T18:40:02+00:00`

## 1. Archive Discovery & Input Checksums

| Cohort | Archive Path | Located MainTable | SHA-256 |
| :--- | :--- | :--- | :--- |
| `S19` | `data\raw\S19_All_Release_2_10_22.zip` | `Data/MainTable.csv` | `c0c21654766c05da4f1beb691ca152181e3b08679855dc70ea7cea01a500cec1` |
| `F19` | `data\raw\F19_Release_All_05_23_22.zip` | `All/Data/MainTable.csv` | `93d6ad75bf2a1f495fb341e12b25e21cb531348b95c53c69a1c92cb4b261db4c` |

## 2. Identical Preprocessing Policy Across Cohorts

1. Automatically locate `Data/MainTable.csv` (matching root `Data/MainTable.csv` in S19 and `All/Data/MainTable.csv` in F19) and `Data/DatasetMetadata.csv` read-only.
2. Filter strictly to `EventType == 'Run.Program'` (excluding `Compile` and `Compile.Error`).
3. Validate zero missing values in required fields and `original_score` in `[0.0, 1.0]`.
4. Binarize `correct = 1` if `Score == 1.0` else `0` while preserving `original_score`.
5. Sort globally per student by parsed UTC `ServerTimestamp`, breaking same-second ties deterministically with `source_order` and `event_id` (required because `DatasetMetadata.csv` sets `EventOrderScope=Restricted` on `SubjectID;AssignmentID;ProblemID`).
6. Label `skill = 'AssignmentGroup_' + assignment_id` with `skill_type = 'ASSIGNMENT_PROXY_NOT_VERIFIED_CONCEPT'` (neither archive contains verified programming concept labels).
7. Add `cohort` (`S19` / `F19`) and namespace `student_id = '<cohort>_<SubjectID>'` while retaining `raw_student_id`.
8. Strictly exclude leakage fields (`Subject.csv` `X-Grade` and `early.csv`/`late.csv` `Attempts`, `CorrectEventually`, `Label`).

## 3. Generated Processed Artifacts & Checksums

| Output File | Rows | Students | Correct Rate | SHA-256 |
| :--- | ---: | ---: | ---: | :--- |
| `data\processed\codeworkout_s19_first_attempts.csv` | 16,179 | 413 | 40.27% | `f7dc52d14186ea8921ac8269a31ea39efc8174e26ac76d355796e4d967c52fe9` |
| `data\processed\codeworkout_s19_all_attempts.csv` | 69,627 | 413 | 23.68% | `a65b938815e9709e8aae3be5d6b079cbb7b945e10efe59165864bc0028be7441` |
| `data\processed\codeworkout_f19_first_attempts.csv` | 24,032 | 506 | 35.05% | `f6c1ad6812776388332e9e746d5b3783c177a79806c88aa63c33727f9dcd668f` |
| `data\processed\codeworkout_f19_all_attempts.csv` | 125,578 | 506 | 19.65% | `b237f682d03c0d095bd88d62b98cbe36f116fad0bb7aaace8cf91104661c0fb4` |

## 4. Documented Limitations

- LIMITATION — ASSIGNMENT PROXY SKILLS ONLY: Verified problem-level programming concept (knowledge component) annotations are not present in the CodeWorkout archive. The 'skill' column uses assignment-level proxy groups (AssignmentGroup_<AssignmentID>) and MUST NOT be treated as verified conceptual topics. A separate manual mapping template is maintained at data/processed/codeworkout_problem_skill_template.csv.
- LEAKAGE PREVENTION: Final grades (Subject.csv X-Grade) and future-derived labels/counts (early.csv / late.csv Attempts, CorrectEventually, Label) are strictly excluded from processed modeling inputs.
- V1 experimental outputs (`results/real_codeworkout_s19/`) and V1 processed files remain completely untouched.

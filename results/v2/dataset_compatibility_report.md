# AdaptiveCode V2 — Cross-Semester Dataset Compatibility Report (S19 vs. F19)

- **Generated (UTC):** `2026-12-08T18:40:02+00:00`
- **Cohorts:** Spring 2019 (`S19`) and Fall 2019 (`F19`)

## 1. Identifier & Structural Compatibility

| Check | Spring 2019 (S19) | Fall 2019 (F19) | Overlap / Consistency |
| :--- | ---: | ---: | :--- |
| **Unique Students (`SubjectID`)** | 413 | 506 | Raw overlap = **0**; Namespaced overlap = **0** |
| **Unique Problems (`ProblemID`)** | 50 | 50 | Overlap = **50** (identical set: `True`) |
| **Assignments (`AssignmentID`)** | 5 | 5 | Overlap = **5** (identical set: `True`) |
| **Problem -> Assignment Map** | 50 pairs | 50 pairs | Identical mapping: `True` |

> **IMPORTANT: Identical ProblemID and AssignmentID sets across S19 and F19 do NOT establish unchanged question text, test cases, or instructor grading policies, as problem prompt text and test suites are not included in the release archives.**

## 2. Score Distribution & First-Attempt Correctness Shift

| Metric | S19 | F19 | Difference (F19 − S19) |
| :--- | ---: | ---: | ---: |
| **All `Run.Program` Events** | 69,627 | 125,578 | +55,951 |
| **Full-Score (`Score == 1.0`)** | 16,490 (23.68%) | 24,680 (19.65%) | -4.03 pp |
| **Partial-Score (`0 < Score < 1.0`)** | 23,298 | 46,284 | +22,986 |
| **Zero-Score (`Score == 0.0`)** | 29,839 | 54,614 | +24,775 |
| **Mean Original Score** | 0.4216 ± 0.4281 | 0.3971 ± 0.4155 | -0.0245 |
| **First Attempts Count** | 16,179 | 24,032 | +7,853 |
| **First-Attempt Correct Rate** | 40.27% (6,515) | 35.05% (8,423) | -5.22 pp |

### Per-Assignment Proxy Group Distribution Shift (First Attempts)

| Assignment Proxy | S19 First Attempts | S19 Correct Rate | F19 First Attempts | F19 Correct Rate | Shift (F19 − S19) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `AssignmentGroup_439` | 3,686 | 39.80% | 4,936 | 34.02% | -5.78 pp |
| `AssignmentGroup_487` | 3,173 | 35.46% | 4,820 | 29.25% | -6.20 pp |
| `AssignmentGroup_492` | 3,425 | 41.23% | 4,810 | 31.83% | -9.40 pp |
| `AssignmentGroup_494` | 3,035 | 37.03% | 4,828 | 34.42% | -2.61 pp |
| `AssignmentGroup_502` | 2,860 | 48.50% | 4,638 | 46.16% | -2.33 pp |

## 3. Sequence-Length & Repeated-Attempt Behavior

| Dataset Variant | Sequences | Min | P25 | Median | P75 | Max | Len > 4 Eligible |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S19 First Attempts | 1,708 | 1 | 10.0 | 10.0 | 10.0 | 10 | 1,632 (95.6%) |
| F19 First Attempts | 2,454 | 1 | 10.0 | 10.0 | 10.0 | 10 | 2,420 (98.6%) |
| S19 All Attempts | 1,708 | 1 | 17.0 | 31.0 | 52.0 | 307 | 1,689 (98.9%) |
| F19 All Attempts | 2,454 | 1 | 22.0 | 40.0 | 67.0 | 422 | 2,445 (99.6%) |

- **Repeated attempts (>1 `Run.Program` per student-problem):** S19 = `9,866/16,179` (60.98%, mean `4.304`, max `93`); F19 = `15,933/24,032` (66.30%, mean `5.225`, max `177`).

## 4. Missing Values & Chronology Audit

- **Missing required fields:** S19 = `0` across all required fields; F19 = `0` across all required fields.
- **Unparseable timestamps:** S19 = `0`; F19 = `0`.
- **S19 time span (UTC):** `2019-02-20 17:40:39+00:00` to `2019-05-06 03:58:44+00:00` (same-second student-problem ties: `673`, order-vs-timestamp inversions: `3`).
- **F19 time span (UTC):** `2019-09-23 15:14:44+00:00` to `2019-12-05 04:58:50+00:00` (same-second student-problem ties: `2290`, order-vs-timestamp inversions: `0`).

## 5. Implications for Cross-Semester Generalization

- Fall 2019 exhibits a **lower first-attempt correctness rate** (`35.05%` vs. `40.27%` in S19, `-5.22 pp`) and a **higher mean retry count per problem** (`5.225` vs. `4.304`), representing genuine cohort distribution shift.
- Consequently, cross-semester experiments (`S19 -> F19` and `F19 -> S19`) test parameter and calibration robustness under real-world temporal shift while strictly keeping the target cohort out of parameter fitting.

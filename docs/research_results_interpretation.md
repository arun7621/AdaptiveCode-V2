# Research Results Interpretation Guide (`AdaptiveCode V2`)

**Project ID:** BT0932 | **Dataset:** CodeWorkout Spring 2019 & Fall 2019

---

## 1. Principal Confirmatory Finding (`Model E` vs. `Model B`)

In the predefined primary confirmatory test (**Experiment B: Fall 2019 within-cohort**, `first_attempts`, `N = 3`, `immediate_post_diag`, `76` held-out students, `2,515` unique targets, `10` seeds):

- **Model B (Diagnostic-Updated Standard BKT):** Log Loss = `0.5295 ± 0.0002`, Brier = `0.1743 ± 0.0001`, ROC-AUC = `0.7835 ± 0.0001`
- **Model E (Reliability-Weighted Diagnostic BKT):** Log Loss = `0.5294 ± 0.0004`, Brier = `0.1743 ± 0.0001`, ROC-AUC = `0.7846 ± 0.0029`
- **Paired Difference (`Loss(E) - Loss(B)`):** `-0.000060` (interaction-weighted), 95% student-clustered bootstrap CI `[-0.001289, +0.001183]`, permutation `p = 0.9223`. Student-weighted sensitivity diff: `+0.000080` (`p = 0.8979`).

**Interpretation:** **No statistically significant improvement over equally informed conventional BKT (`Model B`) was established.** Failing to reject the null hypothesis does not establish equivalence, only that any log-loss difference between Model E and Model B in this cohort is indistinguishable from zero within student-clustered sampling uncertainty. Consequently, Model B is presented in the live application as the recommended conventional baseline.

---

## 2. Diagnostic Initialization vs. Ignoring Diagnostic History (`Models A & C`)

- Ignoring the initial 3 observations (**Model A**: Log Loss `0.5605`, AUC `0.7480`) severely degrades early and overall prediction accuracy relative to both Model B (`0.5295`) and Model E (`0.5294`, paired diff `-0.031126`, Holm `p = 0.0006`).
- Naive Laplace smoothing (**Model C**: Log Loss `0.5380`, AUC `0.7693`) improves substantially over Model A, yet trails both sequential Bayesian updating (`Model B`) and reliability-weighted emission adjustment (`Model E`, paired diff `-0.008620`, Holm `p = 0.0006`). Why? Raw Laplace ratios `(c + 1)/(n + 2)` conflate observed score rates with latent mastery without modeling guess (`P(G)`) or slip (`P(S)`), nor do they incorporate population priors.

---

## 3. Established Baselines (`PFA`, `DKT`, `SAKT`)

- **DKT (`Model G`):** `0.5059` Log Loss, `0.8057` ROC-AUC, `0.1659` Brier, `0.0184` ECE (`F19` confirmatory).
- **SAKT (`Model H`):** `0.5070` Log Loss, `0.8048` ROC-AUC, `0.1661` Brier, `0.0230` ECE (`F19` confirmatory).
- **PFA (`Model F`):** `0.5231` Log Loss, `0.7916` ROC-AUC, `0.1722` Brier, and fastest batch inference (`1.45 ms / 1k`) & fitting (`0.10 s`).

DKT and SAKT significantly outperformed all five BKT models (`p = 0.0006` Holm-corrected) even under controlled single-skill `student_skill` parity, because neural sequence models flexibly capture non-Markovian outcome patterns, decay, and response timing dynamics beyond a 1-state HMM.

---

## 4. Cross-Cohort Generalization & Robustness

- **Cross-Cohort Transfer (`S19 → F19` & `F19 → S19`):** Relative rankings remain stable across terms: SAKT (`0.5099` / `0.5316`) and DKT (`0.5124` / `0.5325`) lead, followed by PFA (`0.5237` / `0.5446`) and BKT Models B/E (`~0.531–0.545`). Both cohorts come from the same institution, so cross-institutional transfer remains untested.
- **All-Attempts Robustness:** On repeated submission sequences (`up to 422` attempts), DKT remains strongest (`0.4263` F19, `0.4539` S19), Model E (`0.4357`) and Model B (`0.4359`) closely track one another, while PFA degrades (`0.4505`, F1 `0.0979`) because unbounded cumulative failure counts dominate its linear logit.

---

## 5. Offline Prediction vs. Classroom Pedagogical Impact

All research findings quantify **offline predictive accuracy on historical submission logs**. AdaptiveCode V2 has **not** yet undergone a randomized controlled classroom study measuring actual student learning gains or retention.

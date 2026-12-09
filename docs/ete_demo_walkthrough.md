# End-Term Examination 5-Minute Live Demonstration Walkthrough

**Project:** AdaptiveCode V2 (`BT0932`) — Galgotias University (Session 2026–27)  
**Presenters:** Kumar Arun (`23SCSE1010434`), Jayesh Kumar (`24SCSE1010130`)

---

## Minute 0:00 – 0:45 | Launch & Examiner Login

1. Start the platform via `run_adaptivecode.bat` or `python -m streamlit run app.py` and open `http://localhost:8501`.
2. On the login screen, point out standard student registration/login (PBKDF2-SHA256 + salt) and click **One-Click Examiner Demo Login** (`demo_student` / `Demo@1234`).
3. If starting fresh during the viva, click **Seed Scripted Demo Profile** on the Dashboard (clearly labelled `[Scripted Demo]`) or walk through Diagnostic + Practice live.

## Minute 0:45 – 1:45 | Diagnostic & Live Model Diversity (Models A–E)

1. Navigate to **Diagnostic Assessment**:
   - If incomplete, show one-question-at-a-time Java syntax highlighting, progress bar, and duplicate-submission lock.
   - Once completed, highlight the **Initial Mastery Estimates Across Models A–E** chart: explain why Model A remains flat (`0.25`), Model B updates via sequential Bayes, Model C uses Laplace `(c+1)/(n+2)`, Model D applies global prior shrinkage, and Model E blends `p_B` with guess/slip-inverted correctness.

## Minute 1:45 – 2:45 | Adaptive Practice & Safe Model Switching

1. Open **Adaptive Practice**:
   - Show the active model selector set to **Model B (Recommended Conventional Baseline)** and the explicit **Parameter Source Disclosure** (explaining why CodeWorkout assignment groups are never mapped to Java topics).
   - Point out the rule-based recommendation rationale box (`<40%` Easy, `40%–74%` Medium, `>=75%` Hard).
   - Submit an answer: highlight immediate correctness feedback, explanation, pre-observation `P(Correct)`, and parallel state updates across **all 5 models (A–E)**.
2. Switch the active model selector to **Model E** and show **Model Comparison** (`LEARNING → Model Comparison`):
   - Confirm learning history is preserved with zero double-counting and trajectories diverge only from differences in initialization.

## Minute 2:45 – 4:15 | Empirical Research Evidence (CodeWorkout S19 & F19)

1. Open **Research Overview**: highlight `919` students, `195,205` attempts, `40,211` first attempts, `8` models, `10` runs, and `650,960` exported predictions.
2. Open **Dataset Explorer**: switch between `Spring 2019` and `Fall 2019` first-attempt/all-attempt datasets and point out the assignment-proxy warning.
3. Open **Benchmark Results**: display the default **Fall 2019 Confirmatory (`N = 3`, immediate post-diagnostic)** 8-model comparison showing DKT (`0.5059` log loss, `0.8057` AUC) & SAKT (`0.5070`, `0.8048`) leading overall, PFA (`0.5231`), and Model B (`0.5295`) / Model E (`0.5294`) closely matched ahead of Models A & C.
4. Open **Statistical Analysis**: show the **Model E vs. Model B** primary test (`diff = -0.000060`, 95% CI `[-0.001289, +0.001183]`, `p = 0.9223`) and explain scientific integrity: we report non-significance honestly rather than claiming unproven superiority.

## Minute 4:15 – 5:00 | Cross-Cohort, Ablation, Efficiency & Persistence

1. Briefly step through **Cross-Cohort Analysis** (`S19→F19`, `F19→S19`), **Ablation Study**, **Computational Efficiency** (BKT/PFA lightweight vs. DKT/SAKT neural trade-off), and **Research Figures** (`300 DPI` gallery).
2. Open **About Project** to confirm team details and offline-vs-classroom scope, then restart the app to show full SQLite persistence.

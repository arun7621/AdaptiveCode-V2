# AdaptiveCode V2 — Application Guide

**Project ID:** BT0932 | **University:** Galgotias University | **Session:** 2026–27  
**Students:** Kumar Arun (`23SCSE1010434`), Jayesh Kumar (`24SCSE1010130`) | **Guide:** Mr. Gazy Abbas, Assistant Professor

---

## 1. Installation & Startup

### Requirements
- Python 3.11 or 3.12 (`3.12.3` verified in `.venv`)
- No GPU, external cloud API, or internet connection required at runtime.
- Core packages in `requirements.txt`: Streamlit, Pandas, NumPy, SciPy, Scikit-learn, Plotly, Matplotlib, Pytest.
- Optional offline neural training dependencies (`requirements-research.txt`) are **not** required to launch the Streamlit app; the UI reads frozen benchmark artifacts directly.

### Launch Commands
```powershell
python -m streamlit run app.py
```
Or run `run_adaptivecode.bat` on Windows.

---

## 2. Authentication & Examiner Demo Access

- Standard students register and log in with PBKDF2-HMAC-SHA256 password hashing and 16-byte per-user salts.
- **Examiner Demo Account:** Username `demo_student`, Password `Demo@1234` (plus a one-click login button on the landing page).
- **Safe Demo Controls:** Available only when signed in as `demo_student` (`is_demo = 1`):
  - **Seed Scripted Demo Profile:** Executes 15 diagnostic answers + 6 practice answers through normal assessment services, clearly marked `[Scripted Demo]`.
  - **Safe Reset Demo Data:** Deletes only `demo_student` history and re-initializes baseline states without touching any other student account.

---

## 3. Student Learning Workflow

1. **Dashboard:** Displays overall estimated mastery under the active KT model, attempted count, observed accuracy (kept distinct from latent mastery), diagnostic status, topic bars, progression line chart, and next recommended exercise.
2. **Diagnostic Assessment:** Administers 15 items (3 per topic across *Variables and Data Types*, *Operators and Expressions*, *Conditional Statements*, *Loops*, *Arrays*) one question at a time without premature answer reveal. On completion, displays diagnostic scores, topic breakdown, strengths/weaknesses, and comparative initial mastery estimates across Models A–E.
3. **Adaptive Practice:**
   - Select active model (`Model A` through `Model E`). **Model B** is highlighted as the recommended conventional baseline; **Model C** is preserved as the V1 method; **Models D & E** are explicitly labelled experimental diagnostic heuristics.
   - Select global parameter source (*Demonstration Global Defaults* vs. *Global CodeWorkout F19 Reference*). Assignment-group priors are never mapped to Java topics.
   - Difficulty selection uses the deterministic rule-based policy (`<40%` Easy, `40%–74%` Medium, `>=75%` Hard) layered on top of the active model's weakest topic mastery.
   - Submitting an answer records pre-observation `P(Correct)` and updates all 5 BKT models simultaneously in SQLite. Switching active models changes only which model drives recommendations and dashboard summaries—never erasing or double-counting responses.
4. **Learning Analytics & Model Comparison:** Interactive Plotly charts comparing initial vs. current mastery, topic trajectories across Models A–E, difficulty-wise accuracy, pre-observation predictions, and live practice accuracy metrics.

---

## 4. Research Dashboard Modules

- **Research Overview:** Loads summary KPIs dynamically from `results/v2/final_benchmark/`.
- **Dataset Explorer:** Inspects the 4 processed CodeWorkout CSVs (`S19`/`F19` `first_attempts` and `all_attempts`) with caching, pagination, filters, score distributions, sequence lengths, and compatibility checks.
- **Research Lab:** Interactive leak-free offline evaluator for Models A–E on processed CodeWorkout cohorts, synthetic demo data, or uploaded custom CSVs.
- **Benchmark Results:** Filterable 8-model performance dashboard (default: Fall 2019 Confirmatory, `N = 3` immediate post-diagnostic).
- **Cross-Cohort Analysis:** Within-cohort (`S19→S19`, `F19→F19`) vs. cross-cohort (`S19→F19`, `F19→S19`), diagnostic length `N = 1..4`, early cold-start windows (`first_1`, `first_3`, `first_5`, `full_horizon`), robustness, and assignment difficulty shift.
- **Statistical Analysis:** Student-clustered bootstrap CIs (`5,000` resamples), permutation tests (`10,000` resamples), Holm-corrected family p-values, and interactive forest plot.
- **Ablation Study:** Explanatory Model E component ablations (`w`, `kappa`, prior source, guess/slip inversion, `N`).
- **Computational Efficiency:** Parameters, fit/HPO times, single/batch latency, storage bytes, and Python heap measurements (`tracemalloc`).
- **Research Figures:** Displays and exports all 12 saved 300 DPI PNG benchmark figures.

---

## 5. Database Migration Details (`V1 → V2`)

Legacy V1 databases (`skill_mastery`/`mastery_history`/`model_predictions` restricted to `model_a`–`model_c`) are upgraded automatically in `database/db.py` (`migrate_v1_to_v2_if_needed`):
1. Creates a `.bak_v1_to_v2` backup file before altering tables.
2. Adds `students.active_model` (`DEFAULT 'model_b'`) and `practice_responses.recommended_model` (`DEFAULT 'model_c'`).
3. Expands `CHECK(model_name IN ('model_a', ..., 'model_e'))` while copying every legacy row verbatim.
4. `ensure_student_all_models_initialized()` chronologically reconstructs missing `model_d` and `model_e` states from recorded diagnostic & practice logs without modifying existing `model_a..model_c` records.

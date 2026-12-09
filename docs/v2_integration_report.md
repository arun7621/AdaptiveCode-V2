# AdaptiveCode V2 — Integration & Engineering Report

**Project ID:** BT0932 | **Date:** 2026-12-09

## 1. Scope of Integration

This final integration upgrades AdaptiveCode V1 into **AdaptiveCode V2**, unifying:
- Live Java adaptive tutoring with **five selectable Bayesian Knowledge Tracing variants (Models A–E)** backed by persistent SQLite storage.
- Precomputed offline research analytics covering **eight models (A–H)** across **CodeWorkout Spring 2019 and Fall 2019** (`results/v2/final_benchmark/`).
- Automated end-to-end tests (`pytest` + Streamlit `AppTest`) and browser verification.

## 2. Preserved Artifacts

Zero modifications were made to:
- Question bank (`data/questions.csv`, 115 validated Java items)
- Raw and processed CodeWorkout datasets (`data/raw/*`, `data/processed/*`)
- V1 benchmark (`results/real_codeworkout_s19/*`) and V2 development artifacts (`results/v2/development/*`)
- Frozen Phase 4 benchmark (`results/v2/final_benchmark/*`)
- Mathematical formulas in `models/bkt.py`, `models/diagnostic.py`, `models/enhanced_diagnostic.py`, `models/pfa.py`, `models/dkt.py`, `models/sakt.py`

Pre-upgrade database snapshot saved at `adaptivecode.db.bak_pre_v2_ui` and `adaptivecode.db.bak_v1_to_v2`.

## 3. Database Migration & Multi-Model State Management

- **Schema Upgrade (`database/schema.sql`, `database/db.py`):**
  - Added `students.active_model` (`CHECK` across `model_a`–`model_e`, default `model_b`).
  - Added `practice_responses.recommended_model` (historical rows default to `'model_c'`).
  - Widened `skill_mastery`, `mastery_history`, and `model_predictions` `model_name` constraints to allow `model_d` and `model_e`.
  - Migration runs inside an atomic transaction after backing up the DB file and passes `PRAGMA foreign_key_check`.
- **Chronological Reconstruction (`ensure_student_all_models_initialized`):**
  - Existing V1 students (`demo_student` id=1, `arun5209` id=2) had their missing `model_d` and `model_e` states reconstructed from stored chronological diagnostic and practice history without modifying or duplicating existing `model_a`–`model_c` records.
- **Consistent Live Tracking (`submit_practice_answer`):**
  - Computes pre-observation `P(Correct)` before updating all five models (`A`–`E`) in parallel.
  - `get_recommended_practice_question` reads mastery strictly from the student's active model (`active_model`). Switching models never deletes or re-processes past items.

## 4. Parameter Configuration Separation

Live Java practice exposes global parameter presets in `services/live_models.py`:
- **Demonstration Global Defaults:** `P(L0)=0.25, P(T)=0.15, P(G)=0.20, P(S)=0.10, mu=0.25, mu_q=0.50, kappa_d=1.0, kappa_e=4.0, w_e=0.25`.
- **Global CodeWorkout F19 Reference:** Reads `global_mu_fallback` and `global_mu_q_fallback` uniformly from frozen F19 artifacts.
- **No Unverified Concept Mapping:** CodeWorkout `AssignmentGroup_<ID>` priors are never mapped onto the 5 Java topics; all parameter sources and non-validation disclosures are rendered directly in the UI.

## 5. Offline Reliability & Caching

- `services/research_loader.py` uses `@st.cache_data` over lightweight summary CSVs/JSONs and never loads `test_predictions.csv` (`215 MB`) into memory during UI browsing.
- `app.py` has zero dependency on `torch`, allowing reliable CPU startup even in core-only `.venv` environments.
- Missing research files return `None` cleanly and render helpful empty states.

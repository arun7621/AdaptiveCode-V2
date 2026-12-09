# AdaptiveCode V2 — Streamlit Community Cloud Deployment Guide

**Project Title:** An Adaptive Learning Framework Using Diagnostic-Initialized Knowledge Tracing for Personalized Programming Education  
**Project ID:** `BT0932` • Galgotias University • School of Computer Science & Engineering (Session 2026–27)  
**Students:** Kumar Arun (`23SCSE1010434`), Jayesh Kumar (`24SCSE1010130`)  
**Project Guide:** Mr. Gazy Abbas, Assistant Professor  

---

## 1. Deployment Folder Overview & Excluded Files

This folder (`AdaptiveCode-Deploy/`) is a clean, self-contained deployment distribution prepared for **GitHub + Streamlit Community Cloud**.

### Included Assets
- `app.py`, `.streamlit/config.toml`, `requirements.txt`, `.gitignore`
- `database/schema.sql`, `database/db.py` (auto-initializes SQLite schema + 115-question Java bank on first boot)
- `models/` (`bkt.py`, `diagnostic.py`, `enhanced_diagnostic.py`, `pfa.py`, `recommendation.py`)
- `services/` (`analytics.py`, `assessment.py`, `authentication.py`, `live_models.py`, `research_loader.py`)
- `views/` (all 16 Learning, Research, and Account UI modules)
- `research/` (lightweight NumPy/SciPy/Pandas experiment engine powering Research Lab live runs)
- `data/questions.csv` (115 original Java questions) & `data/demo_dataset.csv` (synthetic demonstration data)
- `results/v2/` verified precomputed benchmark summaries (`aggregated_metrics.csv`, `within_cohort_comparison.csv`, `cross_cohort_comparison.csv`, `paired_statistical_tests.csv`, `bootstrap_confidence_intervals.csv`, `ablation_results.csv`, `computational_cost.csv`, `robustness_comparison.csv`, `cold_start_comparison.csv`, `dataset_summary.json`, etc.) and all **12 publication figures** (`results/v2/final_benchmark/figures/fig01_*.png` – `fig12_*.png`)
- `tests/` (unit + cloud-isolation + Streamlit `AppTest` UI smoke suite)

### Excluded Assets & Rationale
1. **PSLC DataShop / CSEDM CodeWorkout Student Interaction Logs (`data/raw/*.zip`, `data/processed/codeworkout_*.csv`):**  
   Excluded to respect dataset license/redistribution terms (raw and derived student telemetry logs cannot be publicly redistributed on GitHub without explicit PI/DataShop permission). The **Dataset Explorer** and **Research Lab** degrade gracefully in cloud mode—displaying verified aggregate statistics & cross-cohort compatibility from `results/v2/dataset_summary.json`, supporting `data/demo_dataset.csv`, and allowing authorized users to inspect locally uploaded CSVs.
2. **Oversized Prediction Log (`results/v2/final_benchmark/test_predictions.csv`, 205.6 MB) & `.zip` bundles:**  
   Exceeds GitHub's 100 MB file limit and is unnecessary at runtime because calibration, ROC, permutation tests, and bootstrap CIs are stored directly in `metrics_per_run.csv`, `paired_statistical_tests.csv`, `bootstrap_confidence_intervals.csv`, `figures/fig07_calibration_curves.png`, and `figures/fig08_roc_curves.png`.
3. **PyTorch Neural Models & Checkpoints (`torch`, `models/dkt.py`, `models/sakt.py`, `model_checkpoints/*.pt`):**  
   Omitted from cloud runtime to keep container memory tiny and avoid heavy CPU/GPU PyTorch builds during Streamlit Cloud provisioning. All 8-model benchmark metrics (Models A–H) remain inspectable in the Research Dashboards from frozen Phase 4 results, while live adaptive tutoring runs Models A–E smoothly with zero neural training delay.
4. **Private / Local Environment Artifacts (`.venv/`, `__pycache__/`, `.pytest_cache/`, local `adaptivecode.db*`, secrets):**  
   Excluded so every deployment initializes cleanly.

---

## 2. Cloud Persistence & Public Demo Isolation Behavior

- **Automatic Bootstrap:** On first startup, `database/db.py` creates `database/adaptivecode.db` (or `$ADAPTIVECODE_DB_PATH` if configured) from `database/schema.sql` and seeds all 115 Java questions from `data/questions.csv`.
- **Visitor-Isolated Public Demo Sessions:** Clicking **One-Click Examiner Demo Login** generates a session-scoped `demo_<token>` account (`is_demo = 1`) in SQLite. Concurrent visitors/examiners on Streamlit Cloud cannot overwrite or reset each other's demo diagnostic or practice progress.
- **Ephemeral Storage Notice:** Streamlit Community Cloud uses an ephemeral container filesystem. Registered accounts and SQLite progress persist within an active container session, **not permanently across container restarts, sleep/wake cycles, or code redeployments**. This disclosure is shown clearly in the UI.
- **No Static Passwords:** If you wish to set a deterministic password for the CLI/API fallback `demo_student` account, define environment variable / Streamlit Secret `ADAPTIVECODE_DEMO_PASSWORD` (never commit plaintext secrets to GitHub).

---

## 3. Recommended Runtime & Local Verification Commands

- **Recommended Python Version:** **Python 3.12** (tested locally on `Python 3.12.3`; compatible with Python `3.11` / `3.12` on Streamlit Community Cloud).
- **Local Verification Inside a Fresh Virtual Environment:**
  ```bash
  cd AdaptiveCode-Deploy
  python -m venv .venv
  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
  # macOS/Linux:        source .venv/bin/activate
  pip install -r requirements.txt
  pytest -v
  streamlit run app.py
  ```

---

## 4. Exact GitHub & Streamlit Community Cloud Steps

### Step A — Create a New GitHub Repository & Push `AdaptiveCode-Deploy`
*(Run from inside `AdaptiveCode-Deploy` only—do NOT push raw datasets or your original local `.db`)*
```bash
cd "C:\Users\milan\OneDrive\Documents\AdaptiveCode-Deploy"
git init
git branch -M main
git add .
git status   # Confirm NO *.db, .venv/, data/raw/, test_predictions.csv, or *.pt are staged
git commit -m "Deploy-ready AdaptiveCode V2 for Streamlit Community Cloud"
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/<YOUR_REPO_NAME>.git
git push -u origin main
```

### Step B — Deploy on Streamlit Community Cloud
1. Sign in to [https://share.streamlit.io/](https://share.streamlit.io/) with your GitHub account.
2. Click **Create app** -> **Yup, I have an app**.
3. Fill in deployment settings:
   - **Repository:** `<YOUR_GITHUB_USERNAME>/<YOUR_REPO_NAME>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Advanced settings...** and select **Python version: 3.12** (or **3.11**).
5. Click **Deploy!**
6. Wait ~1–2 minutes for dependencies in `requirements.txt` to install. On first load, AdaptiveCode V2 automatically initializes SQLite, loads the 115-question Java bank, and presents the **One-Click Examiner Demo Login** screen plus all **16 Learning & Research pages**.

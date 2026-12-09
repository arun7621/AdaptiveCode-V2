# AdaptiveCode V2

**An Adaptive Learning Framework Using Diagnostic-Initialized Knowledge Tracing for Personalized Programming Education**

- **Project ID:** BT0932
- **University:** Galgotias University
- **School:** School of Computer Science and Engineering
- **Students:** Kumar Arun (`23SCSE1010434`), Jayesh Kumar (`24SCSE1010130`)
- **Project Guide:** Mr. Gazy Abbas, Assistant Professor
- **Academic Session:** 2026–27
- **Core Stack:** Python 3.12, Streamlit, SQLite, Pandas, NumPy, SciPy, Scikit-learn, Plotly, Matplotlib, PyTorch (offline research), Pytest

---

## 1. Project Overview

AdaptiveCode V2 combines an interactive Java programming tutoring platform with a multi-cohort educational data mining benchmark.

- **Student Learning Platform:** Authenticates individual students, administers a 15-question initial diagnostic across 5 core Java topics, tracks knowledge states across **five Bayesian Knowledge Tracing variants (Models A–E)**, selects exercises with a deterministic rule-based difficulty policy, and presents live SQLite-backed Plotly analytics.
- **Offline Research Suite:** Evaluates **eight knowledge-tracing models (Models A–H)**—covering BKT variants (A–E), Performance Factors Analysis (F), Deep Knowledge Tracing (G), and Self-Attentive Knowledge Tracing (H)—across **Spring 2019** (`413` students, `69,627` attempts) and **Fall 2019** (`506` students, `125,578` attempts) CodeWorkout cohorts (`10` repeated seeds, student-clustered bootstrap CIs, permutation tests, Holm corrections, ablations, and CPU cost profiling).

---

## 2. Installation, Execution & Cloud Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for complete **GitHub + Streamlit Community Cloud** setup steps and dataset licensing disclosures.

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | macOS/Linux: source .venv/bin/activate

# 2. Install lightweight runtime dependencies (no PyTorch build required)
python -m pip install -r requirements.txt

# 3. Run full automated & UI verification suite
python -m pytest -v

# 4. Launch AdaptiveCode V2
python -m streamlit run app.py
```

### Examiner Demo Access (Session-Isolated)

- **One-Click Examiner Demo Login:** Creates or resumes a visitor-isolated `demo_<token>` account per browser session so concurrent cloud visitors never reset or alter one another's progress.
- **Quick Controls:** **Initialize Scripted Demo Learning Profile** and **Safe Reset Demo Data** on the Dashboard and Profile pages (strictly restricted to `is_demo = 1` for the current visitor session).
- **Cloud Storage Notice:** SQLite storage inside Streamlit Community Cloud containers is ephemeral across container restarts or redeployments.

---

## 3. Navigation Structure

- **LEARNING:** `Dashboard`, `Diagnostic Assessment`, `Adaptive Practice`, `Learning Analytics`, `Model Comparison`
- **RESEARCH:** `Research Overview`, `Dataset Explorer`, `Research Lab`, `Benchmark Results`, `Cross-Cohort Analysis`, `Statistical Analysis`, `Ablation Study`, `Computational Efficiency`, `Research Figures`
- **ACCOUNT:** `Profile`, `About Project`, `Logout`

---

## 4. Models & Parameter Configuration

### Live BKT Models (`Models A–E`)

| Model | Name | Role in Live App | Initialization Rule |
| :--- | :--- | :--- | :--- |
| **Model A** | Standard BKT | Baseline (ignores diagnostic) | Constant prior $P(L_0)$ |
| **Model B** | Diagnostic-Updated Standard BKT | **Recommended Conventional Baseline** | Sequential Bayes + $P(T)$ updates on diagnostic items |
| **Model C** | Laplace Diagnostic-Initialized BKT | Original AdaptiveCode V1 Method | $(c + 1) / (n + 2)$ |
| **Model D** | Population-Informed Diagnostic BKT | Experimental Diagnostic Heuristic | $(c + \kappa\mu_{\text{global}}) / (n + \kappa)$ |
| **Model E** | Reliability-Weighted Diagnostic BKT | Experimental Diagnostic Heuristic | $(1-w)\,p_B + w\cdot\operatorname{clip}((q - P(G))/(1-P(S)-P(G)))$ |

- **Switching Models Safely:** Students/examiners can switch the active model in Adaptive Practice, Dashboard, or Profile without resetting records or double-counting past responses. All 5 model states advance consistently on every submission while only the active model selects the next exercise.
- **Parameter Source Disclosure:** Live exercises trace 5 Java concepts (`Variables and Data Types`, `Operators and Expressions`, `Conditional Statements`, `Loops`, `Arrays`), whereas CodeWorkout uses `AssignmentGroup_<ID>` proxy skills. CodeWorkout assignment priors are **never** mapped to Java topics; live presets use explicitly labelled global demonstration defaults or global F19 reference parameters.

### Offline Comparative Baselines (`Models F–H`)

- **Model F:** Performance Factors Analysis (regularized logistic regression over prior successes/failures)
- **Model G:** Deep Knowledge Tracing (PyTorch LSTM)
- **Model H:** Self-Attentive Knowledge Tracing (PyTorch causal attention)

---

## 5. Key Empirical Findings (`results/v2/final_benchmark/`)

On the principal confirmatory setting (**Fall 2019 within-cohort**, first attempts, `N = 3` immediate post-diagnostic, `76` held-out students, `2,515` unique targets, `10` seeds):

- **Model E vs. Model B:** Paired log-loss difference = `-0.000060` (95% student-clustered bootstrap CI `[-0.001289, +0.001183]`, permutation `p = 0.9223`). **No statistically significant improvement over equally informed conventional BKT was established.**
- **Model E vs. Models A & C:** Statistically significant log-loss improvement over Model A (`-0.031126`, Holm `p = 0.0006`) and Model C (`-0.008620`, Holm `p = 0.0006`).
- **Neural Sequence Baselines:** DKT (`0.5059`, AUC `0.8057`) and SAKT (`0.5070`, AUC `0.8048`) significantly outperformed all BKT models (`>= 0.5294`, Holm `p = 0.0006`).

---

## 6. Known Limitations & Documentation Index

- **Offline Prediction vs. Learning Outcomes:** No controlled real-world student classroom study has been conducted; improved offline log loss does not prove causal student learning gains.
- **Proxy Skills & Single Institution:** CodeWorkout datasets come from a single university and provide assignment-group proxies rather than verified programming concepts.
- **Further Reading:**
  - [docs/v2_application_guide.md](docs/v2_application_guide.md)
  - [docs/ete_demo_walkthrough.md](docs/ete_demo_walkthrough.md)
  - [docs/v2_integration_report.md](docs/v2_integration_report.md)
  - [docs/research_results_interpretation.md](docs/research_results_interpretation.md)
  - [docs/architecture.md](docs/architecture.md)
  - [docs/methodology.md](docs/methodology.md)

# End-Term Examination Demo & Viva Guide — AdaptiveCode (BT0932)

**Project Title:** An Adaptive Learning Framework Using Diagnostic-Initialized Knowledge Tracing for Personalized Programming Education  
**Team Members:** Kumar Arun & Jayesh Kumar | **University:** Galgotias University

---

## 1. Pre-Demo Checklist

1. Activate the virtual environment and run the test suite:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   python -m pytest -v
   ```
2. Launch the application:
   ```powershell
   python -m streamlit run app.py
   ```
3. Open `http://localhost:8501` in your browser.

---

## 2. Live 5-Minute Examiner Walkthrough

1. **Authentication & Isolation (`app.py`):**
   - Click **One-Click Examiner Demo Login** (or log in with `demo_student` / `Demo@1234`), or register a fresh student account to show salted PBKDF2 password hashing and clean initial baseline (`25%` across all 5 topics).
2. **Student Dashboard (`views/dashboard.py`):**
   - Point out that all KPIs (Overall Mastery, Attempts, Observed Accuracy, Diagnostic Status) reflect real SQLite queries—not hardcoded numbers.
3. **15-Question Diagnostic Assessment (`views/diagnostic_view.py`):**
   - Complete the 15 questions (3 per topic). Highlight:
     - One question at a time + progress bar.
     - Correct answers are **hidden** until all 15 questions are submitted.
     - Duplicate submissions are blocked at both UI and SQLite (`UNIQUE(assessment_id, question_id)`) levels.
   - Upon finishing the 15th question, show the Laplace-smoothed initial profile (`(correct + 1) / (total + 2)`), Strengths, Weaknesses, and Question-by-Question Review.
4. **Adaptive Practice (`views/practice.py`):**
   - Show the **Recommendation Explanation Box** (e.g., *"This question is recommended because your estimated mastery in Loops is 20%, which maps to Easy difficulty."*).
   - Submit an answer and inspect immediate feedback, Java explanation, pre-observation `P(Correct)`, and mastery before/after updates across Models A, B, and C.
5. **Performance Analytics & Model Comparison (`views/analytics_view.py`, `views/comparison.py`):**
   - Walk through the 8 Plotly charts and the divergence between Model A (started at 25% ignoring diagnostic), Model B (updated 3 times via BKT during diagnostic), and Model C (Laplace-initialized once after diagnostic).
6. **Research Lab (`views/research_lab.py`):**
   - Load the built-in synthetic demonstration dataset (`data/demo_dataset.csv`), point out the **Synthetic Demo Warning Banner**, run the leak-free student-split evaluation across diagnostic lengths `N = 1, 2, 3, 4`, and demonstrate CSV/JSON export.
7. **Persistence Verification:**
   - Restart Streamlit (`Ctrl+C`, then `python -m streamlit run app.py`), log back in, and verify all responses and mastery trajectories persisted in `adaptivecode.db`.

---

## 3. Key Viva Questions & Technical Answers

- **Q1: How is estimated mastery different from observed accuracy?**  
  *Observed accuracy* is simply `correct / total_attempts`. *Estimated mastery* $P(L)$ is a probabilistic latent state updated via Bayes' rule that accounts for guessing ($P(G)=0.20$), slipping ($P(S)=0.10$), and learning transition ($P(T)=0.15$).
- **Q2: Why doesn't Model C re-process diagnostic answers with BKT after initialization?**  
  Model C uses the diagnostic responses once to compute $P(L_{0,\text{skill}})$ via Laplace smoothing. Re-running BKT updates on those same diagnostic responses would double-count the same evidence.
- **Q3: How do you distinguish the BKT engine from the recommendation engine?**  
  BKT is the probabilistic inference layer that estimates mastery per skill. Recommendation is a deterministic rule-based pedagogical policy layered on top (weakest skill + `<40%` Easy, `40–74%` Medium, `>=75%` Hard + duplicate avoidance).
- **Q4: How do you prevent data leakage in the Research Lab?**  
  We split strictly by `student_id` (train/val/test), fit BKT parameters using SciPy only on train+val, compute `P(Correct)` before observing each test response, and feed identical diagnostic histories to Models B and C.
- **Q5: Are the Research Lab demo results empirical proof that Model C is better?**  
  No—results on `data/demo_dataset.csv` are synthetic demonstration checks verifying pipeline correctness. Real empirical validation requires an external dataset such as CodeWorkout with validated skill tags.

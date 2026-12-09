# Methodology & Mathematical Reference — AdaptiveCode

## 1. Bayesian Knowledge Tracing (BKT) Formulation

AdaptiveCode models latent programming skill mastery $P(L_t) \in [0, 1]$ per topic using a two-state Hidden Markov Model (Mastered vs. Unmastered) parameterized by four probabilities:

| Parameter | Symbol | Default | Description |
| :--- | :---: | :---: | :--- |
| Initial Mastery | $P(L_0)$ | `0.25` | Prior probability a student already knows the skill |
| Learning Transition | $P(T)$ | `0.15` | Probability of transitioning from unmastered to mastered after an opportunity |
| Guess | $P(G)$ | `0.20` | Probability of answering correctly when the skill is unmastered |
| Slip | $P(S)$ | `0.10` | Probability of answering incorrectly despite having mastered the skill |

### Step 1: Pre-Observation Prediction

Before observing the student's response to an item on a skill with current mastery $P(L)$:

$$P(\text{Correct}) = P(L) \cdot (1 - P(S)) + (1 - P(L)) \cdot P(G)$$

This value is recorded in `model_predictions` **prior** to observing the ground truth so that prediction metrics (Log Loss, Brier Score, ROC-AUC, Accuracy) remain strictly leak-free.

### Step 2: Bayesian Posterior Update

After observing whether the response is correct or incorrect:

$$P(L \mid \text{Correct}) = \frac{P(L)(1 - P(S))}{P(L)(1 - P(S)) + (1 - P(L))P(G)}$$

$$P(L \mid \text{Incorrect}) = \frac{P(L)P(S)}{P(L)P(S) + (1 - P(L))(1 - P(G))}$$

### Step 3: Learning Transition

$$P(L_{\text{next}}) = P(L \mid \text{Observation}) + (1 - P(L \mid \text{Observation})) \cdot P(T)$$

All probabilities are validated within $[0, 1]$ and protected against zero-denominator edge cases.

---

## 2. Diagnostic Initialization Heuristic

During the 15-question Diagnostic Assessment (3 items per topic across 5 topics), each skill's initial mastery is estimated using Laplace (add-one) smoothing:

$$P(L_{0,\text{skill}}) = \frac{\text{correct\_answers} + 1}{\text{total\_questions} + 2}$$

For example, answering 2 out of 3 Loops questions correctly produces:

$$P(L_{0,\text{Loops}}) = \frac{2 + 1}{3 + 2} = 0.60$$

> **Important Methodological Note:** This Laplace-smoothed formula is a **proposed heuristic** designed to mitigate cold-start uncertainty and avoid extreme $0.0$ or $1.0$ initial priors on short diagnostics. It requires empirical validation against real learner interaction datasets before claiming predictive superiority.

---

## 3. Comparison of Three BKT Approaches

| Variant | Initial Mastery | Diagnostic Items | Practice Items |
| :--- | :--- | :--- | :--- |
| **Model A: Standard BKT** | Population default $P(L_0)=0.25$ | Not used | Standard BKT updates |
| **Model B: Diagnostic-Updated BKT** | Population default $P(L_0)=0.25$ | Processed sequentially with standard BKT updates | Standard BKT updates |
| **Model C: Proposed Diagnostic-Initialized BKT** | Skill-specific Laplace $P(L_{0,\text{skill}})$ | Used **only** once to compute $P(L_{0,\text{skill}})$; never re-processed | Standard BKT updates |

---

## 4. Rule-Based Recommendation Policy vs. Probabilistic BKT

It is important in viva explanations to distinguish the two layers:

1. **Probabilistic Knowledge Estimation (BKT):** Computes $P(L_{\text{topic}})$ from observed binary outcomes.
2. **Deterministic Pedagogical Policy (`models/recommendation.py`):**
   - Selects the topic with the lowest estimated Model C mastery.
   - Maps mastery to target difficulty:
     - Mastery $< 40\%$ $\rightarrow$ **Easy**
     - $40\% \le \text{Mastery} < 75\%$ $\rightarrow$ **Medium**
     - Mastery $\ge 75\%$ $\rightarrow$ **Hard**
   - Excludes already attempted questions (and recent questions during review fallback) and explains the exact mastery percentage behind every recommendation.

---

## 5. Offline Research Evaluation Protocol (`research/evaluate.py`)

1. **Student-Level Split:** Students are randomly partitioned into Train (60%), Validation (20%), and Test (20%) sets with a fixed seed so no student appears in more than one split (zero data leakage).
2. **Parameter Fitting:** Optional SciPy L-BFGS-B optimization minimizes sequence log-loss on Train sequences and checks generalization on Validation sequences. Test students are never touched during fitting.
3. **Identical Held-Out Evaluation:** For each test `(student_id, skill)` sequence, the first $N$ interactions serve as diagnostic history (shared identically by Models B and C), and all subsequent interactions are evaluated chronologically across Models A, B, and C.
4. **External Dataset Integration (e.g., CodeWorkout):** Real datasets must be mapped via the Research Lab column mapper (`student_id`, `question_id`, `skill`, `correct`, `timestamp`/`sequence_index`). If a dataset like CodeWorkout stores only problem IDs, explicit skill/topic tags must be joined and validated prior to running per-skill BKT.

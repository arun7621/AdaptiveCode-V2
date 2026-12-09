# AdaptiveCode V2 — Research Methodology & Literature Context

**Project ID:** BT0932  
**Project Title:** An Adaptive Learning Framework Using Diagnostic-Initialized Knowledge Tracing for Personalized Programming Education

---

## 1. Established Literature Context vs. Proposed Heuristics

> **Scope Note:** This document distinguishes established concepts in educational data mining and knowledge tracing from candidate heuristics implemented for evaluation in AdaptiveCode V2. No unverified experimental outcomes or unsupported claims of novelty are asserted.

### 1.1 Classical Bayesian Knowledge Tracing (BKT)

Classical BKT (introduced by Corbett and Anderson, 1995) models a learner's latent skill state $L_t \in \{0, 1\}$ (unmastered vs. mastered) as a two-state Hidden Markov Model with four skill-level parameters:
- $P(L_0)$: prior probability of initial mastery before practice,
- $P(T)$: probability of transitioning from unmastered to mastered after an opportunity,
- $P(G)$: probability of guessing correctly when unmastered,
- $P(S)$: probability of slipping when mastered.

Standard BKT assumes that all learners share the same population initial prior $P(L_0)$ and that consecutive observations are conditionally independent given the latent mastery state.

### 1.2 Individualized BKT & Student-Specific Priors

Yudelson, Koedinger, and Gordon (2013) demonstrated that BKT parameters—particularly student-specific initial knowledge $P(L_0^{(u)})$ and student-specific learning rates—capture substantial learner heterogeneity beyond skill-level parameters alone. While full individualized BKT fits per-student latent parameters from longitudinal interaction histories, cold-start scenarios require estimating a learner's initial mastery state from only a brief initial assessment ($N = 1\text{–}4$ items) before substantial longitudinal data exist.

### 1.3 Item Difficulty, Cold-Start Assessment, and Programming Knowledge Tracing

- **Item Difficulty in Knowledge Tracing:** Classical BKT treats items mapped to the same knowledge component as exchangeable in difficulty. In introductory programming, individual problems within the same assignment or topic vary substantially in syntactic and algorithmic difficulty (as reflected in CodeWorkout problem-level first-attempt rates), creating unexplained variance under homogeneous emission parameters.
- **Cold-Start Learner Assessment:** When a student begins a unit with no prior logs, population-level $P(L_0)$ under-estimates prepared students and over-estimates novices. Short diagnostic probes provide early signal, but unregularized empirical ratios ($c/n$) collapse to $0.0$ or $1.0$ when $n$ is small.
- **Programming Knowledge Tracing Challenges:** Automated programming tutors such as CodeWorkout exhibit behaviors that diverge from simple multiple-choice tutors:
  1. Learners submit repeated compilation and execution attempts (`Run.Program` retries average `4.30` per problem in S19 and `5.23` in F19), violating BKT's single-opportunity independence assumption unless first attempts are isolated.
  2. Test-suite grading yields continuous partial credit ($0 < \text{Score} < 1.0$), which is lost under strict binary correctness (`Score == 1.0`).
  3. Released CodeWorkout logs lack verified fine-grained programming concept annotations, requiring assignment-level proxy groups (`AssignmentGroup_<ID>`) during offline evaluation.

---

## 2. Models Evaluated in AdaptiveCode V2

### Established / V1 Baselines
- **Model A (Standard BKT without diagnostic history):** Starts at shared training-fitted $P(L_0)$ and ignores the first $N$ diagnostic interactions.
- **Model B (Diagnostic-Updated Conventional BKT):** Starts at shared training-fitted $P(L_0)$ and processes the first $N$ diagnostic interactions sequentially via standard BKT Bayesian and learning-transition updates. Model B serves as our primary equally informed baseline because it consumes the exact same diagnostic observations as Models C–E under the fitted generative BKT parameters.
- **Model C (V1 Laplace-Initialized BKT Heuristic):** Initializes mastery after $N$ diagnostic items via $P(L_{0,\text{skill}}) = (c + 1)/(n + 2)$ without re-processing those diagnostic responses, then applies standard BKT updates to subsequent items.

### V2 Candidate Heuristics (Subject to Empirical Validation)
- **Model D (Population-Informed Diagnostic Shrinkage Heuristic):**
  $$p_D = \frac{c + \kappa \cdot \mu_{\text{group}}}{n + \kappa}$$
  where $c$ is the count of correct diagnostic responses out of $n$ items, $\mu_{\text{group}}$ is a source-training-derived population mastery prior for the assignment group (falling back to the global training prior when group sample size is below a configured threshold), and $\kappa \in \{1, 2, 4, 8, 16\}$ controls shrinkage toward the population prior.
  - *Methodological caveat:* This formula is an empirical shrinkage heuristic rather than an exact Bayesian posterior of the BKT hidden-state model because raw correctness counts $c/n$ and latent mastery $P(L)$ are distinct quantities separated by guess and slip noise.
- **Model E (Reliability-Weighted Emission-Adjusted Diagnostic Heuristic):**
  1. Compute a smoothed diagnostic correctness estimate using the source-training population correctness prior $\mu_q$:
     $$q = \frac{c + \kappa \cdot \mu_q}{n + \kappa}$$
  2. Invert the BKT emission equation $q \approx P(L)(1 - P(S)) + (1 - P(L))P(G)$ into an approximate diagnostic mastery estimate:
     $$p_{\text{diag}} = \operatorname{clip}\!\left(\frac{q - P(G)}{1 - P(S) - P(G)},\; \epsilon,\; 1 - \epsilon\right), \quad \epsilon = 10^{-6}$$
     If $1 - P(S) - P(G) \le 10^{-6}$, Model E falls back safely to $p_B$ and logs the fallback reason.
  3. Blend with the conventional sequential BKT post-diagnostic mastery $p_B$:
     $$p_E = (1 - w) \cdot p_B + w \cdot p_{\text{diag}}, \quad w \in \{0, 0.25, 0.50, 0.75, 1.0\}$$
  - *Important caveats:*
    - When $w = 0$, Model E reproduces Model B exactly.
    - $p_B$ and $p_{\text{diag}}$ are computed from the **same** $N$ diagnostic observations and are therefore **not independent sources of evidence**.
    - The emission inversion treats mastery as approximately stationary across the short diagnostic window (ignoring within-diagnostic learning $P(T)$).
    - This formulation is a candidate heuristic; improved predictive accuracy over Model B is not guaranteed.

---

## 3. Evaluation Horizons & Controlled Comparison Protocol

1. **Common-Horizon Evaluation (`eval_start = max(N) = 4`):**
   - Evaluates every diagnostic length $N \in \{1, 2, 3, 4\}$ on the **exact same sequence population** ($\text{len} > 4$) and **exact same target interactions** (`step >= 5`).
   - For $N < 4$, intervening interactions $[N : 4]$ are processed chronologically as standard BKT practice steps before scoring targets $[4 :]$.
2. **Immediate Post-Diagnostic Evaluation (`eval_start = N`):**
   - Evaluates predictions starting immediately at interaction $N + 1$ (`obs_list[N:]`) with zero intervening warmup steps, allowing direct inspection of cold-start initialization quality right after $N$ diagnostic items (noting that sequence populations vary slightly with $N$ under immediate evaluation).
3. **Strict Source-Only Development & Leakage Prevention:**
   - All shared BKT parameters $(P(L_0), P(T), P(G), P(S))$, assignment-group priors $(\mu, \mu_q)$, and candidate hyperparameters $(\kappa, w)$ are estimated and selected exclusively on source training and validation splits (`log_loss` primary criterion), with the held-out test cohort completely excluded during development.

---

## 4. Planned Ablation Study Design

To isolate whether each added component contributes measurable predictive value over Model B:
1. **Population-informed shrinkage:** Model D vs. Model C (uniform prior `0.5` with $\kappa = 2$).
2. **Guess/slip emission adjustment:** Model E ($w = 1.0$) vs. Model D (raw count shrinkage without emission inversion).
3. **Sequential BKT updates:** Model B vs. Model E ($w = 1.0$).
4. **Blending weight sweep:** $w \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$ at fixed $\kappa$.
5. **Prior strength sweep:** $\kappa \in \{1, 2, 4, 8, 16\}$ across $N \in \{1, 2, 3, 4\}$.
6. **Diagnostic length & horizon sensitivity:** $N \in \{1, 2, 3, 4\}$ under both common-horizon and immediate post-diagnostic modes.

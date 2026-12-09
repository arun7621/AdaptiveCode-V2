# AdaptiveCode V2 — Advanced Knowledge Tracing Baselines (Models F, G, H)

**Project ID:** BT0932  
**Context:** Established comparative baselines implemented alongside BKT Models A–E for fair empirical benchmarking on CodeWorkout S19 and F19 cohorts. Models F, G, and H are established literature algorithms, not original contributions of this project.

---

## 1. Model Architectures

### Model F — Performance Factors Analysis (`models/pfa.py`)

PFA replaces latent HMM state transitions with regularized logistic regression over cumulative pre-observation success and failure counts:

$$\operatorname{logit}\!\big(P(\text{correct}_{i,t})\big) = \beta_{\text{skill}} + \gamma_{\text{skill}} \cdot s_{i,t} + \rho_{\text{skill}} \cdot f_{i,t}$$

- **Leak-Free Count Construction:** `prev_successes` ($s_{i,t}$) and `prev_failures` ($f_{i,t}$) sum outcomes strictly over indices $0, \dots, t - 1$ for the current skill. Outcome $y_t$ is never included in step-$t$ features.
- **Regularization & Unseen Skill Fallback:** Implemented with `sklearn.linear_model.LogisticRegression` (L2 penalty tuned over $C \in \{0.01, 0.1, 1.0, 10.0\}$ on source validation data) using a shared global $(\beta, \gamma, \rho)$ basis plus per-skill offsets so unseen skills fall back cleanly to the global parameters.

### Model G — Deep Knowledge Tracing (`models/dkt.py`)

LSTM-based sequential knowledge tracing implemented in PyTorch:

- **Causal Shifted Encoding (`models/sequence_data.py`):**
  - Token `0` = `PAD_INTERACTION`, Token `1` = `START_INTERACTION` (used at $t = 0$ so no response is needed to predict step 0), Tokens `2..3` = `UNK(0/1)`, Tokens `4..` = known `(skill_t-1, y_t-1)`.
  - At step $t$, the LSTM receives $(s_{t-1}, y_{t-1})$ (or `START` at $t = 0$) and outputs logits over all skills, selecting the column corresponding to target skill $s_t$.
- **Training & Regularization:** Dropout on embeddings and LSTM hidden states, masked binary cross-entropy loss (`BCEWithLogitsLoss` over non-padded positions), gradient clipping, Adam optimizer, validation-based early stopping (`patience = 5`, max 50 epochs), and best-validation checkpoint restoration.

### Model H — Self-Attentive Knowledge Tracing (`models/sakt.py`)

Transformer-style causal attention network consistent with SAKT:

- **Inputs:** Shifted past interaction embeddings + learned positional embeddings (`max_seq_len` $\in \{50, 100\}$) form Keys and Values; target skill embeddings (`s_t`) form Queries.
- **Masking:** Strict upper-triangular causal attention mask (`diagonal=1`) prevents query step $t$ from attending to any position $j > t$ (which would correspond to interactions $\ge t$). Combined with `key_padding_mask` on `PAD_INTERACTION` tokens. (Because `START` at position `0` is unpadded for every real sequence, softmax never encounters all-masked rows.)
- **Blocks & Simplifications Relative to Published SAKT:** Uses a single attention + 2-layer ReLU feed-forward block with Pre-Norm LayerNorm, residual connections, and linear prediction head, plus a dedicated `START_INTERACTION` token so step $t = 0$ predictions align cleanly with BKT and PFA without dropping the first item.

---

## 2. Controlled Sequence Parity vs. Full-History Setting

- **Primary Controlled Benchmark (`sequence_scope="student_skill"`):**
  - BKT Models A–E operate on independent `(student_id, skill)` sequences (1 assignment proxy group per sequence, max length `10` in first-attempt datasets).
  - To ensure **strictly fair comparison**, PFA, DKT, and SAKT are trained and evaluated on the **exact same `(student_id, skill)` sequence boundaries** and **bit-for-bit identical target interaction sets** (`[eval_start:]`). Models B–H observe the exact same history before predicting every target.
- **Single-Skill Restriction:** Because each sequence in `student_skill` mode contains only one proxy `AssignmentGroup_<ID>`, DKT and SAKT cannot leverage cross-assignment / cross-skill transfer within a sequence in the primary controlled comparison. Any future full-student-history (`sequence_scope="student_global"`) experiment must be reported separately as an *extended-information* setting rather than a direct controlled comparison against single-skill BKT.

---

## 3. Reproducibility & Nondeterminism

- CPU-only execution is supported automatically (`resolve_device()`); CUDA is used only if detected.
- Python, NumPy, and PyTorch RNGs are seeded via `set_reproducible_seed(seed)`.
- Minor nondeterminism may still arise across different hardware/PyTorch versions due to floating-point reduction order in multi-head attention and Adam updates.

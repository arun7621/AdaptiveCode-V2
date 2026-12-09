# AdaptiveCode V2 — Preliminary Source-Only Validation Findings

> **Scope & Leakage Safeguard:** All parameters, assignment-group priors, and hyperparameters were estimated and evaluated strictly on source **training (70%)** and **validation (15%)** students. The **15% held-out test split** was sealed and untouched throughout.

## 1. Training & Validation Configuration

- **Datasets:** `codeworkout_s19_first_attempts.csv` and `codeworkout_f19_first_attempts.csv` (AssignmentGroup proxy skills, not verified programming concepts).
- **Split & Seed:** `70%` train / `15%` validation / `15%` sealed test, random seed `42`.
- **Diagnostic Lengths:** `N = 1, 2, 3, 4` evaluated under both **common-horizon** (`eval_start = 4`) and **immediate post-diagnostic** (`eval_start = N`).
- **Primary Selection Criterion:** Mean validation **Log Loss** across `N = 1..4` (common horizon).

## 2. Fitted Shared BKT Parameters & Fallbacks

| Cohort | Train Students | Val Students | Sealed Test (Untouched) | P(L0) | P(T) | P(G) | P(S) | Source | Fallback |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |
| `S19` | 289 | 62 | 62 | 0.2379 | 0.0472 | 0.1783 | 0.2140 | fitted_on_train | False |
| `F19` | 354 | 76 | 76 | 0.1863 | 0.0396 | 0.1496 | 0.2198 | fitted_on_train | False |

## 3. Source-Training Assignment-Group Priors

| Cohort | Assignment Proxy Group | Train Sequences | Mastery Prior (mu) | Correctness Prior (mu_q) | Global Fallback |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `S19` | `AssignmentGroup_439` | 271 | 0.1432 | 0.4088 | False |
| `S19` | `AssignmentGroup_487` | 234 | 0.1251 | 0.3638 | False |
| `S19` | `AssignmentGroup_492` | 254 | 0.2901 | 0.4265 | False |
| `S19` | `AssignmentGroup_494` | 218 | 0.2186 | 0.3730 | False |
| `S19` | `AssignmentGroup_502` | 210 | 0.4285 | 0.4937 | False |
| `F19` | `AssignmentGroup_439` | 349 | 0.0806 | 0.3326 | False |
| `F19` | `AssignmentGroup_487` | 345 | 0.0647 | 0.2943 | False |
| `F19` | `AssignmentGroup_492` | 345 | 0.1884 | 0.3299 | False |
| `F19` | `AssignmentGroup_494` | 342 | 0.2214 | 0.3393 | False |
| `F19` | `AssignmentGroup_502` | 337 | 0.3806 | 0.4678 | False |

## 4. Selected Hyperparameters (Validation Log Loss)

- **S19 Model D:** `kappa = 1.0` → Val Mean Log Loss `0.5837`, Brier `0.1980`, ROC-AUC `0.7576`
- **S19 Model E (Common Horizon):** `kappa = 2.0`, `w = 0.5` → Val Mean Log Loss `0.5819`, Brier `0.1972`, ROC-AUC `0.7590`
- **S19 Model E (Immediate Post-Diag):** `kappa = 1.0`, `w = 0.5` → Val Mean Log Loss `0.5735`, Brier `0.1934`, ROC-AUC `0.7611`
- **F19 Model D:** `kappa = 1.0` → Val Mean Log Loss `0.5543`, Brier `0.1849`, ROC-AUC `0.7734`
- **F19 Model E (Common Horizon):** `kappa = 4.0`, `w = 0.25` → Val Mean Log Loss `0.5525`, Brier `0.1840`, ROC-AUC `0.7766`
- **F19 Model E (Immediate Post-Diag):** `kappa = 2.0`, `w = 0.25` → Val Mean Log Loss `0.5484`, Brier `0.1823`, ROC-AUC `0.7720`

## 5. Validation Comparison Against Model B Baseline (N = 3)

| Cohort | Horizon Mode | Model | Config | Val ROC-AUC | Val Brier | Val Log Loss |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `S19` | `common_horizon` | MODEL_B | BKT sequential | 0.7569 | 0.1975 | 0.5826 |
| `S19` | `common_horizon` | MODEL_C | Laplace (c+1)/(n+2) | 0.7548 | 0.1981 | 0.5840 |
| `S19` | `common_horizon` | MODEL_D | kappa=1.0 | 0.7585 | 0.1976 | 0.5830 |
| `S19` | `common_horizon` | MODEL_E | kappa=2.0, w=0.5 | 0.7603 | 0.1972 | 0.5818 |
| `S19` | `common_horizon` | MODEL_E | kappa=2.0, w=1.0 (ablation) | 0.7593 | 0.1978 | 0.5833 |
| `S19` | `immediate_post_diag` | MODEL_B | BKT sequential | 0.7592 | 0.1937 | 0.5744 |
| `S19` | `immediate_post_diag` | MODEL_C | Laplace (c+1)/(n+2) | 0.7510 | 0.1966 | 0.5812 |
| `S19` | `immediate_post_diag` | MODEL_D | kappa=1.0 | 0.7606 | 0.1948 | 0.5771 |
| `S19` | `immediate_post_diag` | MODEL_E | kappa=2.0, w=0.5 | 0.7634 | 0.1934 | 0.5735 |
| `S19` | `immediate_post_diag` | MODEL_E | kappa=2.0, w=1.0 (ablation) | 0.7629 | 0.1940 | 0.5750 |
| `F19` | `common_horizon` | MODEL_B | BKT sequential | 0.7761 | 0.1840 | 0.5525 |
| `F19` | `common_horizon` | MODEL_C | Laplace (c+1)/(n+2) | 0.7714 | 0.1867 | 0.5577 |
| `F19` | `common_horizon` | MODEL_D | kappa=1.0 | 0.7747 | 0.1843 | 0.5531 |
| `F19` | `common_horizon` | MODEL_E | kappa=4.0, w=0.25 | 0.7772 | 0.1840 | 0.5523 |
| `F19` | `common_horizon` | MODEL_E | kappa=4.0, w=1.0 (ablation) | 0.7764 | 0.1847 | 0.5538 |
| `F19` | `immediate_post_diag` | MODEL_B | BKT sequential | 0.7767 | 0.1819 | 0.5475 |
| `F19` | `immediate_post_diag` | MODEL_C | Laplace (c+1)/(n+2) | 0.7645 | 0.1861 | 0.5569 |
| `F19` | `immediate_post_diag` | MODEL_D | kappa=1.0 | 0.7707 | 0.1834 | 0.5510 |
| `F19` | `immediate_post_diag` | MODEL_E | kappa=4.0, w=0.25 | 0.7762 | 0.1821 | 0.5480 |
| `F19` | `immediate_post_diag` | MODEL_E | kappa=4.0, w=1.0 (ablation) | 0.7730 | 0.1840 | 0.5522 |

## 6. Ablation Summary & Caveats

- Model D Note: p_D = (c + kappa * mu) / (n + kappa) is a population-shrinkage heuristic, not an exact posterior of the BKT hidden-state model, because raw correctness counts and latent mastery are distinct quantities.
- Model E Note: This is a candidate reliability-adjusted blending heuristic. Its two components (p_B and p_diag) share the same diagnostic observations and are not independent evidence; emission inversion also assumes approximately stationary mastery within the diagnostic window, and improved predictive performance is not guaranteed.
- Compare `Model E (w=0.0)` (= Model B exact), `Model E (w=1.0)` (pure emission-inverted diagnostic estimate), and `Model D` (raw count shrinkage without emission inversion) in `validation_metrics.csv` to inspect whether blending or emission inversion improves validation log loss over sequential BKT (`Model B`).
- Held-out test benchmarks are intentionally deferred until PFA, DKT, and SAKT baselines are finalized.

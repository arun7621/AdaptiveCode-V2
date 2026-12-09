# AdaptiveCode V2 — Phase 4 Final Held-Out Multi-Cohort Benchmark Findings

> **Protocol & Confirmatory Scope:** All settings were frozen in `frozen_protocol.json` prior to held-out evaluation. Fixed `seed=42` held-out test partitions (`76` F19 students, `62` S19 students) remained invariant across all `10` runs (`seeds = 42, 123, 2026, 7, 21, 100, 314, 512, 777, 1024`). Because V1 previously evaluated Spring 2019 data, **Experiment B (Fall 2019 within-cohort)** serves as the principal confirmatory evaluation.

## 1. Primary Confirmatory Hypothesis Result (`Model E` vs. `Model B`)

- **Setting:** Experiment B (`F19` within-cohort), `first_attempts`, `N = 3`, `immediate_post_diag` (`eval_start = 3`).
- **Sample Size:** `76` unique held-out students, `2515` unique target interactions, `10` seeds.
- **Interaction-Weighted Estimand:** Mean Log Loss(Model E) = `0.52940` vs. Log Loss(Model B) = `0.52946`.
- **Paired Difference (`E - B`):** `-0.000060` (95% student-clustered bootstrap CI: `[-0.001289, +0.001183]`, relative reduction `0.01%`, permutation `p = 0.9223`).
- **Student-Weighted Sensitivity Estimand:** Paired Difference (`E - B`) = `+0.000080` (95% CI: `[-0.001174, +0.001298]`, permutation `p = 0.8979`).

## 2. Eight-Model Within-Cohort Test Performance (`N = 3`, `immediate_post_diag`, 10-Seed Mean ± SD)

| Experiment | Model | ROC-AUC | Log Loss | Brier Score | Accuracy | F1 | ECE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXP_A_S19_WITHIN` | Model A: Standard BKT | 0.7363 ± 0.0002 | 0.5804 ± 0.0005 | 0.1967 ± 0.0002 | 0.7132 | 0.5626 | 0.0332 |
| `EXP_A_S19_WITHIN` | Model B: Diagnostic-Updated Standard BKT | 0.7746 ± 0.0001 | 0.5461 ± 0.0005 | 0.1812 ± 0.0002 | 0.7461 | 0.6415 | 0.0404 |
| `EXP_A_S19_WITHIN` | Model C: Proposed Diagnostic-Initialized BKT | 0.7630 ± 0.0002 | 0.5564 ± 0.0007 | 0.1854 ± 0.0003 | 0.7417 | 0.6466 | 0.0518 |
| `EXP_A_S19_WITHIN` | Model D: Population-Informed Diagnostic BKT (Candidate) | 0.7705 ± 0.0004 | 0.5501 ± 0.0005 | 0.1830 ± 0.0002 | 0.7418 | 0.6312 | 0.0354 |
| `EXP_A_S19_WITHIN` | Model E: Reliability-Weighted Diagnostic BKT (Candidate) | 0.7760 ± 0.0013 | 0.5464 ± 0.0010 | 0.1814 ± 0.0004 | 0.7437 | 0.6384 | 0.0387 |
| `EXP_A_S19_WITHIN` | Model F: Performance Factors Analysis (PFA) | 0.7806 ± 0.0006 | 0.5458 ± 0.0007 | 0.1812 ± 0.0002 | 0.7481 | 0.6314 | 0.0505 |
| `EXP_A_S19_WITHIN` | Model G: Deep Knowledge Tracing (DKT) | 0.7888 ± 0.0020 | 0.5367 ± 0.0021 | 0.1779 ± 0.0009 | 0.7502 | 0.6526 | 0.0423 |
| `EXP_A_S19_WITHIN` | Model H: Self-Attentive Knowledge Tracing (SAKT) | 0.7876 ± 0.0024 | 0.5391 ± 0.0036 | 0.1792 ± 0.0013 | 0.7455 | 0.6501 | 0.0464 |
| `EXP_B_F19_WITHIN` | Model A: Standard BKT | 0.7480 ± 0.0002 | 0.5605 ± 0.0005 | 0.1879 ± 0.0002 | 0.7338 | 0.5683 | 0.0316 |
| `EXP_B_F19_WITHIN` | Model B: Diagnostic-Updated Standard BKT | 0.7835 ± 0.0001 | 0.5295 ± 0.0002 | 0.1743 ± 0.0001 | 0.7547 | 0.6266 | 0.0334 |
| `EXP_B_F19_WITHIN` | Model C: Proposed Diagnostic-Initialized BKT | 0.7693 ± 0.0002 | 0.5380 ± 0.0004 | 0.1776 ± 0.0002 | 0.7515 | 0.6335 | 0.0315 |
| `EXP_B_F19_WITHIN` | Model D: Population-Informed Diagnostic BKT (Candidate) | 0.7803 ± 0.0017 | 0.5318 ± 0.0008 | 0.1753 ± 0.0003 | 0.7522 | 0.6136 | 0.0292 |
| `EXP_B_F19_WITHIN` | Model E: Reliability-Weighted Diagnostic BKT (Candidate) | 0.7846 ± 0.0029 | 0.5294 ± 0.0004 | 0.1743 ± 0.0001 | 0.7561 | 0.6300 | 0.0287 |
| `EXP_B_F19_WITHIN` | Model F: Performance Factors Analysis (PFA) | 0.7916 ± 0.0012 | 0.5231 ± 0.0003 | 0.1722 ± 0.0002 | 0.7559 | 0.6064 | 0.0263 |
| `EXP_B_F19_WITHIN` | Model G: Deep Knowledge Tracing (DKT) | 0.8057 ± 0.0017 | 0.5059 ± 0.0018 | 0.1659 ± 0.0007 | 0.7591 | 0.6192 | 0.0184 |
| `EXP_B_F19_WITHIN` | Model H: Self-Attentive Knowledge Tracing (SAKT) | 0.8048 ± 0.0029 | 0.5070 ± 0.0034 | 0.1661 ± 0.0014 | 0.7635 | 0.6200 | 0.0230 |

## 3. Cross-Cohort Generalization (`N = 3`, `immediate_post_diag`)

| Experiment | Type | Model | ROC-AUC | Log Loss | Brier Score | Accuracy | ECE |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `EXP_C_S19_TO_F19` | `cross_cohort` | Model A: Standard BKT | 0.7478 | 0.5606 | 0.1877 | 0.7350 | 0.0292 |
| `EXP_C_S19_TO_F19` | `cross_cohort` | Model B: Diagnostic-Updated Standard BKT | 0.7835 | 0.5321 | 0.1751 | 0.7546 | 0.0370 |
| `EXP_C_S19_TO_F19` | `cross_cohort` | Model C: Proposed Diagnostic-Initialized BKT | 0.7695 | 0.5414 | 0.1788 | 0.7536 | 0.0447 |
| `EXP_C_S19_TO_F19` | `cross_cohort` | Model D: Population-Informed Diagnostic BKT (Candidate) | 0.7819 | 0.5334 | 0.1756 | 0.7562 | 0.0299 |
| `EXP_C_S19_TO_F19` | `cross_cohort` | Model E: Reliability-Weighted Diagnostic BKT (Candidate) | 0.7868 | 0.5314 | 0.1748 | 0.7555 | 0.0333 |
| `EXP_C_S19_TO_F19` | `cross_cohort` | Model F: Performance Factors Analysis (PFA) | 0.7896 | 0.5237 | 0.1726 | 0.7555 | 0.0344 |
| `EXP_C_S19_TO_F19` | `cross_cohort` | Model G: Deep Knowledge Tracing (DKT) | 0.8039 | 0.5124 | 0.1682 | 0.7594 | 0.0357 |
| `EXP_C_S19_TO_F19` | `cross_cohort` | Model H: Self-Attentive Knowledge Tracing (SAKT) | 0.8059 | 0.5099 | 0.1671 | 0.7632 | 0.0351 |
| `EXP_D_F19_TO_S19` | `cross_cohort` | Model A: Standard BKT | 0.7363 | 0.5818 | 0.1975 | 0.7140 | 0.0392 |
| `EXP_D_F19_TO_S19` | `cross_cohort` | Model B: Diagnostic-Updated Standard BKT | 0.7745 | 0.5434 | 0.1803 | 0.7437 | 0.0305 |
| `EXP_D_F19_TO_S19` | `cross_cohort` | Model C: Proposed Diagnostic-Initialized BKT | 0.7633 | 0.5528 | 0.1841 | 0.7442 | 0.0374 |
| `EXP_D_F19_TO_S19` | `cross_cohort` | Model D: Population-Informed Diagnostic BKT (Candidate) | 0.7680 | 0.5488 | 0.1827 | 0.7409 | 0.0278 |
| `EXP_D_F19_TO_S19` | `cross_cohort` | Model E: Reliability-Weighted Diagnostic BKT (Candidate) | 0.7731 | 0.5447 | 0.1808 | 0.7444 | 0.0272 |
| `EXP_D_F19_TO_S19` | `cross_cohort` | Model F: Performance Factors Analysis (PFA) | 0.7807 | 0.5446 | 0.1806 | 0.7449 | 0.0356 |
| `EXP_D_F19_TO_S19` | `cross_cohort` | Model G: Deep Knowledge Tracing (DKT) | 0.7892 | 0.5325 | 0.1763 | 0.7503 | 0.0254 |
| `EXP_D_F19_TO_S19` | `cross_cohort` | Model H: Self-Attentive Knowledge Tracing (SAKT) | 0.7899 | 0.5316 | 0.1762 | 0.7505 | 0.0244 |
| `SUPP_C_S19_TO_ALL_F19` | `supplementary_full_target_transfer` | Model A: Standard BKT | 0.7480 | 0.5696 | 0.1918 | 0.7264 | 0.0247 |
| `SUPP_C_S19_TO_ALL_F19` | `supplementary_full_target_transfer` | Model B: Diagnostic-Updated Standard BKT | 0.7819 | 0.5404 | 0.1787 | 0.7509 | 0.0268 |
| `SUPP_C_S19_TO_ALL_F19` | `supplementary_full_target_transfer` | Model C: Proposed Diagnostic-Initialized BKT | 0.7713 | 0.5493 | 0.1824 | 0.7463 | 0.0421 |
| `SUPP_C_S19_TO_ALL_F19` | `supplementary_full_target_transfer` | Model D: Population-Informed Diagnostic BKT (Candidate) | 0.7763 | 0.5419 | 0.1793 | 0.7512 | 0.0227 |
| `SUPP_C_S19_TO_ALL_F19` | `supplementary_full_target_transfer` | Model E: Reliability-Weighted Diagnostic BKT (Candidate) | 0.7805 | 0.5396 | 0.1784 | 0.7513 | 0.0230 |
| `SUPP_C_S19_TO_ALL_F19` | `supplementary_full_target_transfer` | Model F: Performance Factors Analysis (PFA) | 0.7862 | 0.5351 | 0.1772 | 0.7481 | 0.0281 |
| `SUPP_C_S19_TO_ALL_F19` | `supplementary_full_target_transfer` | Model G: Deep Knowledge Tracing (DKT) | 0.7946 | 0.5273 | 0.1744 | 0.7496 | 0.0308 |
| `SUPP_C_S19_TO_ALL_F19` | `supplementary_full_target_transfer` | Model H: Self-Attentive Knowledge Tracing (SAKT) | 0.7919 | 0.5328 | 0.1769 | 0.7390 | 0.0386 |
| `SUPP_D_F19_TO_ALL_S19` | `supplementary_full_target_transfer` | Model A: Standard BKT | 0.7355 | 0.6049 | 0.2076 | 0.6997 | 0.0562 |
| `SUPP_D_F19_TO_ALL_S19` | `supplementary_full_target_transfer` | Model B: Diagnostic-Updated Standard BKT | 0.7691 | 0.5689 | 0.1913 | 0.7252 | 0.0243 |
| `SUPP_D_F19_TO_ALL_S19` | `supplementary_full_target_transfer` | Model C: Proposed Diagnostic-Initialized BKT | 0.7609 | 0.5729 | 0.1931 | 0.7233 | 0.0059 |
| `SUPP_D_F19_TO_ALL_S19` | `supplementary_full_target_transfer` | Model D: Population-Informed Diagnostic BKT (Candidate) | 0.7665 | 0.5713 | 0.1924 | 0.7239 | 0.0257 |
| `SUPP_D_F19_TO_ALL_S19` | `supplementary_full_target_transfer` | Model E: Reliability-Weighted Diagnostic BKT (Candidate) | 0.7688 | 0.5687 | 0.1912 | 0.7275 | 0.0245 |
| `SUPP_D_F19_TO_ALL_S19` | `supplementary_full_target_transfer` | Model F: Performance Factors Analysis (PFA) | 0.7751 | 0.5685 | 0.1909 | 0.7221 | 0.0389 |
| `SUPP_D_F19_TO_ALL_S19` | `supplementary_full_target_transfer` | Model G: Deep Knowledge Tracing (DKT) | 0.7838 | 0.5554 | 0.1862 | 0.7259 | 0.0224 |
| `SUPP_D_F19_TO_ALL_S19` | `supplementary_full_target_transfer` | Model H: Self-Attentive Knowledge Tracing (SAKT) | 0.7820 | 0.5586 | 0.1877 | 0.7262 | 0.0328 |

## 4. Paired Statistical Tests Summary (`N = 3`, `immediate_post_diag`, Holm-Corrected Within Families)

| Family | Comparison | Paired Diff (`E - Ref`) | 95% Bootstrap CI | Perm `p` | Holm `p` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `PRIMARY_CONFIRMATORY` | F19 Within immediate_post_diag N=3: Model E vs B | `-0.000060` | `[-0.001289, +0.001183]` | 0.9223 | 0.9223 |
| `DIAG_LEN_F19_common_horizon` | F19 Within common_horizon N=3: Model E vs B | `-0.000676` | `[-0.001803, +0.000430]` | 0.2510 | 1.0000 |
| `DIAG_LEN_S19_immediate_post_diag` | S19 Within immediate_post_diag N=3: Model E vs B | `+0.000292` | `[-0.000898, +0.001610]` | 0.6524 | 1.0000 |
| `DIAG_LEN_S19_common_horizon` | S19 Within common_horizon N=3: Model E vs B | `+0.000916` | `[-0.000066, +0.001991]` | 0.0915 | 0.3660 |
| `CROSS_COHORT_N3` | S19→F19 Cross immediate_post_diag N=3: Model E vs B | `-0.000656` | `[-0.001724, +0.000461]` | 0.2615 | 0.4798 |
| `CROSS_COHORT_N3` | S19→F19 Cross common_horizon N=3: Model E vs B | `-0.000622` | `[-0.001602, +0.000395]` | 0.2399 | 0.4798 |
| `CROSS_COHORT_N3` | F19→S19 Cross immediate_post_diag N=3: Model E vs B | `+0.001283` | `[+0.000074, +0.002428]` | 0.0331 | 0.1324 |
| `CROSS_COHORT_N3` | F19→S19 Cross common_horizon N=3: Model E vs B | `+0.001079` | `[+0.000032, +0.002181]` | 0.0606 | 0.1818 |
| `F19_CONFIRMATORY_VS_BASELINES` | F19 Confirmatory N=3 Imm: Model E vs A | `-0.031126` | `[-0.043584, -0.019824]` | 0.0001 | 0.0006 |
| `F19_CONFIRMATORY_VS_BASELINES` | F19 Confirmatory N=3 Imm: Model E vs C | `-0.008620` | `[-0.011939, -0.005139]` | 0.0001 | 0.0006 |
| `F19_CONFIRMATORY_VS_BASELINES` | F19 Confirmatory N=3 Imm: Model E vs D | `-0.002433` | `[-0.004921, -0.000157]` | 0.0523 | 0.1046 |
| `F19_CONFIRMATORY_VS_BASELINES` | F19 Confirmatory N=3 Imm: Model E vs F | `+0.006346` | `[-0.004767, +0.017105]` | 0.2798 | 0.2798 |
| `F19_CONFIRMATORY_VS_BASELINES` | F19 Confirmatory N=3 Imm: Model E vs G | `+0.023493` | `[+0.013464, +0.033702]` | 0.0001 | 0.0006 |
| `F19_CONFIRMATORY_VS_BASELINES` | F19 Confirmatory N=3 Imm: Model E vs H | `+0.022433` | `[+0.012462, +0.032867]` | 0.0001 | 0.0006 |

## 5. Computational Efficiency Summary (`F19` Confirmatory Hardware Benchmark, CPU)

| Model | Params | Fit (s) | HPO (s) | Single Lat (ms) | Batch Lat (ms/1k) | Storage (bytes) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Model A: Standard BKT | 4 | 1.76 | 0.00 | 0.004 | 3.73 | 113 |
| Model B: Diagnostic-Updated Standard BKT | 4 | 1.76 | 0.00 | 0.016 | 5.67 | 113 |
| Model C: Proposed Diagnostic-Initialized BKT | 0 | 0.00 | 0.00 | 0.003 | 4.28 | 0 |
| Model D: Population-Informed Diagnostic BKT (Candidate) | 14 | 1.76 | 16.94 | 0.008 | 5.29 | 648 |
| Model E: Reliability-Weighted Diagnostic BKT (Candidate) | 14 | 1.76 | 16.94 | 0.016 | 7.20 | 648 |
| Model F: Performance Factors Analysis (PFA) | 18 | 0.10 | 0.78 | 0.189 | 1.45 | 724 |
| Model G: Deep Knowledge Tracing (DKT) | 25926 | 15.27 | 30.95 | 0.635 | 14.16 | 107,025 |
| Model H: Self-Attentive Knowledge Tracing (SAKT) | 41473 | 12.82 | 53.85 | 1.061 | 12.02 | 173,503 |

## 6. Secondary All-Attempts Robustness Note

- Evaluated on `codeworkout_s19_all_attempts.csv` (69,627 rows) and `codeworkout_f19_all_attempts.csv` (125,578 rows) across seeds `[42]` (1 seed on CPU due to up to 422-step padding overhead in neural sequence models). Results are recorded objectively in `robustness_comparison.csv` and `fig12_first_vs_all_attempts_robustness.png`.

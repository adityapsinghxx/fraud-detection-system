# FraudGuard — Ablation, Calibration & Policy Evaluation Report

## 1. Progressive Feature & Model Ablation
| Stage | Deployable | Features | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Recall @ 1% FPR | Recall @ 5% FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Raw Checkout) | Yes | 14 | `0.14723` | `0.12285` | `0.74494` | `8.89%` | `24.16%` |
| LightGBM (Raw Checkout) | Yes | 14 | `0.26892` | `0.25199` | `0.80556` | `19.53%` | `39.05%` |
| LightGBM v2 (+Card Velocity) | Yes | 23 | `0.28335` | `0.26346` | `0.81854` | `19.82%` | `40.19%` |
| LightGBM v3 (+Cross-Entity & Tenure) | Yes | 51 | `0.27437` | `0.25346` | `0.82505` | `18.81%` | `39.80%` |
| LightGBM v4 (+Gateway AVS/Dist, cfg_reg_47) | Yes | 61 | `0.32952` | `0.28416` | `0.83456` | `21.02%` | `41.87%` |
| LightGBM Offline Ref (+Vesta C1-C14, D1-D15) | Offline Ref | 91 | `0.50074` | `0.51982` | `0.89861` | `45.25%` | `63.48%` |

## 2. Calibration Comparison (`val_cal` -> `val_eval`)
| Method | Selected | Brier | Log-Loss | ECE | Val-Eval PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| none | No | `0.026187` | `0.108857` | `0.008264` | `0.32952` |
| platt | **Yes** | `0.026163` | `0.106789` | `0.003016` | `0.32952` |
| isotonic | No | `0.026337` | `0.107497` | `0.003487` | `0.31419` |

## 3. Cost-Policy Comparison (`Test` Set under Unified Economics)
| Policy | Constrained (<=12%) | Flagged % | Genuine Blocked | Dollar Recall % | Net Savings ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Approve All (Baseline) | Yes | `0.00%` | `0` | `0.00%` | `$-0.00` |
| Global Thresholds (<= 12% cap) | Yes | `11.36%` | `149` | `52.91%` | `$182,417.50` |
| Amount-Aware Constrained (V=$2.19) | Yes | `12.58%` | `78` | `65.58%` | `$209,062.89` |
| Amount-Aware Unconstrained (Ref) | No | `22.62%` | `53` | `71.83%` | `$213,311.21` |

**Single-Transaction Inference + SHAP Latency:** `p50 = 109.40 ms`, `p95 = 116.69 ms`

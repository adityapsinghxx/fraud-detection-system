# FraudGuard — Real-Time Card Fraud Detection System

![Fraud Detection CI](https://github.com/adityapsinghxx/fraud-detection-system/actions/workflows/ci.yml/badge.svg)

An end-to-end machine learning fraud detection platform built on the Kaggle **IEEE-CIS Fraud Detection** dataset (`590,540` transactions, `3.50%` fraud rate). It pairs a **Platt-calibrated LightGBM** model and a cost-evaluated **Approve / Verify / Block** decision engine with live **SQLite** card-history velocity tracking, per-transaction **SHAP** explainability, an analyst **Review Queue**, Bearer-token authentication, **Docker** containerization, and automated **GitHub Actions CI**—all served from a single **FastAPI + HTML/CSS/JS** service.

---

## Key Engineering Highlights

* **Zero Training–Serving Feature Skew (v4 `61`-Feature Engine):** Both batch training (`src/features.py`) and live API inference (`api/main.py` + `api/db.py`) share the exact same feature logic—covering 14 payment/card/device attributes, 10 real-time gateway AVS/distance fields (`dist1`, `M1`–`M9`), and 37 backward-looking velocity & behavioral signals:
  * **Primary `card1_card2_addr1` & fallback `card1_card2` velocity:** `5m / 1h / 6h / 24h` counts, spend sums, velocity acceleration, Welford spend `z-score`, `amt_to_card_mean`, `amt_cents`, `log_amt`, `card_id_tenure_hours`, distinct devices/products/emails, and new-entity flags.
  * **Missing-`addr1` fallback (`card1_card2`):** Recovers velocity and tenure tracking for digital/international transactions (e.g., `ProductCD='C'`) where billing `addr1` is missing.
  * **Localized Cross-Entity Fraud-Ring Velocity:** 24h transaction counts and distinct cards seen per `device@addr1` and `email@addr1` without pooling unrelated global users.
  * **Real-Time Gateway Signals (`dist1`, `M1`–`M9`):** Standard per-transaction gateway AVS/name/address match flags and distance signals served identically in `/predict` and training.
  * Missing card/address and missing device keys are isolated so `None`/`NaN` values never pool unrelated entities or inflate device counts.
* **Safe Native Model Artifacts:** Model weights are exported in LightGBM's native text format (`models/app_lgb.txt`) alongside plain JSON metadata (`models/app_artifacts.json`) and `models/ablation_report.md`, eliminating fragile `joblib` pickles.
* **Leak-Free Chronological Validation & Progressive 6-Stage Ablation:** Transactions are sorted strictly by `TransactionDT` and split into **70% Train** (`413,378`), **7.5% Val-Cal** (`44,290`), **7.5% Val-Eval** (`44,291`), and **15% Test** (`88,581`). `src/train.py` benchmarks 5 deployable stages (`Logistic Regression Raw` → `LightGBM Raw` → `LightGBM v2 Velocity` → `LightGBM v3 Cross-Entity & Tenure` → `LightGBM v4 +Gateway`) plus Stage 5 (`Offline Vesta Reference`, batch-only ceiling), compares calibration (`none` / `platt` / `isotonic`), and benchmarks single-row SHAP inference latency.
* **Unified Single-Service Console:** FastAPI serves both the REST API and the clean light-mode HTML/CSS/JS console (`frontend/`) on a single port, backed by SQLite in **WAL mode** initialized via FastAPI's `lifespan` hook.
* **Security, Validation & CI:** Strict Pydantic input bounds enforce `422` validation on malformed payloads; analyst routes (`/history`, `/transactions/{id}`, `/review`, `/summary`, `/auth/events`) require HMAC-SHA256 signed Bearer tokens (`pbkdf2_sha256` salted password hashes); rate limiting protects `/predict` and `/auth/login`; `ruff` linting and automated `pytest` tests (`17` tests including synthetic end-to-end training verification) run on every push via GitHub Actions.

---

## Model, Calibration & Cost-Policy Results

*(Metrics below are from the committed v4 `61`-feature champion in [models/app_artifacts.json](models/app_artifacts.json) and [models/ablation_report.md](models/ablation_report.md), trained chronologically on Kaggle IEEE-CIS (`590,540` transactions).)*

### 1. Progressive Feature & Model Ablation (`88,581` Untouched Test Transactions)

| Stage | Deployable | Features | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Recall @ 1% FPR | Recall @ 5% FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Raw Checkout) | Yes | 14 | `0.14723` | `0.12285` | `0.74494` | `8.89%` | `24.16%` |
| LightGBM (Raw Checkout) | Yes | 14 | `0.26892` | `0.25199` | `0.80556` | `19.53%` | `39.05%` |
| LightGBM v2 (+Card Velocity) | Yes | 23 | `0.28335` | `0.26346` | `0.81854` | `19.82%` | `40.19%` |
| LightGBM v3 (+Cross-Entity & Tenure) | Yes | 51 | `0.27437` | `0.25346` | `0.82505` | `18.81%` | `39.80%` |
| **LightGBM v4 (+Gateway AVS/Dist, `cfg_reg_47`)** | **Yes** | **61** | **`0.32952`** | **`0.28416`** | **`0.83456`** | **`21.02%`** | **`41.87%`** |
| LightGBM Offline Ref (+Vesta `C1–C14`, `D1–D15`) | Offline Ref | 91 | `0.50074` | `0.51982` | `0.89861` | `45.25%` | `63.48%` |

* **Hyperparameter Validation:** 3-fold expanding CV inside `train` selected regularized **`cfg_reg_47`** (`num_leaves=47`, `1,199` trees, CV PR-AUC `0.30354`), avoiding high-variance `95`-leaf overfitting on high-cardinality card/address IDs.
* **Runtime & Explainability (`Test`):** `0.28416` Test PR-AUC (`0.83456` ROC-AUC), `Brier 0.029075`, `ECE 0.007625`; single-transaction prediction + SHAP latency **`p50 = 109.40 ms`**, **`p95 = 116.69 ms`**.

### 2. Probability Calibration (`val_cal` → `val_eval`)
Evaluating `none` vs. `platt` vs. `isotonic` on `val_eval` selected **Platt scaling** (`coef = 0.9263`, `intercept = 0.1403`), reducing **ECE from `0.008264` to `0.003016`**, **Log-loss from `0.108857` to `0.106789`**, and **Brier from `0.026187` to `0.026163`** with zero ranking loss (`Val-Eval PR-AUC = 0.32952`). Across `0%–30%` risk bands (>98% of volume), predicted probabilities match empirical fraud rates (`1.46%` vs `1.61%`, `13.92%` vs `13.89%`, `24.25%` vs `23.36%`).

### 3. Cost-Based Decision Engine (`config/cost_policy.json`)
Evaluated under illustrative merchant economics (`F = $0.50` verification fee, `s = 15%` 2FA slip-through, `d = 10%` 2FA drop-off, `m = 20%` profit margin, `K = $20.00` false-block annoyance cost) with a **≤ 12% operational review budget** (`max_flagged_rate = 0.12`):

| Policy (Untouched Test Set) | Within Budget | Flagged % | Genuine Blocked | Dollar Recall % | Net Savings ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Approve All (Baseline) | Yes | `0.00%` | `0` | `0.00%` | `$0.00` |
| Global Thresholds (`<= 12%` cap) | Yes | `11.36%` | `149` | `52.91%` | `$182,417.50` |
| **Amount-Aware Constrained (`V = $2.19`, Active)** | **Yes** | **`12.58%`** | **`78`** | **`65.58%`** | **`$209,062.89`** |
| Amount-Aware Unconstrained (Ref, `V = $0`) | No | `22.62%` | `53` | `71.83%` | `$213,311.21` |

* Solving for `V_friction* = $2.19` on `val_cal` cuts flagged volume nearly in half vs. unconstrained routing (`22.62%` → `12.58%`), reduces false genuine blocks nearly in half vs. `Global Thresholds` (`149` → `78`), and delivers **`+$26,645.39`** higher test net savings than static global thresholds.

---

## Web Console & API Overview

### Risk Console Tabs (`http://127.0.0.1:8000/`)
1. **Check a payment (Public):** One-click scenario presets (*Everyday grocery*, *Big spend on a new phone*, *Unfamiliar card*) or custom checkout input (with card/billing/gateway codes tucked cleanly under *Card, billing & gateway codes*) displaying the calibrated risk score, Approve/Verify/Block verdict, expected-cost comparison bars, top SHAP drivers, and collapsible live card & cross-entity history signals.
2. **Review cases (Analyst Auth):** Filterable (`pending`, `approved`, `confirmed_fraud`, `all`) and sortable (`exposure`, `risk`, `recent`) queue with card-group context, optional analyst notes, row-click inspection modal, and pending-count badge.
3. **Dashboard (Analyst Auth):** Held-out model benchmarks, progressive ablation & policy-comparison tables (`/model-info`), portfolio KPIs, decision mix donut chart, risk-level histogram (`risk_bands`), top positive SHAP drivers on flagged traffic (`top_drivers`), latest payment ledger with click-to-inspect details, and sign-in audit trail.

### REST API Endpoints

| Method & Route | Auth | Description |
| :--- | :---: | :--- |
| `GET /` | Public | Serves the FraudGuard HTML/CSS/JS Risk Console |
| `GET /health` | Public | Service health, version, and active cost policy |
| `GET /model-info` | Public | Model metadata, test metrics, ablation study, policy table & latency |
| `POST /predict` | Public | Computes live SQLite card & cross-entity history, scores payment, logs audit row, returns SHAP drivers |
| `POST /auth/login` | Public | Exchanges analyst credentials for a signed Bearer access token |
| `GET /auth/me` | Bearer | Returns the currently authenticated analyst profile |
| `GET /auth/events` | Bearer | Recent sign-in audit events |
| `GET /history` | Bearer | Paginated transaction audit log (`limit` bounded `1–500`, filterable by decision/card) |
| `GET /transactions/{tx_id}` | Bearer | Full payload, computed history snapshot, and SHAP drivers for a single log entry |
| `GET /review` | Bearer | Flagged transaction queue sorted by expected exposure, risk score, or recency |
| `POST /review/{tx_id}` | Bearer | Marks a transaction `approved`, `confirmed_fraud`, or `pending` with analyst notes |
| `GET /summary` | Bearer | Aggregated KPIs, decision/review counts, risk-level histogram, and top flagged SHAP drivers |

---

## Project Structure

```text
fraud-detection-system/
├── .github/workflows/ci.yml   # GitHub Actions CI (Ubuntu, Python 3.12, libgomp1, ruff, pytest)
├── Dockerfile                 # Production container image (Python 3.12 + libgomp1 + non-root user)
├── api/
│   ├── auth.py                # PBKDF2 password hashing & HMAC-SHA256 Bearer tokens
│   ├── db.py                  # SQLite WAL persistence, cross-entity lookups, SQL summary & review queries
│   └── main.py                # FastAPI app, lifespan hook, rate limiting, Pydantic validation, static UI
├── config/
│   └── cost_policy.json       # Cost assumptions, V_friction cap, thresholds, and active policy mode
├── frontend/
│   ├── index.html             # Redesigned light-mode console & dialogs
│   ├── styles.css             # Clean, responsive styling
│   └── app.js                 # API client, XSS-safe rendering, donut/bar/ablation tables & inspect modal
├── models/
│   ├── app_lgb.txt            # Native LightGBM booster artifact
│   └── app_artifacts.json     # Feature schema, categorical levels, calibrator, metrics & ablation data
├── src/
│   ├── features.py            # Shared batch & single-event feature engineering (61 v4 features)
│   ├── calibration.py         # Uncalibrated/Platt/Isotonic comparison + Brier/ECE diagnostics
│   ├── decision.py            # Expected-cost math, V_friction budget search & policy evaluation
│   ├── predict.py             # Cached policy + LightGBM + SHAP TreeExplainer scoring engine
│   ├── train.py               # Progressive 6-stage ablation, calibration & constrained policy pipeline
│   └── seed_demo.py           # Optional demo history generator for local SQLite testing
└── tests/
    ├── test_features.py       # Leakage, missing-key isolation & 61-feature batch/single parity tests
    ├── test_decision.py       # Cost arithmetic, V_friction constraint, policy & calibration tests
    ├── test_api.py            # Validation, auth, rate limits, cross-entity DB & live-history E2E tests
    └── test_training_pipeline.py  # End-to-end synthetic ablation & policy selection smoke test
```

---

## Run Locally & Docker

```bash
# 1. Install dependencies (ensure libgomp1 is installed on Linux for LightGBM)
pip install -r requirements.txt

# 2. (Optional) Seed realistic card history into local SQLite
python -m src.seed_demo --reset

# 3. Start the unified FastAPI + Risk Console server
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Or run with Docker:

```bash
docker build -t fraudguard .
docker run --rm -p 8000:8000 fraudguard
```

Open **`http://127.0.0.1:8000/`** in your browser (Swagger docs at **`http://127.0.0.1:8000/docs`**).

* **Local Demo Analyst Credentials:** `analyst` / `analyst123`
* **Configuration Environment Variables:**
  * `FRAUD_ADMIN_USER` / `FRAUD_ADMIN_PASS` — Override the seeded analyst username and password
  * `FRAUD_AUTH_SECRET` — HMAC signing key for Bearer tokens (required when `ENV=production` or `DEPLOYED=1`)
  * `FRAUD_TOKEN_TTL_SECONDS` — Session token lifetime in seconds (default: `28800` / 8 hours)
  * `FRAUD_DB_PATH` — Custom SQLite database path (default: `transactions.db`)
  * `FRAUD_CORS_ORIGINS` — Comma-separated allowed CORS origins (default: localhost)
  * `PREDICT_RATE_LIMIT` / `LOGIN_RATE_LIMIT` — Requests per 60s window per IP (defaults: `30` / `10`)
  * `FRAUD_TRUST_PROXY` — Set `1` only behind a trusted reverse proxy to read `X-Forwarded-For`
  * `FRAUD_ALLOW_CLIENT_TS` — Set `1` to accept client-supplied `TransactionDT` when `DEPLOYED=1`

---

## Retrain & Run Tests

```bash
# Run linter and automated test suite
ruff check api src tests
python -m pytest -v

# Reproduce full training, calibration, cost evaluation & artifact export
# (Requires Kaggle IEEE-CIS train_transaction.csv and train_identity.csv in data/)
python -m src.train
```
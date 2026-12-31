# FraudGuard — Real-Time Card Fraud Detection System

![Fraud Detection CI](https://github.com/adityapsinghxx/fraud-detection-system/actions/workflows/ci.yml/badge.svg)

An end-to-end machine learning fraud detection platform built on the Kaggle **IEEE-CIS Fraud Detection** dataset (`590,540` transactions, `3.50%` fraud rate). It pairs a **Platt-calibrated LightGBM** model and a cost-evaluated **Approve / Verify / Block** decision engine with live **SQLite** card-history velocity tracking, per-transaction **SHAP** explainability, an analyst **Review Queue**, Bearer-token authentication, **Docker** containerization, and automated **GitHub Actions CI**—all served from a single **FastAPI + HTML/CSS/JS** service.

---

## Key Engineering Highlights

* **Zero Training–Serving Feature Skew:** Both batch training (`src/features.py`) and live API inference (`api/main.py` + `api/db.py`) share the exact same feature logic across **23 features**—14 payment/card/device attributes plus 9 rolling velocity & behavioral signals (`is_round_amt`, `card_tx_count`, `tx_count_1h`, `tx_count_24h`, `amt_sum_24h`, `amt_to_card_mean`, `time_since_last_tx`, `card_distinct_devices`, `is_new_device_for_card`). Missing card/address and missing device keys are isolated so `None`/`NaN` values never pool unrelated cards or inflate device counts.
* **Safe Native Model Artifacts:** Model weights are exported in LightGBM's native text format (`models/app_lgb.txt`) alongside plain JSON metadata (`models/app_artifacts.json`), eliminating fragile `joblib` pickles.
* **Leak-Free Chronological Validation:** Transactions are sorted strictly by `TransactionDT` and split into **70% Train** (`413,378`), **7.5% Val-Cal** (`44,290`), **7.5% Val-Eval** (`44,291`), and **15% Test** (`88,581`). Feature experiments and LightGBM tuning use 3-fold expanding-window CV strictly inside Train; calibration and baseline global thresholds are fit on Val-Cal; policy selection runs on Val-Eval; the 15% Test set is evaluated once at the end.
* **Unified Single-Service Console:** FastAPI serves both the REST API and the clean light-mode HTML/CSS/JS console (`frontend/`) on a single port, backed by SQLite in **WAL mode** initialized via FastAPI's `lifespan` hook.
* **Security, Validation & CI:** Strict Pydantic input bounds enforce `422` validation on malformed payloads; analyst routes (`/history`, `/transactions/{id}`, `/review`, `/summary`, `/auth/events`) require HMAC-SHA256 signed Bearer tokens (`pbkdf2_sha256` salted password hashes); rate limiting protects `/predict` and `/auth/login`; `ruff` linting and automated `pytest` tests run on every push via GitHub Actions.

---

## Model, Calibration & Cost-Policy Results

*(Metrics below match the committed `models/app_artifacts.json` and `config/cost_policy.json`.)*

### 1. Feature & Hyperparameter Validation (3-Fold Expanding CV on Train)
Treating card and billing address IDs (`card1`, `card2`, `card3`, `card5`, `addr1`, `addr2`) as regularized categories (`cfg2_strong_cat_reg`, `822` trees) achieved **`0.28235`** 3-fold expanding CV PR-AUC strictly inside the training split.

### 2. Probability Calibration (`val_cal` → `val_eval`)
**Platt scaling** (`coef = 0.8781`, `intercept = 0.0361`) fit on `val_cal` achieved **Brier score `0.027167`**, **Log-loss `0.111718`**, and **ECE `0.002913`** on `val_eval`. In the `0%–30%` risk bands (covering >98% of transactions), predicted probabilities closely match empirical fraud rates (`1.59%` vs `1.72%`, `13.88%` vs `13.52%`, `24.66%` vs `24.22%`), while mid-high bins (`40%–60%`) are slightly optimistic (`+10.6%` to `+16.2%` gap).

### 3. Cost-Based Decision Engine (`config/cost_policy.json`)
Evaluated under illustrative merchant economics (`F = $0.50` verification fee, `s = 15%` 2FA slip-through, `d = 10%` 2FA drop-off, `m = 20%` profit margin, `K = $20.00` false-block annoyance cost):

* **Global Baseline Thresholds (`t_verify = 8.42%`, `t_block = 67.79%`, capped ≤ 12% flagged rate):** `$137,891.70` realized cost on `val_eval` (`$82,579.88` net savings, `9.09%` flagged rate, `24` genuine blocks).
* **Amount-Aware Expected-Cost Rule (`active_policy = "amount_aware"`):** `$120,136.18` realized cost on `val_eval` (`$100,335.40` net savings, `12` genuine blocks, `71.76%` dollar recall), at a higher `21.87%` verification rate. *(Note: `src/train.py` now includes a `<= 12%` flagged-rate guard on future retrains so both policies are compared under the same friction budget.)*

### 4. Final Untouched 15% Test Set Performance (`88,581` Transactions)

| Metric | Value |
| :--- | :---: |
| Test PR-AUC | `0.26346` |
| Test ROC-AUC | `0.81854` |
| Test Brier Score / ECE | `0.029454` / `0.005922` |
| Active Decision Policy | `amount_aware` (baseline fallback: `8.42%` Verify / `67.79%` Block) |
| Net Savings vs. Approve-All | **`$206,278.00`** |
| Dollar-Weighted / Count Fraud Recall | **`70.80%`** / **`66.43%`** |
| Flagged Rate (Verify + Block) | `23.91%` |
| Genuine Payments Blocked | `18` |

---

## Web Console & API Overview

### Risk Console Tabs (`http://127.0.0.1:8000/`)
1. **Check a payment (Public):** One-click scenario presets (*Everyday grocery*, *Big spend on a new phone*, *Unfamiliar card*) or custom checkout input (with card/billing codes tucked cleanly under *Card and billing codes*) displaying the calibrated risk score, Approve/Verify/Block verdict, expected-cost comparison bars, top SHAP drivers, and collapsible live card-history signals.
2. **Review cases (Analyst Auth):** Filterable (`pending`, `approved`, `confirmed_fraud`, `all`) and sortable (`exposure`, `risk`, `recent`) queue with card-group context, optional analyst notes, row-click inspection modal, and pending-count badge.
3. **Dashboard (Analyst Auth):** Held-out model benchmarks (`/model-info`), portfolio KPIs, decision mix donut chart, risk-level histogram (`risk_bands`), top positive SHAP drivers on flagged traffic (`top_drivers`), latest payment ledger with click-to-inspect details, and sign-in audit trail.

### REST API Endpoints

| Method & Route | Auth | Description |
| :--- | :---: | :--- |
| `GET /` | Public | Serves the FraudGuard HTML/CSS/JS Risk Console |
| `GET /health` | Public | Service health, version, and active cost policy |
| `GET /model-info` | Public | Model metadata and held-out test metrics |
| `POST /predict` | Public | Computes live SQLite card history, scores payment, logs audit row, returns SHAP drivers |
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
│   ├── db.py                  # SQLite WAL persistence, card-history parity, SQL summary & review queries
│   └── main.py                # FastAPI app, lifespan hook, rate limiting, Pydantic validation, static UI
├── config/
│   └── cost_policy.json       # Cost assumptions, global cutoffs, and active policy mode
├── frontend/
│   ├── index.html             # Redesigned light-mode console & dialogs
│   ├── styles.css             # Clean, responsive styling
│   └── app.js                 # API client, XSS-safe rendering, donut/bar charts & inspect modal
├── models/
│   ├── app_lgb.txt            # Native LightGBM booster artifact
│   └── app_artifacts.json     # Feature schema, categorical levels, Platt calibrator & metrics
├── src/
│   ├── features.py            # Shared batch & single-event feature engineering (23 features)
│   ├── calibration.py         # Platt & Isotonic calibration + Brier/ECE diagnostics
│   ├── decision.py            # Expected-cost math, threshold search & policy evaluation
│   ├── predict.py             # Cached policy + LightGBM + SHAP TreeExplainer scoring engine
│   ├── train.py               # Reproducible end-to-end training & evaluation pipeline
│   └── seed_demo.py           # Optional demo history generator for local SQLite testing
└── tests/
    ├── test_features.py       # Leakage, missing-key isolation & batch/single parity tests
    ├── test_decision.py       # Cost arithmetic, boundaries, policy & calibration tests
    └── test_api.py            # Validation, auth, rate limits, seed_demo & live-history E2E tests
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
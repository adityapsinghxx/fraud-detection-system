# FraudGuard — Real-Time Card Fraud Detection System

![Fraud Detection CI](https://github.com/adityapsinghxx/fraud-detection-system/actions/workflows/ci.yml/badge.svg)

An end-to-end machine learning fraud detection platform built on the Kaggle **IEEE-CIS Fraud Detection** dataset (`590,540` transactions, `3.50%` fraud rate). It pairs a calibrated **LightGBM** model and a cost-evaluated **Approve / Verify / Block** decision engine with live **SQLite** card-history velocity tracking, per-transaction **SHAP** explainability, an analyst **Review Queue**, Bearer-token authentication, and automated **GitHub Actions CI**—all served from a single **FastAPI + HTML/CSS/JS** service.

---

## Key Engineering Highlights

* **Zero Training–Serving Feature Skew:** Both batch training (`src/features.py`) and live API inference (`api/main.py` + `api/db.py`) compute the exact same 25 features—including rolling 1h/24h transaction velocity, 24h spend sum, spend-to-card-mean ratio, seconds since last transaction, distinct devices seen, and `is_new_device_for_card`. Missing card/address keys are explicitly isolated so `NaN` values never pool unrelated users.
* **Safe Native Model Artifacts:** Model weights are exported in LightGBM's native text format (`models/app_lgb.txt`) alongside plain JSON metadata (`models/app_artifacts.json`), eliminating fragile `joblib` pickles.
* **Leak-Free Chronological Validation:** Transactions are sorted strictly by `TransactionDT` and split into **70% Train** (`413,378`), **7.5% Val-Cal** (`44,290`), **7.5% Val-Eval** (`44,291`), and **15% Test** (`88,581`). Feature experiments and LightGBM tuning use 3-fold expanding-window CV strictly inside Train; calibration and baseline global thresholds are fit on Val-Cal; policy selection runs on Val-Eval; the 15% Test set is evaluated once at the end.
* **Unified Single-Service Console:** FastAPI serves both the REST API and the dark-mode HTML/CSS/JS risk console (`frontend/`) on a single port, backed by SQLite in **WAL mode** initialized via FastAPI's `lifespan` hook.
* **Security, Validation & CI:** Strict Pydantic input bounds enforce `422` validation on malformed payloads; analyst routes (`/history`, `/transactions/{id}`, `/review`, `/summary`) require HMAC-SHA256 signed Bearer tokens (`pbkdf2_sha256` salted password hashes); 12 `pytest` tests run automatically on every push via GitHub Actions.

---

## Model, Calibration & Cost-Policy Results

### 1. Feature & Hyperparameter Validation (3-Fold Expanding CV on Train)
Treating card and billing address IDs (`card1`, `card2`, `card3`, `card5`, `addr1`, `addr2`) as regularized categories with stronger categorical smoothing (`cfg2_strong_cat_reg`) improved 3-fold CV PR-AUC from **`0.30284`** to **`0.30685`** (`± 0.00967`).

### 2. Probability Calibration (Val-Eval)
**Isotonic calibration** was selected on `val_cal` and verified on `val_eval` (Brier score **`0.028043`**, ECE **`0.002731`**). In the `15%–25%` risk band, predicted probability averaged `20.34%` vs. `19.12%` actual fraud (`+1.21%` gap).  
*(Trade-off note: isotonic step functions slightly compressed Val-Eval PR-AUC compared to Platt scaling at `0.23545` and were mildly optimistic in the sparse `60%–80%` tail.)*

### 3. Cost-Based Decision Engine (`config/cost_policy.json`)
Evaluated under illustrative merchant economics (`F = $0.50` verification fee, `s = 15%` 2FA slip-through, `d = 10%` 2FA drop-off, `m = 20%` profit margin, `K = $20.00` false-block annoyance cost):

* **Base Val-Eval Comparison:** Global calibrated cutoffs (`t_verify = 2.96%`, `t_block = 54.58%`) achieved **`$122,458.55`** realized cost vs. **`$122,468.12`** for the amount-aware expected-cost rule—so the simpler **`global_thresholds`** policy was retained as the active policy.
* **Sensitivity Sweep (6 Scenarios):** Across variations in `m`, `K`, and `s`, the **Amount-Aware** rule won **4 of 6** scenarios (saving `$650`–`$2,234` more than global cutoffs) and reduced genuine blocks on the base scenario from `29` to `9`.

### 4. Final Untouched 15% Test Set Performance

| Metric | Value |
| :--- | :---: |
| Test PR-AUC | `0.21005` |
| Test ROC-AUC | `0.82427` |
| Test Brier Score / ECE | `0.030245` / `0.003624` |
| Active Decision Policy | `global_thresholds` (`2.96%` Verify / `54.58%` Block) |
| Net Savings vs. Approve-All | **`$226,380.42`** |
| Dollar-Weighted Fraud Recall | **`65.65%`** |
| Genuine Payments Blocked | `69` (`0.081%`) |

---

## Web Console & API Overview

### Risk Console Tabs (`http://127.0.0.1:8000/`)
1. **Payment Check (Public):** Submit checkout details or one-click demo presets (*Normal Returning Customer*, *New Device High-Value Spike*, *Rapid Burst Attack*) to view calibrated risk, expected cost breakdown, live SQLite card-history snapshot, and top 5 SHAP TreeExplainer drivers.
2. **Review Queue (Analyst Auth):** Inspect flagged (`Verify` / `Block`) transactions ranked by expected dollar exposure (`p × A`), inspect full SHAP breakdowns, and record `Approve Genuine` or `Confirm Fraud` outcomes with analyst notes.
3. **Summary & History (Analyst Auth):** Live volume/savings KPIs, decision distribution bar, most frequent positive SHAP drivers on flagged traffic, active cost policy parameters, and a filterable transaction log.

### REST API Endpoints

| Method & Route | Auth | Description |
| :--- | :---: | :--- |
| `GET /` | Public | Serves the HTML/CSS/JS FraudGuard Risk Console |
| `GET /health` | Public | Service health, model version, calibrator, and active policy |
| `POST /predict` | Public | Computes live SQLite card history, scores payment, logs audit row, returns SHAP drivers |
| `POST /auth/login` | Public | Exchanges analyst credentials for a signed Bearer access token |
| `GET /auth/me` | Bearer | Returns the currently authenticated analyst profile |
| `GET /history` | Bearer | Paginated transaction audit log (`limit` bounded `1–500`, filterable by decision/card) |
| `GET /transactions/{tx_id}` | Bearer | Full payload, computed history snapshot, and SHAP drivers for a single log entry |
| `GET /review` | Bearer | Flagged transaction queue sorted by expected exposure, risk score, or recency |
| `POST /review/{tx_id}` | Bearer | Marks a transaction `approved`, `confirmed_fraud`, or `pending` with audit attribution |
| `GET /summary` | Bearer | Aggregated KPIs, decision rates, review counts, and top flagged SHAP drivers |

---

## Project Structure

```text
fraud-detection-system/
├── .github/workflows/ci.yml   # GitHub Actions CI (Ubuntu, Python 3.12, libgomp1, pytest)
├── api/
│   ├── auth.py                # PBKDF2 password hashing & HMAC-SHA256 Bearer tokens
│   ├── db.py                  # SQLite WAL persistence, card-history lookups, review & KPI queries
│   └── main.py                # FastAPI app, lifespan hook, Pydantic validation, static UI mount
├── config/
│   └── cost_policy.json       # Cost assumptions, global cutoffs, and active policy mode
├── frontend/
│   ├── index.html             # Single-page console layout & modals
│   ├── styles.css             # Responsive dark-mode styling
│   └── app.js                 # API integration, auth session handling, DOM updates & SHAP bars
├── models/
│   ├── app_lgb.txt            # Native LightGBM booster artifact
│   └── app_artifacts.json     # Feature schema, categorical levels, calibrator & metadata
├── src/
│   ├── features.py            # Shared batch & single-event feature engineering (train-serve parity)
│   ├── calibration.py         # Platt & Isotonic calibration + Brier/ECE diagnostics
│   ├── decision.py            # Expected-cost math, threshold search & policy evaluation
│   ├── predict.py             # Reusable scoring + SHAP TreeExplainer inference engine
│   ├── train.py               # Reproducible end-to-end training & evaluation pipeline
│   └── seed_demo.py           # Optional demo history generator for local SQLite testing
├── tests/
│   ├── test_features.py       # Leakage, missing-key isolation & batch/single parity tests
│   ├── test_decision.py       # Cost arithmetic, boundaries, policy & calibration tests
│   └── test_api.py            # Unseen categories, 422 validation, 401 auth & live-history E2E tests
└── requirements.txt           # Bounded runtime & test dependencies
```

---

## Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Seed realistic card history into local SQLite
python -m src.seed_demo --reset

# 3. Start the unified FastAPI + Risk Console server
python -m uvicorn api.main:app --reload
```

Open **`http://127.0.0.1:8000/`** in your browser (interactive Swagger docs are available at **`http://127.0.0.1:8000/docs`**).

* **Local Demo Analyst Credentials:** `analyst` / `analyst123`
* **Configuration Environment Variables:**
  * `FRAUD_ADMIN_USER` / `FRAUD_ADMIN_PASS` — Override the seeded analyst username and password
  * `FRAUD_AUTH_SECRET` — HMAC signing key for Bearer tokens (set a strong secret in production)
  * `FRAUD_TOKEN_TTL_SECONDS` — Session token lifetime in seconds (default: `28800` / 8 hours)
  * `FRAUD_DB_PATH` — Custom SQLite database path (default: `transactions.db`)

---

## Retrain & Run Tests

```bash
# Run the full automated test suite (12 tests)
python -m pytest -v

# Reproduce full Stage 2 training, calibration, cost evaluation & artifact export
# (Requires Kaggle IEEE-CIS train_transaction.csv and train_identity.csv in data/)
python -m src.train
```
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from api.auth import (
    authenticate_user,
    create_access_token,
    ensure_default_analyst,
    require_analyst,
)
from api.db import (
    fetch_history,
    fetch_past_card_transactions,
    fetch_review_queue,
    fetch_summary_stats,
    fetch_transaction_by_id,
    init_db,
    insert_transaction,
    update_review_decision,
)
from src.features import make_card_group
from src.predict import (
    CALIBRATOR,
    COST_POLICY,
    MODEL_VERSION,
    predict_from_raw_transaction,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    ensure_default_analyst()
    yield


app = FastAPI(
    title="Real-Time Card Fraud Detection API",
    version=MODEL_VERSION,
    lifespan=lifespan,
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


class LoginInput(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class CheckoutTransactionInput(BaseModel):
    TransactionAmt: float = Field(250.0, gt=0.0, le=1_000_000.0)
    TransactionDT: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Unix timestamp in seconds; defaults to current UTC time if omitted.",
    )
    ProductCD: Optional[Literal["W", "H", "C", "S", "R"]] = "W"
    card1: Optional[float] = Field(13926.0, ge=0.0, le=100_000.0)
    card2: Optional[float] = Field(321.0, ge=0.0, le=10_000.0)
    card3: Optional[float] = Field(150.0, ge=0.0, le=10_000.0)
    card4: Optional[str] = Field("visa", max_length=32)
    card5: Optional[float] = Field(226.0, ge=0.0, le=10_000.0)
    card6: Optional[str] = Field("credit", max_length=32)
    addr1: Optional[float] = Field(315.0, ge=0.0, le=10_000.0)
    addr2: Optional[float] = Field(87.0, ge=0.0, le=10_000.0)
    P_emaildomain: Optional[str] = Field("gmail.com", max_length=128)
    R_emaildomain: Optional[str] = Field(None, max_length=128)
    DeviceType: Optional[str] = Field("desktop", max_length=32)
    DeviceInfo: Optional[str] = Field("Windows", max_length=128)

    @field_validator(
        "card4",
        "card6",
        "P_emaildomain",
        "R_emaildomain",
        "DeviceType",
        "DeviceInfo",
        mode="before",
    )
    @classmethod
    def _clean_optional_str(cls, val: object) -> object:
        if val is None:
            return None
        if isinstance(val, str):
            stripped = val.strip()
            return stripped if stripped else None
        return val


class ReviewUpdateInput(BaseModel):
    review_status: Literal["approved", "confirmed_fraud", "pending"]
    review_notes: Optional[str] = Field(default=None, max_length=500)


@app.get("/", include_in_schema=False)
def root():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {
        "service": "Real-Time Card Fraud Detection API",
        "version": MODEL_VERSION,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "calibrator_method": CALIBRATOR.get("method", "none"),
        "policy_mode": COST_POLICY.get("active_policy", "global_thresholds"),
        "baseline_thresholds": COST_POLICY.get("baseline_thresholds", {}),
    }


@app.post("/auth/login")
def login(creds: LoginInput):
    user = authenticate_user(creds.username, creds.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )
    token = create_access_token(user["username"], user["role"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "username": user["username"],
        "role": user["role"],
    }


@app.get("/auth/me")
def auth_me(analyst: dict = Depends(require_analyst)):
    return analyst


@app.post("/predict")
def predict(tx: CheckoutTransactionInput):
    raw_tx = tx.model_dump()
    if raw_tx["TransactionDT"] is None:
        raw_tx["TransactionDT"] = float(int(time.time()))

    card_group = make_card_group(raw_tx.get("card1"), raw_tx.get("card2"), raw_tx.get("addr1"))
    past_txs = fetch_past_card_transactions(card_group, raw_tx["TransactionDT"])

    result = predict_from_raw_transaction(raw_tx, past_txs)
    log_id, review_status = insert_transaction(raw_tx, result)

    return {
        "log_id": log_id,
        "review_status": review_status,
        "tx_timestamp": raw_tx["TransactionDT"],
        "history_matches_used": len(past_txs),
        **result,
    }


@app.get("/history")
def history(
    limit: int = Query(default=20, ge=1, le=500),
    decision: Optional[Literal["Approve", "Verify", "Block"]] = None,
    card_group: Optional[str] = Query(default=None, max_length=64),
    _analyst: dict = Depends(require_analyst),
):
    items = fetch_history(limit=limit, decision=decision, card_group=card_group)
    return {"count": len(items), "items": items}


@app.get("/transactions/{tx_id}")
def get_transaction(tx_id: int, _analyst: dict = Depends(require_analyst)):
    record = fetch_transaction_by_id(tx_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found.")
    return record


@app.get("/review")
def get_review_queue(
    status: Literal["pending", "approved", "confirmed_fraud", "all"] = "pending",
    sort_by: Literal["exposure", "risk", "recent"] = "exposure",
    limit: int = Query(default=50, ge=1, le=500),
    _analyst: dict = Depends(require_analyst),
):
    items = fetch_review_queue(status=status, sort_by=sort_by, limit=limit)
    return {"count": len(items), "status_filter": status, "sort_by": sort_by, "items": items}


@app.post("/review/{tx_id}")
def review_transaction(
    tx_id: int,
    update: ReviewUpdateInput,
    analyst: dict = Depends(require_analyst),
):
    updated = update_review_decision(
        tx_id=tx_id,
        review_status=update.review_status,
        reviewed_by=analyst["username"],
        review_notes=update.review_notes.strip() if update.review_notes else None,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found.")
    return updated


@app.get("/summary")
def summary(_analyst: dict = Depends(require_analyst)):
    stats = fetch_summary_stats()
    return {
        **stats,
        "model_version": MODEL_VERSION,
        "calibrator_method": CALIBRATOR.get("method", "none"),
        "policy_mode": COST_POLICY.get("active_policy", "global_thresholds"),
        "cost_assumptions": {
            k: COST_POLICY[k] for k in ("F", "s", "d", "m", "K") if k in COST_POLICY
        },
        "baseline_thresholds": COST_POLICY.get("baseline_thresholds", {}),
    }
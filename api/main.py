from __future__ import annotations

import os
import sys
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from api.auth import (  # noqa: E402
    create_access_token,
    get_admin_credentials,
    get_auth_secret,
    hash_password,
    is_deployed,
    require_analyst,
    verify_password,
)
from api.db import (  # noqa: E402
    compute_live_history_features,
    get_connection,
    get_summary_stats,
    get_transaction,
    init_db,
    insert_transaction_log,
    list_history,
    list_login_events,
    list_review_queue,
    record_login_event,
    update_review_status,
)
from src.predict import get_cached_policy, get_model_info, predict_transaction  # noqa: E402

FRONTEND_DIR = BASE_DIR / "frontend"
RATE_LIMIT_REQUESTS = int(os.getenv("PREDICT_RATE_LIMIT", "30"))
LOGIN_RATE_LIMIT_REQUESTS = int(os.getenv("LOGIN_RATE_LIMIT", "10"))
RATE_LIMIT_WINDOW_S = 60
_predict_hits: dict[str, deque[float]] = defaultdict(deque)
_login_hits: dict[str, deque[float]] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    if os.getenv("FRAUD_TRUST_PROXY", "").strip().lower() in {"1", "true", "yes"}:
        forwarded = request.headers.get("x-forwarded-for", "").strip()
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_rate_limit(bucket: dict[str, deque[float]], key: str, limit: int) -> None:
    now = time.monotonic()
    # Prune stale keys periodically to keep memory bounded
    if len(bucket) > 1000:
        stale = [k for k, q in bucket.items() if not q or (now - q[-1]) > RATE_LIMIT_WINDOW_S]
        for k in stale:
            bucket.pop(k, None)

    hits = bucket[key]
    while hits and (now - hits[0]) > RATE_LIMIT_WINDOW_S:
        hits.popleft()
    if len(hits) >= limit:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded.",
            headers={"Retry-After": str(RATE_LIMIT_WINDOW_S)},
        )
    hits.append(now)


def enforce_predict_rate_limit(request: Request) -> None:
    _check_rate_limit(_predict_hits, _client_ip(request), RATE_LIMIT_REQUESTS)


def enforce_login_rate_limit(request: Request) -> None:
    _check_rate_limit(_login_hits, _client_ip(request), LOGIN_RATE_LIMIT_REQUESTS)


def _seed_admin_user() -> None:
    username, password = get_admin_credentials()
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with get_connection() as conn:
        exists = conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone()
        if not exists:
            conn.execute(
                "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, 'analyst', ?)",
                (username, hash_password(password), now),
            )
            conn.commit()


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_auth_secret()  # Fail fast if deployed without secret
    init_db()
    _seed_admin_user()
    yield


def _cors_origins() -> list[str]:
    raw = os.getenv("FRAUD_CORS_ORIGINS", "").strip()
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return ["http://127.0.0.1:8000", "http://localhost:8000"]


app = FastAPI(title="FraudGuard API", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class LoginInput(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class TransactionInput(BaseModel):
    TransactionDT: float | None = Field(default=None, ge=0)
    TransactionAmt: float = Field(gt=0, le=1_000_000)
    ProductCD: Literal["W", "H", "C", "S", "R"] | None = "W"
    card1: float | None = 13926.0
    card2: float | None = 321.0
    card3: float | None = 150.0
    card4: str | None = "visa"
    card5: float | None = 226.0
    card6: str | None = "credit"
    addr1: float | None = 315.0
    addr2: float | None = 87.0
    P_emaildomain: str | None = "gmail.com"
    R_emaildomain: str | None = None
    DeviceType: str | None = "desktop"
    DeviceInfo: str | None = "Windows"
    dist1: float | None = Field(default=None, ge=0)
    M1: str | None = None
    M2: str | None = None
    M3: str | None = None
    M4: str | None = None
    M5: str | None = None
    M6: str | None = None
    M7: str | None = None
    M8: str | None = None
    M9: str | None = None


class ReviewUpdateInput(BaseModel):
    review_status: Literal["pending", "approved", "confirmed_fraud"]
    review_notes: str | None = Field(default=None, max_length=500)


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"status": "ok", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "2.0.0",
        "policy": get_cached_policy(),
    }


@app.get("/model-info")
def model_info():
    return get_model_info()


@app.post("/auth/login", dependencies=[Depends(enforce_login_rate_limit)])
def login(creds: LoginInput, request: Request):
    ip = _client_ip(request)
    ua = request.headers.get("user-agent", "")[:256]
    username = creds.username.strip()

    with get_connection() as conn:
        row = conn.execute(
            "SELECT username, password_hash, role FROM users WHERE username = ?",
            (username,),
        ).fetchone()

    if not row or not verify_password(creds.password, row["password_hash"]):
        record_login_event(username=username, success=False, client_ip=ip, user_agent=ua)
        raise HTTPException(status_code=401, detail="Invalid credentials.")

    record_login_event(username=username, success=True, client_ip=ip, user_agent=ua)
    token = create_access_token(username)
    return {"access_token": token, "token_type": "bearer", "username": username, "role": row["role"]}


@app.get("/auth/me")
def auth_me(analyst: str = Depends(require_analyst)):
    return {"username": analyst, "role": "analyst"}


@app.get("/auth/events")
def auth_events(limit: int = Query(default=50, ge=1, le=500), _: str = Depends(require_analyst)):
    items = list_login_events(limit=limit)
    return {"count": len(items), "items": items}


@app.post("/predict", dependencies=[Depends(enforce_predict_rate_limit)])
def predict(tx: TransactionInput):
    payload = tx.model_dump()
    allow_client_ts = not is_deployed() or os.getenv("FRAUD_ALLOW_CLIENT_TS", "").strip().lower() in {"1", "true", "yes"}
    if allow_client_ts and payload.get("TransactionDT") is not None:
        event_ts = float(payload["TransactionDT"])
    else:
        event_ts = time.time()
    payload["TransactionDT"] = event_ts

    card_group, matches_used, hist_feats = compute_live_history_features(payload, event_ts)
    is_round = int(float(payload["TransactionAmt"]).is_integer())

    model_input: dict[str, Any] = {
        **payload,
        "is_round_amt": is_round,
        **hist_feats,
    }
    result = predict_transaction(model_input)
    computed = {"is_round_amt": is_round, **{k: v for k, v in hist_feats.items() if k != "is_round_amt"}}
    log_id = insert_transaction_log(
        event_ts=event_ts,
        card_group=card_group,
        payload=payload,
        computed_features=computed,
        result=result,
    )
    return {
        "log_id": log_id,
        "card_group": card_group,
        "history_matches_used": matches_used,
        "computed_features": computed,
        **result,
    }


@app.get("/history")
def history(
    limit: int = Query(default=25, ge=1, le=500),
    decision: str | None = None,
    card_group: str | None = None,
    _: str = Depends(require_analyst),
):
    items = list_history(limit=limit, decision=decision, card_group=card_group)
    return {"count": len(items), "items": items}


@app.get("/transactions/{tx_id}")
def transaction_detail(tx_id: int, _: str = Depends(require_analyst)):
    item = get_transaction(tx_id)
    if not item:
        raise HTTPException(status_code=404, detail="Transaction not found.")
    return item


@app.get("/review")
def review_queue(
    status: Literal["pending", "approved", "confirmed_fraud", "all"] = "pending",
    sort_by: Literal["exposure", "risk", "recent"] = "exposure",
    limit: int = Query(default=50, ge=1, le=500),
    _: str = Depends(require_analyst),
):
    items = list_review_queue(status=status, sort_by=sort_by, limit=limit)
    return {"count": len(items), "items": items}


@app.post("/review/{tx_id}")
def review_update(
    tx_id: int,
    body: ReviewUpdateInput,
    analyst: str = Depends(require_analyst),
):
    updated = update_review_status(
        tx_id=tx_id,
        review_status=body.review_status,
        reviewed_by=analyst,
        review_notes=body.review_notes,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Transaction not found.")
    return updated


@app.get("/summary")
def summary(_: str = Depends(require_analyst)):
    return get_summary_stats()
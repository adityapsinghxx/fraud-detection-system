from __future__ import annotations

import sys
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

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
    require_analyst,
    verify_password,
)
from api.db import (  # noqa: E402
    compute_live_history_features,
    get_connection,
    get_transaction,
    init_db,
    insert_transaction_log,
    list_history,
    list_login_events,
    list_review_queue,
    record_login_event,
    update_review_status,
)
from src.predict import predict_transaction  # noqa: E402

FRONTEND_DIR = BASE_DIR / "frontend"
RATE_LIMIT_REQUESTS = int(sys.modules["os"].getenv("PREDICT_RATE_LIMIT", "30")) if "os" in sys.modules else 30
RATE_LIMIT_WINDOW_S = 60
_rate_hits: dict[str, deque[float]] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def enforce_predict_rate_limit(request: Request) -> None:
    ip = _client_ip(request)
    now = time.monotonic()
    hits = _rate_hits[ip]
    while hits and (now - hits[0]) > RATE_LIMIT_WINDOW_S:
        hits.popleft()
    if len(hits) >= RATE_LIMIT_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded.",
            headers={"Retry-After": str(RATE_LIMIT_WINDOW_S)},
        )
    hits.append(now)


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
    get_auth_secret()  # Fail fast if deployed
    init_db()
    _seed_admin_user()
    yield


app = FastAPI(title="FraudGuard API", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class LoginInput(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class TransactionInput(BaseModel):
    TransactionDT: Optional[float] = None
    TransactionAmt: float = Field(gt=0, le=1_000_000)
    ProductCD: Optional[Literal["W", "H", "C", "S", "R"]] = "W"
    card1: Optional[float] = 13926.0
    card2: Optional[float] = 321.0
    card3: Optional[float] = 150.0
    card4: Optional[str] = "visa"
    card5: Optional[float] = 226.0
    card6: Optional[str] = "credit"
    addr1: Optional[float] = 315.0
    addr2: Optional[float] = 87.0
    P_emaildomain: Optional[str] = "gmail.com"
    R_emaildomain: Optional[str] = None
    DeviceType: Optional[str] = "desktop"
    DeviceInfo: Optional[str] = "Windows"


class ReviewUpdateInput(BaseModel):
    review_status: Literal["pending", "approved", "confirmed_fraud"]
    review_notes: Optional[str] = Field(default=None, max_length=500)


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"status": "ok", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0.0"}


@app.post("/auth/login")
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
    event_ts = float(payload["TransactionDT"]) if payload.get("TransactionDT") is not None else time.time()
    payload["TransactionDT"] = event_ts

    card_group, matches_used, hist_feats = compute_live_history_features(payload, event_ts)
    hour = int(time.gmtime(event_ts).tm_hour)
    dow = int(time.gmtime(event_ts).tm_wday)
    is_round = int(float(payload["TransactionAmt"]).is_integer())

    model_input: dict[str, Any] = {
        **payload,
        "tx_hour": hour,
        "tx_dayofweek": dow,
        "is_round_amt": is_round,
        **hist_feats,
    }
    result = predict_transaction(model_input)
    log_id = insert_transaction_log(
        event_ts=event_ts,
        card_group=card_group,
        payload=payload,
        computed_features={"is_round_amt": is_round, **hist_feats},
        result=result,
    )
    return {
        "log_id": log_id,
        "card_group": card_group,
        "history_matches_used": matches_used,
        "computed_features": {"is_round_amt": is_round, **hist_feats},
        **result,
    }


@app.get("/history")
def history(
    limit: int = Query(default=25, ge=1, le=500),
    decision: Optional[str] = None,
    card_group: Optional[str] = None,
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
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT transaction_amt, risk_score, expected_dollar_exposure, decision, review_status FROM transactions"
        ).fetchall()

    total = len(rows)
    counts = {"Approve": 0, "Verify": 0, "Block": 0}
    reviews = {"pending": 0, "approved": 0, "confirmed_fraud": 0}
    volume = exposure = risk_sum = 0.0

    for r in rows:
        amt = float(r["transaction_amt"])
        volume += amt
        exposure += float(r["expected_dollar_exposure"])
        risk_sum += float(r["risk_score"])
        if r["decision"] in counts:
            counts[r["decision"]] += 1
        if r["review_status"] in reviews:
            reviews[r["review_status"]] += 1

    return {
        "total_transactions": total,
        "total_volume_usd": round(volume, 2),
        "total_expected_exposure_usd": round(exposure, 2),
        "avg_risk_score": round(risk_sum / total, 4) if total else 0.0,
        "decision_counts": counts,
        "review_counts": reviews,
    }
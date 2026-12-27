import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

# Ensure the repo root is on Python's path so "from src.predict ..." always works
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.predict import predict_transaction

DB_PATH = BASE_DIR / "transactions.db"

app = FastAPI(title="Fraud Detection API", version="1.0.0")


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transaction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                transaction_amt REAL,
                product_cd TEXT,
                card4 TEXT,
                risk_score REAL NOT NULL,
                decision TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                reasons_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_prediction(tx_data: dict, result: dict) -> int:
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO transaction_logs (
                created_at, transaction_amt, product_cd, card4,
                risk_score, decision, payload_json, reasons_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                tx_data.get("TransactionAmt"),
                tx_data.get("ProductCD"),
                tx_data.get("card4"),
                result["risk_score"],
                result["decision"],
                json.dumps(tx_data),
                json.dumps(result["top_reasons"]),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


init_db()


class TransactionInput(BaseModel):
    TransactionAmt: float = 250.0
    ProductCD: Optional[str] = "W"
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
    tx_hour: int = 2
    tx_dayofweek: int = 6
    card_tx_count: int = 3
    amt_to_card_mean: float = 4.5
    time_since_last_tx: float = 45.0


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(tx: TransactionInput):
    tx_data = tx.model_dump()
    result = predict_transaction(tx_data)
    log_id = log_prediction(tx_data, result)
    return {"log_id": log_id, **result}


@app.get("/history")
def history(limit: int = 20):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, created_at, transaction_amt, product_cd, card4, risk_score, decision
            FROM transaction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return {"count": len(rows), "items": [dict(r) for r in rows]}
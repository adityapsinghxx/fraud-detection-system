from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "transactions.db"


def get_db_path(db_path: Optional[Path] = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("FRAUD_DB_PATH", "").strip()
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'analyst',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                event_ts REAL NOT NULL,
                card_group TEXT,
                device_key TEXT,
                transaction_amt REAL NOT NULL,
                risk_score REAL NOT NULL,
                expected_dollar_exposure REAL NOT NULL,
                decision TEXT NOT NULL,
                decision_reason TEXT NOT NULL,
                review_status TEXT NOT NULL DEFAULT 'pending',
                reviewed_by TEXT,
                review_notes TEXT,
                reviewed_at TEXT,
                payload_json TEXT NOT NULL,
                computed_features_json TEXT NOT NULL,
                reasons_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tx_card_ts ON transactions(card_group, event_ts)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tx_decision ON transactions(decision, id DESC)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS login_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                username TEXT NOT NULL,
                success INTEGER NOT NULL,
                client_ip TEXT,
                user_agent TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_login_events_ts ON login_events(created_at DESC)"
        )
        conn.commit()


def build_card_group(payload: dict[str, Any]) -> Optional[str]:
    c1 = payload.get("card1")
    c2 = payload.get("card2")
    a1 = payload.get("addr1")
    if c1 is None or c2 is None or a1 is None:
        return None  # Isolate missing keys
    return f"{int(c1)}_{int(c2)}_{int(a1)}"


def build_device_key(payload: dict[str, Any]) -> str:
    dtype = str(payload.get("DeviceType") or "").strip().lower()
    dinfo = str(payload.get("DeviceInfo") or "").strip().lower()
    return f"{dtype}|{dinfo}" if (dtype or dinfo) else "unknown"


def compute_live_history_features(
    payload: dict[str, Any],
    event_ts: float,
    db_path: Optional[Path] = None,
) -> tuple[Optional[str], int, dict[str, Any]]:
    card_group = build_card_group(payload)
    device_key = build_device_key(payload)
    amt = float(payload.get("TransactionAmt", 0.0))

    defaults = {
        "card_tx_count": 0,
        "tx_count_1h": 0,
        "tx_count_24h": 0,
        "amt_sum_24h": 0.0,
        "amt_to_card_mean": 1.0,
        "time_since_last_tx": -1.0,
        "card_distinct_devices": 0,
        "is_new_device_for_card": 0,
    }
    if not card_group:
        return None, 0, defaults

    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT event_ts, transaction_amt, device_key
            FROM transactions
            WHERE card_group = ? AND event_ts <= ?
            ORDER BY event_ts ASC
            """,
            (card_group, event_ts),
        ).fetchall()

    count = len(rows)
    if count == 0:
        return card_group, 0, defaults

    amounts = [float(r["transaction_amt"]) for r in rows]
    devices = {str(r["device_key"] or "unknown") for r in rows}
    last_ts = float(rows[-1]["event_ts"])
    mean_amt = sum(amounts) / count

    feats = {
        "card_tx_count": count,
        "tx_count_1h": sum(1 for r in rows if (event_ts - float(r["event_ts"])) <= 3600.0),
        "tx_count_24h": sum(1 for r in rows if (event_ts - float(r["event_ts"])) <= 86400.0),
        "amt_sum_24h": round(
            sum(float(r["transaction_amt"]) for r in rows if (event_ts - float(r["event_ts"])) <= 86400.0),
            2,
        ),
        "amt_to_card_mean": round(amt / mean_amt, 4) if mean_amt > 0 else 1.0,
        "time_since_last_tx": max(0.0, event_ts - last_ts),
        "card_distinct_devices": len(devices),
        "is_new_device_for_card": 1 if device_key not in devices else 0,
    }
    return card_group, count, feats


def insert_transaction_log(
    *,
    event_ts: float,
    card_group: Optional[str],
    payload: dict[str, Any],
    computed_features: dict[str, Any],
    result: dict[str, Any],
    db_path: Optional[Path] = None,
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    decision = str(result["decision"])
    review_status = "pending" if decision in {"Verify", "Block"} else "not_required"
    exposure = float(payload.get("TransactionAmt", 0.0)) * float(result["risk_score"])

    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO transactions (
                created_at, event_ts, card_group, device_key, transaction_amt,
                risk_score, expected_dollar_exposure, decision, decision_reason,
                review_status, payload_json, computed_features_json, reasons_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                event_ts,
                card_group,
                build_device_key(payload),
                float(payload.get("TransactionAmt", 0.0)),
                float(result["risk_score"]),
                exposure,
                decision,
                str(result.get("decision_reason", "")),
                review_status,
                json.dumps(payload),
                json.dumps(computed_features),
                json.dumps(result.get("top_reasons", [])),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["payload"] = json.loads(item.pop("payload_json") or "{}")
    item["computed_features"] = json.loads(item.pop("computed_features_json") or "{}")
    item["top_reasons"] = json.loads(item.pop("reasons_json") or "[]")
    return item


def get_transaction(tx_id: int, db_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM transactions WHERE id = ?", (tx_id,)).fetchone()
    return _row_to_dict(row) if row else None


def list_history(
    limit: int = 50,
    decision: Optional[str] = None,
    card_group: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if decision:
        clauses.append("decision = ?")
        params.append(decision)
    if card_group:
        clauses.append("card_group = ?")
        params.append(card_group)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM transactions {where} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def list_review_queue(
    status: str = "pending",
    sort_by: str = "exposure",
    limit: int = 50,
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    order_map = {
        "exposure": "expected_dollar_exposure DESC, id DESC",
        "risk": "risk_score DESC, id DESC",
        "recent": "id DESC",
    }
    order_sql = order_map.get(sort_by, order_map["exposure"])
    clauses = ["decision IN ('Verify', 'Block')"]
    params: list[Any] = []
    if status != "all":
        clauses.append("review_status = ?")
        params.append(status)
    params.append(limit)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM transactions WHERE {' AND '.join(clauses)} ORDER BY {order_sql} LIMIT ?",
            params,
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def update_review_status(
    tx_id: int,
    review_status: str,
    reviewed_by: str,
    review_notes: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Optional[dict[str, Any]]:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE transactions
            SET review_status = ?, reviewed_by = ?, review_notes = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (review_status, reviewed_by, review_notes, now, tx_id),
        )
        conn.commit()
        if cur.rowcount == 0:
            return None
    return get_transaction(tx_id, db_path=db_path)


def record_login_event(
    *,
    username: str,
    success: bool,
    client_ip: Optional[str],
    user_agent: Optional[str],
    db_path: Optional[Path] = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO login_events (created_at, username, success, client_ip, user_agent)
            VALUES (?, ?, ?, ?, ?)
            """,
            (now, username, 1 if success else 0, client_ip, user_agent),
        )
        conn.commit()


def list_login_events(limit: int = 50, db_path: Optional[Path] = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, username, success, client_ip, user_agent
            FROM login_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
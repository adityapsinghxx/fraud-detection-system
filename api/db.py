from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.features import (
    compute_single_tx_features,
    make_card_group,
    make_card_id_key,
    make_device_addr_key,
    make_device_signature,
    make_email_addr_key,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "transactions.db"


def get_db_path(db_path: Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("FRAUD_DB_PATH", "").strip()
    return Path(env_path) if env_path else DEFAULT_DB_PATH


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000;")
    try:
        yield conn
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, col_type: str) -> None:
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")


def init_db(db_path: Path | None = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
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
                card_id_key TEXT,
                device_key TEXT,
                device_addr_key TEXT,
                email_addr_key TEXT,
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
        # Non-destructive migration for existing SQLite files
        _ensure_column(conn, "transactions", "card_id_key", "TEXT")
        _ensure_column(conn, "transactions", "device_addr_key", "TEXT")
        _ensure_column(conn, "transactions", "email_addr_key", "TEXT")

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tx_card_ts ON transactions(card_group, event_ts)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tx_card_id_ts ON transactions(card_id_key, event_ts)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tx_dev_addr_ts ON transactions(device_addr_key, event_ts)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tx_em_addr_ts ON transactions(email_addr_key, event_ts)"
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


def build_card_group(payload: dict[str, Any]) -> str | None:
    return make_card_group(payload.get("card1"), payload.get("card2"), payload.get("addr1"))


def build_device_key(payload: dict[str, Any]) -> str | None:
    return make_device_signature(payload.get("DeviceType"), payload.get("DeviceInfo"))


def compute_live_history_features(
    payload: dict[str, Any],
    event_ts: float,
    db_path: Path | None = None,
) -> tuple[str | None, int, dict[str, Any]]:
    card_group = build_card_group(payload)
    card_id_key = make_card_id_key(payload.get("card1"), payload.get("card2"))
    dev_sig = build_device_key(payload)
    device_addr_key = make_device_addr_key(dev_sig, payload.get("addr1"))
    email_addr_key = make_email_addr_key(payload.get("P_emaildomain"), payload.get("addr1"))

    tx_for_features = {**payload, "TransactionDT": event_ts}

    clauses: list[str] = []
    params: list[Any] = []
    if card_group:
        clauses.append("card_group = ?")
        params.append(card_group)
    if card_id_key:
        clauses.append("card_id_key = ?")
        params.append(card_id_key)
    if device_addr_key:
        clauses.append("(device_addr_key = ? AND event_ts >= ?)")
        params.extend([device_addr_key, event_ts - 86400.0])
    if email_addr_key:
        clauses.append("(email_addr_key = ? AND event_ts >= ?)")
        params.extend([email_addr_key, event_ts - 86400.0])

    if not clauses:
        feats = compute_single_tx_features(tx_for_features, [])
        feats.pop("card_group", None)
        return None, 0, feats

    where_entities = " OR ".join(clauses)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT event_ts, transaction_amt, card_group, card_id_key,
                   device_key, device_addr_key, email_addr_key, payload_json
            FROM transactions
            WHERE ({where_entities}) AND event_ts <= ?
            ORDER BY event_ts ASC, id ASC
            """,
            [*params, event_ts],
        ).fetchall()

    past_events: list[dict[str, Any]] = []
    primary_matches = 0
    for r in rows:
        p_json = json.loads(r["payload_json"] or "{}")
        if card_group and r["card_group"] == card_group:
            primary_matches += 1
        past_events.append(
            {
                "TransactionDT": float(r["event_ts"]),
                "TransactionAmt": float(r["transaction_amt"]),
                "card_group": r["card_group"],
                "card_id_key": r["card_id_key"],
                "_device_sig": r["device_key"],
                "device_addr_key": r["device_addr_key"],
                "email_addr_key": r["email_addr_key"],
                "ProductCD": p_json.get("ProductCD"),
                "P_emaildomain": p_json.get("P_emaildomain"),
                "addr1": p_json.get("addr1"),
            }
        )

    feats = compute_single_tx_features(tx_for_features, past_events)
    feats.pop("card_group", None)
    return card_group, primary_matches, feats


def insert_transaction_log(
    *,
    event_ts: float,
    card_group: str | None,
    payload: dict[str, Any],
    computed_features: dict[str, Any],
    result: dict[str, Any],
    db_path: Path | None = None,
) -> int:
    now = datetime.now(UTC).isoformat()
    decision = str(result["decision"])
    review_status = "pending" if decision in {"Verify", "Block"} else "not_required"
    exposure = float(payload.get("TransactionAmt", 0.0)) * float(result["risk_score"])

    card_id_key = make_card_id_key(payload.get("card1"), payload.get("card2"))
    dev_sig = build_device_key(payload)
    device_addr_key = make_device_addr_key(dev_sig, payload.get("addr1"))
    email_addr_key = make_email_addr_key(payload.get("P_emaildomain"), payload.get("addr1"))

    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO transactions (
                created_at, event_ts, card_group, card_id_key, device_key,
                device_addr_key, email_addr_key, transaction_amt,
                risk_score, expected_dollar_exposure, decision, decision_reason,
                review_status, payload_json, computed_features_json, reasons_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                event_ts,
                card_group,
                card_id_key,
                dev_sig,
                device_addr_key,
                email_addr_key,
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


def get_transaction(tx_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM transactions WHERE id = ?", (tx_id,)).fetchone()
    return _row_to_dict(row) if row else None


def list_history(
    limit: int = 50,
    decision: str | None = None,
    card_group: str | None = None,
    db_path: Path | None = None,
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
    db_path: Path | None = None,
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
    review_notes: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    now = datetime.now(UTC).isoformat()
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


def get_summary_stats(db_path: Path | None = None) -> dict[str, Any]:
    with get_connection(db_path) as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_transactions,
                COALESCE(SUM(transaction_amt), 0.0) AS total_volume_usd,
                COALESCE(SUM(expected_dollar_exposure), 0.0) AS total_expected_exposure_usd,
                COALESCE(AVG(risk_score), 0.0) AS avg_risk_score,
                COALESCE(SUM(CASE WHEN decision = 'Approve' THEN 1 ELSE 0 END), 0) AS dec_approve,
                COALESCE(SUM(CASE WHEN decision = 'Verify' THEN 1 ELSE 0 END), 0) AS dec_verify,
                COALESCE(SUM(CASE WHEN decision = 'Block' THEN 1 ELSE 0 END), 0) AS dec_block,
                COALESCE(SUM(CASE WHEN review_status = 'pending' THEN 1 ELSE 0 END), 0) AS rev_pending,
                COALESCE(SUM(CASE WHEN review_status = 'approved' THEN 1 ELSE 0 END), 0) AS rev_approved,
                COALESCE(SUM(CASE WHEN review_status = 'confirmed_fraud' THEN 1 ELSE 0 END), 0) AS rev_confirmed_fraud,
                COALESCE(SUM(CASE WHEN risk_score < 0.05 THEN 1 ELSE 0 END), 0) AS band_lt5,
                COALESCE(SUM(CASE WHEN risk_score >= 0.05 AND risk_score < 0.15 THEN 1 ELSE 0 END), 0) AS band_5_15,
                COALESCE(SUM(CASE WHEN risk_score >= 0.15 AND risk_score < 0.30 THEN 1 ELSE 0 END), 0) AS band_15_30,
                COALESCE(SUM(CASE WHEN risk_score >= 0.30 AND risk_score < 0.60 THEN 1 ELSE 0 END), 0) AS band_30_60,
                COALESCE(SUM(CASE WHEN risk_score >= 0.60 THEN 1 ELSE 0 END), 0) AS band_60_plus
            FROM transactions
            """
        ).fetchone()
        flagged_rows = conn.execute(
            """
            SELECT reasons_json
            FROM transactions
            WHERE decision IN ('Verify', 'Block')
            ORDER BY id DESC
            LIMIT 500
            """
        ).fetchall()

    driver_counts: Counter[str] = Counter()
    for row in flagged_rows:
        reasons = json.loads(row["reasons_json"] or "[]")
        for r in reasons:
            if float(r.get("shap_value", 0.0)) > 0:
                feat = str(r.get("feature", "")).strip()
                if feat:
                    driver_counts[feat] += 1

    top_drivers = [[feat, float(cnt)] for feat, cnt in driver_counts.most_common(6)]

    return {
        "total_transactions": int(agg["total_transactions"]),
        "total_volume_usd": round(float(agg["total_volume_usd"]), 2),
        "total_expected_exposure_usd": round(float(agg["total_expected_exposure_usd"]), 2),
        "avg_risk_score": round(float(agg["avg_risk_score"]), 4),
        "decision_counts": {
            "Approve": int(agg["dec_approve"]),
            "Verify": int(agg["dec_verify"]),
            "Block": int(agg["dec_block"]),
        },
        "review_counts": {
            "pending": int(agg["rev_pending"]),
            "approved": int(agg["rev_approved"]),
            "confirmed_fraud": int(agg["rev_confirmed_fraud"]),
        },
        "risk_bands": [
            int(agg["band_lt5"]),
            int(agg["band_5_15"]),
            int(agg["band_15_30"]),
            int(agg["band_30_60"]),
            int(agg["band_60_plus"]),
        ],
        "top_drivers": top_drivers,
    }


def record_login_event(
    *,
    username: str,
    success: bool,
    client_ip: str | None,
    user_agent: str | None,
    db_path: Path | None = None,
) -> None:
    now = datetime.now(UTC).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO login_events (created_at, username, success, client_ip, user_agent)
            VALUES (?, ?, ?, ?, ?)
            """,
            (now, username, 1 if success else 0, client_ip, user_agent),
        )
        conn.commit()


def list_login_events(limit: int = 50, db_path: Path | None = None) -> list[dict[str, Any]]:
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
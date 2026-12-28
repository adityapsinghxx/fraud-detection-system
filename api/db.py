from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "transactions.db"


def get_db_path() -> Path:
    """Resolve SQLite path (allows overriding via FRAUD_DB_PATH in tests)."""
    env_path = os.getenv("FRAUD_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = db_path or get_db_path()
    conn = sqlite3.connect(path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize SQLite schema and indexes idempotently."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transaction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                tx_timestamp REAL NOT NULL,
                card_group TEXT,
                transaction_amt REAL NOT NULL,
                product_cd TEXT,
                card4 TEXT,
                device_type TEXT,
                device_info TEXT,
                risk_score REAL NOT NULL,
                raw_score REAL NOT NULL,
                decision TEXT NOT NULL,
                policy_mode TEXT NOT NULL,
                decision_reason TEXT NOT NULL,
                expected_dollar_exposure REAL NOT NULL,
                expected_costs_json TEXT NOT NULL,
                computed_features_json TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                reasons_json TEXT NOT NULL,
                review_status TEXT NOT NULL DEFAULT 'none',
                reviewed_by TEXT,
                reviewed_at TEXT,
                review_notes TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_tx_card_time
            ON transaction_logs (card_group, tx_timestamp)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_tx_review_exposure
            ON transaction_logs (review_status, expected_dollar_exposure DESC)
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'analyst',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def fetch_past_card_transactions(
    card_group: Optional[str],
    up_to_ts: float,
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Fetch strictly past transactions for `card_group` to feed `src.features.compute_single_tx_features`."""
    if not card_group:
        return []
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT card_group, tx_timestamp, transaction_amt, device_type, device_info
            FROM transaction_logs
            WHERE card_group = ? AND tx_timestamp <= ?
            ORDER BY tx_timestamp ASC, id ASC
            """,
            (card_group, float(up_to_ts)),
        ).fetchall()

    return [
        {
            "card_group": r["card_group"],
            "TransactionDT": float(r["tx_timestamp"]),
            "TransactionAmt": float(r["transaction_amt"]),
            "DeviceType": r["device_type"],
            "DeviceInfo": r["device_info"],
        }
        for r in rows
    ]


def insert_transaction(
    raw_tx: dict[str, Any],
    result: dict[str, Any],
    db_path: Optional[Path] = None,
) -> tuple[int, str]:
    """Persist a scored transaction and auto-queue Verify/Block decisions for analyst review."""
    review_status = "pending" if result["decision"] in ("Verify", "Block") else "none"
    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO transaction_logs (
                created_at, tx_timestamp, card_group, transaction_amt,
                product_cd, card4, device_type, device_info,
                risk_score, raw_score, decision, policy_mode,
                decision_reason, expected_dollar_exposure,
                expected_costs_json, computed_features_json,
                payload_json, reasons_json, review_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                float(raw_tx["TransactionDT"]),
                result.get("card_group"),
                float(raw_tx["TransactionAmt"]),
                raw_tx.get("ProductCD"),
                raw_tx.get("card4"),
                raw_tx.get("DeviceType"),
                raw_tx.get("DeviceInfo"),
                float(result["risk_score"]),
                float(result["raw_score"]),
                result["decision"],
                result["policy_mode"],
                result["decision_reason"],
                float(result["expected_dollar_exposure"]),
                json.dumps(result["expected_costs"]),
                json.dumps(result.get("computed_features", {})),
                json.dumps(raw_tx),
                json.dumps(result["top_reasons"]),
                review_status,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid), review_status


def _deserialize_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "tx_timestamp": row["tx_timestamp"],
        "card_group": row["card_group"],
        "transaction_amt": row["transaction_amt"],
        "product_cd": row["product_cd"],
        "card4": row["card4"],
        "device_type": row["device_type"],
        "device_info": row["device_info"],
        "risk_score": row["risk_score"],
        "raw_score": row["raw_score"],
        "decision": row["decision"],
        "policy_mode": row["policy_mode"],
        "decision_reason": row["decision_reason"],
        "expected_dollar_exposure": row["expected_dollar_exposure"],
        "expected_costs": json.loads(row["expected_costs_json"]),
        "computed_features": json.loads(row["computed_features_json"]),
        "payload": json.loads(row["payload_json"]),
        "top_reasons": json.loads(row["reasons_json"]),
        "review_status": row["review_status"],
        "reviewed_by": row["reviewed_by"],
        "reviewed_at": row["reviewed_at"],
        "review_notes": row["review_notes"],
    }


def fetch_history(
    limit: int = 20,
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

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM transaction_logs
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
    return [_deserialize_row(r) for r in rows]


def fetch_transaction_by_id(tx_id: int, db_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM transaction_logs WHERE id = ?",
            (int(tx_id),),
        ).fetchone()
    return _deserialize_row(row) if row else None


def fetch_review_queue(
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

    params: list[Any] = []
    if status == "all":
        where_sql = "WHERE review_status != 'none'"
    else:
        where_sql = "WHERE review_status = ?"
        params.append(status)
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM transaction_logs
            {where_sql}
            ORDER BY {order_sql}
            LIMIT ?
            """,
            params,
        ).fetchall()
    return [_deserialize_row(r) for r in rows]


def update_review_decision(
    tx_id: int,
    review_status: str,
    reviewed_by: str,
    review_notes: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Optional[dict[str, Any]]:
    reviewed_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE transaction_logs
            SET review_status = ?, reviewed_by = ?, reviewed_at = ?, review_notes = ?
            WHERE id = ?
            """,
            (review_status, reviewed_by, reviewed_at, review_notes, int(tx_id)),
        )
        conn.commit()
        if cur.rowcount == 0:
            return None
    return fetch_transaction_by_id(tx_id, db_path)


def fetch_summary_stats(db_path: Optional[Path] = None) -> dict[str, Any]:
    """Compute monitoring, dollar-volume, estimated cost savings, and top SHAP drivers."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT transaction_amt, risk_score, decision, expected_dollar_exposure,
                   expected_costs_json, reasons_json, review_status
            FROM transaction_logs
            """
        ).fetchall()

    total = len(rows)
    decision_counts = {"Approve": 0, "Verify": 0, "Block": 0}
    review_counts = {"none": 0, "pending": 0, "approved": 0, "confirmed_fraud": 0}

    total_volume = 0.0
    flagged_volume = 0.0
    blocked_volume = 0.0
    total_exposure = 0.0
    estimated_cost_saved = 0.0
    risk_sum = 0.0
    driver_counter: Counter[str] = Counter()

    for r in rows:
        amt = float(r["transaction_amt"])
        dec = r["decision"]
        rev = r["review_status"]
        risk_sum += float(r["risk_score"])
        total_volume += amt
        total_exposure += float(r["expected_dollar_exposure"])

        if dec in decision_counts:
            decision_counts[dec] += 1
        if dec in ("Verify", "Block"):
            flagged_volume += amt
        if dec == "Block":
            blocked_volume += amt
        if rev in review_counts:
            review_counts[rev] += 1

        costs = json.loads(r["expected_costs_json"])
        approve_cost = float(costs.get("Approve", 0.0))
        chosen_cost = float(costs.get(dec, approve_cost))
        estimated_cost_saved += approve_cost - chosen_cost

        if dec in ("Verify", "Block"):
            for item in json.loads(r["reasons_json"]):
                if item.get("impact") == "increases_risk":
                    driver_counter[str(item["feature"])] += 1

    decision_rates_pct = {
        k: round((v / total) * 100.0, 2) if total else 0.0
        for k, v in decision_counts.items()
    }

    return {
        "total_transactions": total,
        "decision_counts": decision_counts,
        "decision_rates_pct": decision_rates_pct,
        "avg_risk_score": round(risk_sum / total, 4) if total else 0.0,
        "total_volume_usd": round(total_volume, 2),
        "flagged_volume_usd": round(flagged_volume, 2),
        "blocked_volume_usd": round(blocked_volume, 2),
        "total_expected_exposure_usd": round(total_exposure, 2),
        "estimated_cost_saved_usd": round(estimated_cost_saved, 2),
        "review_counts": review_counts,
        "top_risk_drivers": [
            {"feature": feat, "flagged_hits": cnt}
            for feat, cnt in driver_counter.most_common(6)
        ],
    }
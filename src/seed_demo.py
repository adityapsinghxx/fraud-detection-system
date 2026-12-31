from __future__ import annotations

import argparse
import time
from pathlib import Path

from api.db import (
    compute_live_history_features,
    get_db_path,
    init_db,
    insert_transaction_log,
)
from src.predict import predict_transaction


def seed_demo_transactions(reset: bool = False, db_path: Path | None = None) -> int:
    target_db = get_db_path(db_path)
    if reset and target_db.exists():
        for suffix in ("", "-wal", "-shm"):
            p = target_db.parent / (target_db.name + suffix)
            if p.exists():
                p.unlink()

    init_db(target_db)
    now = int(time.time())

    # Chronological demo history:
    # 1) Card 13926_321_315: Normal returning desktop customer (~$50 average)
    # 2) Card 9500_555_204: High-velocity multi-device burst card
    demo_events = [
        {
            "TransactionDT": now - 72 * 3600,
            "TransactionAmt": 42.50,
            "ProductCD": "W",
            "card1": 13926.0,
            "card2": 321.0,
            "card3": 150.0,
            "card4": "visa",
            "card5": 226.0,
            "card6": "debit",
            "addr1": 315.0,
            "addr2": 87.0,
            "P_emaildomain": "gmail.com",
            "R_emaildomain": None,
            "DeviceType": "desktop",
            "DeviceInfo": "Windows",
        },
        {
            "TransactionDT": now - 36 * 3600,
            "TransactionAmt": 58.95,
            "ProductCD": "W",
            "card1": 13926.0,
            "card2": 321.0,
            "card3": 150.0,
            "card4": "visa",
            "card5": 226.0,
            "card6": "debit",
            "addr1": 315.0,
            "addr2": 87.0,
            "P_emaildomain": "gmail.com",
            "R_emaildomain": None,
            "DeviceType": "desktop",
            "DeviceInfo": "Windows",
        },
        {
            "TransactionDT": now - 5 * 3600,
            "TransactionAmt": 49.00,
            "ProductCD": "W",
            "card1": 13926.0,
            "card2": 321.0,
            "card3": 150.0,
            "card4": "visa",
            "card5": 226.0,
            "card6": "debit",
            "addr1": 315.0,
            "addr2": 87.0,
            "P_emaildomain": "gmail.com",
            "R_emaildomain": None,
            "DeviceType": "desktop",
            "DeviceInfo": "Windows",
        },
        {
            "TransactionDT": now - 20 * 60,
            "TransactionAmt": 320.00,
            "ProductCD": "C",
            "card1": 9500.0,
            "card2": 555.0,
            "card3": 185.0,
            "card4": "mastercard",
            "card5": 137.0,
            "card6": "credit",
            "addr1": 204.0,
            "addr2": 87.0,
            "P_emaildomain": "hotmail.com",
            "R_emaildomain": "hotmail.com",
            "DeviceType": "mobile",
            "DeviceInfo": "SM-G960U",
        },
        {
            "TransactionDT": now - 8 * 60,
            "TransactionAmt": 640.00,
            "ProductCD": "C",
            "card1": 9500.0,
            "card2": 555.0,
            "card3": 185.0,
            "card4": "mastercard",
            "card5": 137.0,
            "card6": "credit",
            "addr1": 204.0,
            "addr2": 87.0,
            "P_emaildomain": "hotmail.com",
            "R_emaildomain": "hotmail.com",
            "DeviceType": "mobile",
            "DeviceInfo": "iOS Device",
        },
        {
            "TransactionDT": now - 2 * 60,
            "TransactionAmt": 1250.00,
            "ProductCD": "C",
            "card1": 9500.0,
            "card2": 555.0,
            "card3": 185.0,
            "card4": "mastercard",
            "card5": 137.0,
            "card6": "credit",
            "addr1": 204.0,
            "addr2": 87.0,
            "P_emaildomain": "hotmail.com",
            "R_emaildomain": "hotmail.com",
            "DeviceType": "desktop",
            "DeviceInfo": "Trident/7.0",
        },
    ]

    for ev in demo_events:
        event_ts = float(ev["TransactionDT"])
        card_group, _, hist_feats = compute_live_history_features(ev, event_ts, db_path=target_db)
        model_input = {**ev, **hist_feats}
        res = predict_transaction(model_input)
        log_id = insert_transaction_log(
            event_ts=event_ts,
            card_group=card_group,
            payload=ev,
            computed_features=hist_feats,
            result=res,
            db_path=target_db,
        )
        print(
            f"Seeded #{log_id} | card={card_group} | ${ev['TransactionAmt']:,.2f} "
            f"| risk={res['risk_score']:.2%} | {res['decision']}"
        )

    return len(demo_events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed realistic card history into SQLite.")
    parser.add_argument("--reset", action="store_true", help="Delete and recreate SQLite DB first.")
    args = parser.parse_args()
    count = seed_demo_transactions(reset=args.reset)
    print(f"\nDone: seeded {count} transactions into {get_db_path()}")
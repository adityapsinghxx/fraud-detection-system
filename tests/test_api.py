from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.predict import predict_transaction


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_file = tmp_path / "test_fraud.db"
    monkeypatch.setenv("FRAUD_DB_PATH", str(db_file))
    monkeypatch.setenv("FRAUD_ADMIN_USER", "analyst")
    monkeypatch.setenv("FRAUD_ADMIN_PASS", "analyst123")
    monkeypatch.setenv("FRAUD_AUTH_SECRET", "test-secret-key")
    with TestClient(app) as test_client:
        yield test_client


def _auth_headers(client: TestClient) -> dict[str, str]:
    resp = client.post("/auth/login", json={"username": "analyst", "password": "analyst123"})
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_predict_handles_missing_and_unseen_categories():
    res = predict_transaction(
        {
            "TransactionAmt": 125.0,
            "ProductCD": "W",
            "card1": 9999999,
            "P_emaildomain": "brand-new-unseen-domain.xyz",
            "DeviceType": None,
            "DeviceInfo": "",
            "tx_hour": 14,
            "tx_dayofweek": 2,
            "is_round_amt": 1,
            "card_tx_count": 0,
            "tx_count_1h": 0,
            "tx_count_24h": 0,
            "amt_sum_24h": 0.0,
            "amt_to_card_mean": 1.0,
            "time_since_last_tx": -1.0,
            "card_distinct_devices": 0,
            "is_new_device_for_card": 0,
        }
    )
    assert 0.0 <= res["risk_score"] <= 1.0
    assert res["decision"] in ("Approve", "Verify", "Block")
    assert len(res["top_reasons"]) == 5


def test_public_health_and_validation_422(client: TestClient):
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200

    # Negative amount and invalid ProductCD must return 422
    assert client.post("/predict", json={"TransactionAmt": -25.0}).status_code == 422
    assert client.post("/predict", json={"TransactionAmt": 0.0}).status_code == 422
    assert client.post("/predict", json={"TransactionAmt": 50.0, "ProductCD": "INVALID"}).status_code == 422

    # Unbounded history limits must return 422 even when authenticated
    headers = _auth_headers(client)
    assert client.get("/history?limit=-1", headers=headers).status_code == 422
    assert client.get("/history?limit=9999", headers=headers).status_code == 422


def test_protected_routes_require_auth_401(client: TestClient):
    assert client.get("/auth/me").status_code == 401
    assert client.get("/history").status_code == 401
    assert client.get("/transactions/1").status_code == 401
    assert client.get("/review").status_code == 401
    assert client.post("/review/1", json={"review_status": "approved"}).status_code == 401
    assert client.get("/summary").status_code == 401

    bad_login = client.post("/auth/login", json={"username": "analyst", "password": "wrong"})
    assert bad_login.status_code == 401


def test_end_to_end_live_history_and_analyst_review(client: TestClient):
    # First checkout on card 13926_321_315 (desktop)
    r1 = client.post(
        "/predict",
        json={
            "TransactionDT": 1_700_000_000,
            "TransactionAmt": 45.0,
            "ProductCD": "W",
            "card1": 13926,
            "card2": 321,
            "addr1": 315,
            "DeviceType": "desktop",
            "DeviceInfo": "Windows",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["history_matches_used"] == 0
    assert d1["computed_features"]["card_tx_count"] == 0
    assert d1["computed_features"]["is_new_device_for_card"] == 0

    # Second checkout 10 minutes later on a NEW mobile device with high spend
    r2 = client.post(
        "/predict",
        json={
            "TransactionDT": 1_700_000_600,
            "TransactionAmt": 1800.0,
            "ProductCD": "C",
            "card1": 13926,
            "card2": 321,
            "addr1": 315,
            "DeviceType": "mobile",
            "DeviceInfo": "iOS Device",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["history_matches_used"] == 1
    assert d2["computed_features"]["card_tx_count"] == 1
    assert d2["computed_features"]["tx_count_1h"] == 1
    assert d2["computed_features"]["time_since_last_tx"] == pytest.approx(600.0)
    assert d2["computed_features"]["amt_to_card_mean"] == pytest.approx(40.0)
    assert d2["computed_features"]["is_new_device_for_card"] == 1

    # Sign in and verify history, review update, and summary
    headers = _auth_headers(client)
    hist = client.get("/history?limit=10", headers=headers)
    assert hist.status_code == 200
    assert hist.json()["count"] == 2

    tx2_id = d2["log_id"]
    upd = client.post(
        f"/review/{tx2_id}",
        headers=headers,
        json={"review_status": "confirmed_fraud", "review_notes": "Stolen card burst"},
    )
    assert upd.status_code == 200
    assert upd.json()["review_status"] == "confirmed_fraud"
    assert upd.json()["reviewed_by"] == "analyst"

    summ = client.get("/summary", headers=headers)
    assert summ.status_code == 200
    assert summ.json()["total_transactions"] == 2
    assert summ.json()["review_counts"]["confirmed_fraud"] == 1
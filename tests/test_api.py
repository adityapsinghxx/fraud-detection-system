from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import _login_hits, _predict_hits, app
from src.predict import predict_transaction
from src.seed_demo import seed_demo_transactions


@pytest.fixture()
def client(tmp_path, monkeypatch):
    _predict_hits.clear()
    _login_hits.clear()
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


def test_public_health_model_info_and_validation_422(client: TestClient):
    h = client.get("/health")
    assert h.status_code == 200
    assert "policy" in h.json()

    mi = client.get("/model-info")
    assert mi.status_code == 200
    mi_body = mi.json()
    assert mi_body["feature_count"] == 23
    assert 0.0 < mi_body["roc_auc"] <= 1.0
    assert 0.0 < mi_body["pr_auc"] <= 1.0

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
    assert client.get("/auth/events").status_code == 401
    assert client.get("/history").status_code == 401
    assert client.get("/transactions/1").status_code == 401
    assert client.get("/review").status_code == 401
    assert client.post("/review/1", json={"review_status": "approved"}).status_code == 401
    assert client.get("/summary").status_code == 401

    bad_login = client.post("/auth/login", json={"username": "analyst", "password": "wrong"})
    assert bad_login.status_code == 401


def test_end_to_end_live_history_missing_device_and_summary(client: TestClient):
    # First checkout with missing device must NOT pollute distinct devices
    r1 = client.post(
        "/predict",
        json={
            "TransactionDT": 1_700_000_000,
            "TransactionAmt": 45.0,
            "ProductCD": "W",
            "card1": 13926,
            "card2": 321,
            "addr1": 315,
            "DeviceType": None,
            "DeviceInfo": None,
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["history_matches_used"] == 0
    assert d1["computed_features"]["card_distinct_devices"] == 0
    assert d1["computed_features"]["is_new_device_for_card"] == 0

    # Second checkout with first seen real device: seen_devices was empty, so is_new_device_for_card == 0
    r2 = client.post(
        "/predict",
        json={
            "TransactionDT": 1_700_000_300,
            "TransactionAmt": 55.0,
            "ProductCD": "W",
            "card1": 13926,
            "card2": 321,
            "addr1": 315,
            "DeviceType": "desktop",
            "DeviceInfo": "Windows",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["history_matches_used"] == 1
    assert d2["computed_features"]["card_distinct_devices"] == 0
    assert d2["computed_features"]["is_new_device_for_card"] == 0

    # Third checkout on a NEW mobile device with high spend
    r3 = client.post(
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
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["history_matches_used"] == 2
    assert d3["computed_features"]["card_tx_count"] == 2
    assert d3["computed_features"]["tx_count_1h"] == 2
    assert d3["computed_features"]["time_since_last_tx"] == pytest.approx(300.0)
    assert d3["computed_features"]["amt_to_card_mean"] == pytest.approx(36.0)
    assert d3["computed_features"]["card_distinct_devices"] == 1
    assert d3["computed_features"]["is_new_device_for_card"] == 1

    # Sign in and verify history, transaction detail, review queue, summary, and auth events
    headers = _auth_headers(client)
    hist = client.get("/history?limit=10", headers=headers)
    assert hist.status_code == 200
    assert hist.json()["count"] == 3

    tx3_id = d3["log_id"]
    detail = client.get(f"/transactions/{tx3_id}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["id"] == tx3_id

    upd = client.post(
        f"/review/{tx3_id}",
        headers=headers,
        json={"review_status": "confirmed_fraud", "review_notes": "Stolen card burst"},
    )
    assert upd.status_code == 200
    assert upd.json()["review_status"] == "confirmed_fraud"
    assert upd.json()["reviewed_by"] == "analyst"

    summ = client.get("/summary", headers=headers)
    assert summ.status_code == 200
    s_body = summ.json()
    assert s_body["total_transactions"] == 3
    assert s_body["review_counts"]["confirmed_fraud"] == 1
    assert len(s_body["risk_bands"]) == 5
    assert sum(s_body["risk_bands"]) == 3
    assert isinstance(s_body["top_drivers"], list)

    events = client.get("/auth/events?limit=10", headers=headers)
    assert events.status_code == 200
    assert events.json()["count"] >= 1


def test_seed_demo_and_login_rate_limit(tmp_path, monkeypatch):
    _login_hits.clear()
    db_file = tmp_path / "seed_test.db"
    count = seed_demo_transactions(reset=True, db_path=db_file)
    assert count == 6

    monkeypatch.setenv("FRAUD_DB_PATH", str(db_file))
    monkeypatch.setenv("FRAUD_ADMIN_USER", "analyst")
    monkeypatch.setenv("FRAUD_ADMIN_PASS", "analyst123")
    monkeypatch.setenv("FRAUD_AUTH_SECRET", "test-secret-key")
    monkeypatch.setattr("api.main.LOGIN_RATE_LIMIT_REQUESTS", 2)

    with TestClient(app) as c:
        assert c.post("/auth/login", json={"username": "analyst", "password": "bad"}).status_code == 401
        assert c.post("/auth/login", json={"username": "analyst", "password": "bad"}).status_code == 401
        assert c.post("/auth/login", json={"username": "analyst", "password": "bad"}).status_code == 429
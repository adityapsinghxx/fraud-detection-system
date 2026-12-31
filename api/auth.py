import base64
import hashlib
import hmac
import json
import os
import secrets
import time

from fastapi import Header, HTTPException


def is_deployed() -> bool:
    env = os.getenv("ENV", "").strip().lower()
    deployed = os.getenv("DEPLOYED", "").strip().lower()
    return env in {"prod", "production"} or deployed in {"1", "true", "yes"}


def get_token_ttl_seconds() -> int:
    raw = os.getenv("FRAUD_TOKEN_TTL_SECONDS", "28800").strip()
    try:
        ttl = int(raw)
        return max(60, ttl)
    except ValueError:
        return 28800


def get_auth_secret() -> str:
    secret = os.getenv("FRAUD_AUTH_SECRET", "").strip()
    if is_deployed() and (not secret or secret == "dev-secret-change-me"):
        raise RuntimeError("Set FRAUD_AUTH_SECRET when deployed.")
    return secret or "dev-secret-change-me"


def get_admin_credentials() -> tuple[str, str]:
    user = os.getenv("FRAUD_ADMIN_USER", "").strip()
    pwd = os.getenv("FRAUD_ADMIN_PASS", "").strip()
    if is_deployed() and (not user or not pwd):
        raise RuntimeError("Set admin credentials.")
    return (user or "analyst", pwd or "analyst123")


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)  # Per-user salt
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120_000).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt, expected = stored_hash.split("$", 1)
    actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120_000).hex()
    return hmac.compare_digest(actual, expected)


def create_access_token(username: str) -> str:
    ttl = get_token_ttl_seconds()
    payload = {"sub": username, "exp": int(time.time()) + ttl}
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    sig = hmac.new(get_auth_secret().encode(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def decode_access_token(token: str) -> str:
    if "." not in token:
        raise HTTPException(status_code=401, detail="Invalid token.")
    body, sig = token.rsplit(".", 1)
    expected = hmac.new(get_auth_secret().encode(), body.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise HTTPException(status_code=401, detail="Invalid signature.")
    padded = body + "=" * (-len(body) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded).decode())
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Malformed token.") from exc
    if int(payload.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=401, detail="Token expired.")
    sub = payload.get("sub")
    if not sub:
        raise HTTPException(status_code=401, detail="Missing subject.")
    return str(sub)


def require_analyst(authorization: str | None = Header(default=None)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Auth required.")
    token = authorization.removeprefix("Bearer ").strip()
    return decode_access_token(token)
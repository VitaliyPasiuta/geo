"""Токен доступу до HTTP-входів геомодуля (/api/geo/* і MCP по HTTP): змінна GEO_TOKEN.

Без змінної входи відкриті — так задумано для локального запуску. Із нею потрібен заголовок
Authorization: Bearer <токен> або HTTP Basic з токеном як паролем (браузер сам повторює його для тайлів карти).
"""
from __future__ import annotations
import base64
import os
import secrets

ENV = "GEO_TOKEN"
LOOPBACK = ("127.0.0.1", "localhost", "::1")


def token() -> str:
    return os.environ.get(ENV, "")


def allowed(authorization: str) -> bool:
    """Чи пускає заголовок Authorization. Без GEO_TOKEN — завжди так."""
    want = token()
    if not want:
        return True
    scheme, _, cred = (authorization or "").partition(" ")
    if scheme.lower() == "basic":
        try:
            cred = base64.b64decode(cred, validate=True).decode().partition(":")[2]
        except ValueError:   # зіпсований base64 або не UTF-8
            return False
    elif scheme.lower() != "bearer":
        return False
    return secrets.compare_digest(cred.strip().encode(), want.encode())


def headers() -> dict:
    """Заголовок для власних запитів модуля до сервера (MCP → GEO_API_URL)."""
    return {"Authorization": f"Bearer {token()}"} if token() else {}


def check_exposed(host: str) -> None:
    """Сервер на адресі, видимій іззовні, без токена не запускаємо."""
    if host not in LOOPBACK and not token():
        raise SystemExit(f"адреса {host} видна з мережі, а {ENV} не задано: задайте токен або слухайте 127.0.0.1")

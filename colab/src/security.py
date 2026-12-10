from __future__ import annotations

from fastapi import Header, HTTPException
from .config import NO_AUTH, SERVER_TOKEN


def require_token(
    authorization: str | None = Header(default=None),
    x_api_token: str | None = Header(default=None),
) -> None:
    if NO_AUTH or not SERVER_TOKEN:
        return
    token = x_api_token or ""
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if token != SERVER_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid server token")

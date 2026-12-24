from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import hashlib
import json
import mimetypes
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

from ..config import RESERVE_DRIVE_BYTES
from .terabox_uploader import TeraboxAuthError, TeraboxFileSizeLimitError, TeraboxQuotaError, TeraboxUploader

DRIVE_API = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3"
DRIVE_WEB_FILES_API = "https://clients6.google.com/drive/v2internal"
DRIVE_WEB_UPLOAD_API = "https://clients6.google.com/upload/drive/v2internal"
DRIVE_WEB_ORIGIN = "https://drive.google.com"
DRIVE_WEB_API_KEY = "AIzaSyD_InbmSFufIEps5UAt2NmB_3LvBH3Sz_8"
TOKEN_URL = "https://oauth2.googleapis.com/token"
FOLDER_MIME = "application/vnd.google-apps.folder"
FIELDS = "id,name,mimeType,size,parents,webViewLink,webContentLink"
MULTIPART_MAX = 5 * 1024 * 1024
UPLOAD_CHUNK_SIZE = 8 * 1024 * 1024
UPLOAD_CHUNK_SIZE_MEDIUM = 16 * 1024 * 1024
UPLOAD_CHUNK_SIZE_LARGE = 32 * 1024 * 1024


def _pick_upload_chunk_size(total_size: int) -> int:
    """Use 32MB chunks for >=1GB merged MP4s (4x fewer HTTP RTTs), 16MB for >=128MB, 8MB for live parts."""
    if total_size >= 1024 * 1024 * 1024:
        return UPLOAD_CHUNK_SIZE_LARGE
    if total_size >= 128 * 1024 * 1024:
        return UPLOAD_CHUNK_SIZE_MEDIUM
    return UPLOAD_CHUNK_SIZE

QUOTA_ERROR_MARKERS = (
    "storagequotaexceeded",
    "quotaexceeded",
    "teamdrivefilelimitexceeded",
    "insufficient storage",
    "domainpolicy",
)

# Google Drive 750 GB / 24h daily upload cap markers:
# - Explicit daily/upload markers fail over immediately on the first HTTP 403.
# - Persistent userRateLimitExceeded / rateLimitExceeded on write/upload endpoints
#   after 2 quick burst-filter retries indicates the 750 GB daily upload cap is exhausted.
DAILY_LIMIT_IMMEDIATE_MARKERS = (
    "dailylimitexceeded",
    "dailylimitexceededunreg",
    "uploadlimitexceeded",
    "daily upload",
    "upload quota",
    "750 gb",
    "750gb",
)

UPLOAD_RATE_LIMIT_MARKERS = (
    "userratelimitexceeded",
    "user rate limit exceeded",
    "ratelimitexceeded",
)

TRANSIENT_RATE_MARKERS = (
    "ratelimitexceeded",
    "userratelimitexceeded",
    "sharingratelimitexceeded",
    "backenderror",
    "internalerror",
)

DAILY_UPLOAD_SAFE_CAP_BYTES = 740 * (1024 ** 3)  # 740 GB / 24h proactive safety cap before Google's hard 750 GB wall
DAILY_LIMIT_COOLDOWN_SECONDS = 6 * 3600          # 6h rolling cooldown before re-testing Account #1
DAILY_WINDOW_SECONDS = 24 * 3600


class DriveQuotaExceededError(RuntimeError):
    def __init__(self, account_id: str, message: str, *, reason_code: str = "QUOTA_FULL") -> None:
        super().__init__(message)
        self.account_id = account_id
        self.reason_code = reason_code


class DriveFileSizeLimitError(RuntimeError):
    def __init__(self, account_id: str, message: str = "Single file size limit exceeded") -> None:
        super().__init__(message)
        self.account_id = account_id


class DriveDailyUploadLimitError(DriveQuotaExceededError):
    def __init__(self, account_id: str, message: str) -> None:
        super().__init__(account_id, message, reason_code="DAILY_LIMIT")


class DriveAuthExpiredError(RuntimeError):
    def __init__(self, account_id: str, message: str) -> None:
        super().__init__(message)
        self.account_id = account_id


class AllDriveAccountsExhaustedError(RuntimeError):
    pass


class DrivePartMissingError(RuntimeError):
    """Raised when a session part file no longer exists on Google Drive (HTTP 404 or moved to Trash)."""

    def __init__(self, file_ref: str, message: str) -> None:
        super().__init__(message)
        self.file_ref = file_ref


def _is_daily_upload_limit_immediate(status_code: int, body: str) -> bool:
    if status_code not in (403, 429):
        return False
    low = (body or "").lower()
    return any(m in low for m in DAILY_LIMIT_IMMEDIATE_MARKERS)


def _is_upload_rate_limit_403(status_code: int, body: str) -> bool:
    if status_code != 403:
        return False
    low = (body or "").lower()
    return any(m in low for m in UPLOAD_RATE_LIMIT_MARKERS)


def _is_quota_error(status_code: int, body: str) -> bool:
    low = (body or "").lower()
    if status_code in (403, 507) and any(m in low for m in QUOTA_ERROR_MARKERS):
        return True
    return False


def _is_transient_rate(status_code: int, body: str) -> bool:
    if status_code in (429, 500, 502, 503, 504):
        return not _is_daily_upload_limit_immediate(status_code, body)
    if status_code == 403:
        if _is_quota_error(status_code, body) or _is_daily_upload_limit_immediate(status_code, body):
            return False
        low = (body or "").lower()
        return any(m in low for m in TRANSIENT_RATE_MARKERS)
    return False


def _q_escape(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("'", "\\'")


def _multipart_body(boundary: str, metadata: dict[str, Any], mime: str, raw: bytes) -> bytes:
    return b"".join([
        f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8"),
        json.dumps(metadata, ensure_ascii=False).encode("utf-8"),
        f"\r\n--{boundary}\r\nContent-Type: {mime}\r\n\r\n".encode("utf-8"),
        raw,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ])


def _read_at(fh: Any, offset: int, length: int) -> bytes:
    fh.seek(offset)
    return fh.read(length)


def _sapisid_hash(cookies: dict[str, str], origin: str = DRIVE_WEB_ORIGIN) -> str:
    ts = str(int(time.time()))
    parts: list[str] = []
    if cookies.get("SAPISID"):
        d = hashlib.sha1(f"{ts} {cookies['SAPISID']} {origin}".encode("utf-8")).hexdigest()
        parts.append(f"SAPISIDHASH {ts}_{d}")
    if cookies.get("__Secure-1PAPISID"):
        d = hashlib.sha1(f"{ts} {cookies['__Secure-1PAPISID']} {origin}".encode("utf-8")).hexdigest()
        parts.append(f"SAPISID1PHASH {ts}_{d}")
    if cookies.get("__Secure-3PAPISID"):
        d = hashlib.sha1(f"{ts} {cookies['__Secure-3PAPISID']} {origin}".encode("utf-8")).hexdigest()
        parts.append(f"SAPISID3PHASH {ts}_{d}")
    return " ".join(parts)


@dataclass
class DriveAccount:
    id: str
    email: str = ""
    displayName: str = ""
    provider: str = "drive"
    authMode: str = "oauth"
    priority: int = 1
    orderIndex: int = 0
    enabled: bool = True
    quotaTotal: int = 0
    quotaUsed: int = 0
    quotaFree: int = 0
    accessToken: str = ""
    expiresAt: float = 0.0
    refreshToken: str = ""
    clientId: str = ""
    clientSecret: str = ""
    cookies: dict[str, str] = field(default_factory=dict)
    apiKeys: dict[str, str] = field(default_factory=dict)
    authHeaders: dict[str, str] = field(default_factory=dict)
    authuser: str = "0"
    regionHost: str = ""
    regionPrefix: str = ""
    bdstoken: str = ""
    jstoken: str = ""
    status: str = "OK"  # OK | DAILY_LIMIT | QUOTA_FULL | RELOGIN_REQUIRED
    dailyLimitUntil: float = 0.0  # epoch seconds
    dailyUploadedBytes: int = 0
    dailyWindowStartedAt: float = 0.0


class DriveAccountPool:
    def __init__(
        self,
        safety_buffer_bytes: int = RESERVE_DRIVE_BYTES,
        *,
        daily_upload_cap_bytes: int = DAILY_UPLOAD_SAFE_CAP_BYTES,
    ) -> None:
        self.safety_buffer_bytes = max(50 * 1024 * 1024, int(safety_buffer_bytes))
        self.daily_upload_cap_bytes = max(0, int(daily_upload_cap_bytes))
        self.accounts: dict[str, DriveAccount] = {}
        self._lock = asyncio.Lock()

    def sync_accounts(self, raw_accounts: list[dict[str, Any]], *, safety_buffer_bytes: int | None = None) -> None:
        if safety_buffer_bytes is not None:
            self.safety_buffer_bytes = max(50 * 1024 * 1024, int(safety_buffer_bytes))
        now_sec = time.time()
        new_map: dict[str, DriveAccount] = {}
        for idx, item in enumerate(raw_accounts or []):
            aid = str(item.get("id") or "")
            if not aid:
                continue
            prev = self.accounts.get(aid)
            prev_status = prev.status if prev else "OK"
            incoming_status = str(item.get("authState") or prev_status or "OK")

            raw_until = float(item.get("dailyLimitUntil") or 0.0)
            # Accept either ms or seconds
            if raw_until > 1e11:
                raw_until = raw_until / 1000.0
            daily_until = max(raw_until, prev.dailyLimitUntil if prev else 0.0)

            if prev and prev.status == "QUOTA_FULL" and incoming_status == "OK":
                # Keep QUOTA_FULL if quotaFree didn't increase above safety buffer
                if int(item.get("quotaFree") or 0) <= self.safety_buffer_bytes:
                    incoming_status = "QUOTA_FULL"
            if (prev and prev.status == "DAILY_LIMIT" or incoming_status == "DAILY_LIMIT") and daily_until > now_sec:
                incoming_status = "DAILY_LIMIT"
            elif incoming_status == "DAILY_LIMIT" and daily_until <= now_sec:
                incoming_status = "OK"
                daily_until = 0.0

            raw_prio = item.get("priority")
            prio = int(raw_prio) if raw_prio not in (None, "", 0) else (idx + 1)

            prev_window_start = prev.dailyWindowStartedAt if prev else 0.0
            prev_daily_bytes = prev.dailyUploadedBytes if prev else 0
            inc_daily_bytes = int(item.get("dailyUploadedBytes") or 0)
            if prev_window_start and (now_sec - prev_window_start) >= DAILY_WINDOW_SECONDS:
                prev_window_start = now_sec
                prev_daily_bytes = 0

            new_map[aid] = DriveAccount(
                id=aid,
                email=str(item.get("email") or ""),
                displayName=str(item.get("displayName") or ""),
                provider=str(item.get("provider") or (prev.provider if prev else "drive") or "drive"),
                authMode=str(item.get("authMode") or "oauth"),
                priority=prio,
                orderIndex=idx,
                enabled=bool(item.get("enabled", True)),
                quotaTotal=int(item.get("quotaTotal") or 0),
                quotaUsed=int(item.get("quotaUsed") or 0),
                quotaFree=int(item.get("quotaFree") or 0),
                accessToken=str(item.get("accessToken") or (prev.accessToken if prev else "") or ""),
                expiresAt=float(item.get("expiresAt") or (prev.expiresAt if prev else 0) or 0),
                refreshToken=str(item.get("refreshToken") or (prev.refreshToken if prev else "") or ""),
                clientId=str(item.get("clientId") or (prev.clientId if prev else "") or ""),
                clientSecret=str(item.get("clientSecret") or (prev.clientSecret if prev else "") or ""),
                cookies=dict(item.get("cookies") or (prev.cookies if prev else {}) or {}),
                apiKeys=dict(item.get("apiKeys") or (prev.apiKeys if prev else {}) or {}),
                authHeaders=dict(item.get("authHeaders") or (prev.authHeaders if prev else {}) or {}),
                authuser=str(item.get("authuser") or "0"),
                regionHost=str(item.get("regionHost") or (prev.regionHost if prev else "") or ""),
                regionPrefix=str(item.get("regionPrefix") or (prev.regionPrefix if prev else "") or ""),
                bdstoken=str(item.get("bdstoken") or (prev.bdstoken if prev else "") or ""),
                jstoken=str(item.get("jstoken") or (prev.jstoken if prev else "") or ""),
                status=incoming_status,
                dailyLimitUntil=daily_until,
                dailyUploadedBytes=max(prev_daily_bytes, inc_daily_bytes),
                dailyWindowStartedAt=prev_window_start or now_sec,
            )
        self.accounts = new_map

    def ordered_accounts(self) -> list[DriveAccount]:
        """Return accounts in strict, deterministic fixed sequential order (#1 -> #2 -> #3 -> ...), never random."""
        return sorted(self.accounts.values(), key=lambda a: (a.priority, a.orderIndex))

    def account_slot_number(self, account_id: str) -> int:
        for idx, acc in enumerate(self.ordered_accounts(), start=1):
            if acc.id == account_id:
                return idx
        return 0

    def _refresh_daily_windows(self, now_sec: float | None = None) -> None:
        ts = float(now_sec if now_sec is not None else time.time())
        for acc in self.accounts.values():
            if acc.dailyWindowStartedAt and (ts - acc.dailyWindowStartedAt) >= DAILY_WINDOW_SECONDS:
                acc.dailyWindowStartedAt = ts
                acc.dailyUploadedBytes = 0
            if acc.status == "DAILY_LIMIT" and acc.dailyLimitUntil > 0 and ts >= acc.dailyLimitUntil:
                acc.status = "OK"
                acc.dailyLimitUntil = 0.0

    def pick_account(
        self,
        required_bytes: int = 0,
        *,
        preferred_id: str = "",
        exclude_ids: set[str] | None = None,
        now_sec: float | None = None,
    ) -> DriveAccount | None:
        ts = float(now_sec if now_sec is not None else time.time())
        self._refresh_daily_windows(ts)
        excluded = exclude_ids or set()
        ordered = self.ordered_accounts()
        if preferred_id and preferred_id in self.accounts:
            pref = self.accounts[preferred_id]
            ordered = [pref] + [a for a in ordered if a.id != preferred_id]

        for acc in ordered:
            if not acc.enabled or acc.id in excluded:
                continue
            if acc.status in {"QUOTA_FULL", "DAILY_LIMIT", "RELOGIN_REQUIRED"}:
                continue
            if acc.quotaTotal > 0 and (acc.quotaFree - self.safety_buffer_bytes) < required_bytes:
                continue
            if self.daily_upload_cap_bytes > 0 and (acc.dailyUploadedBytes + required_bytes) > self.daily_upload_cap_bytes:
                window_reset = (acc.dailyWindowStartedAt or ts) + DAILY_WINDOW_SECONDS
                acc.status = "DAILY_LIMIT"
                acc.dailyLimitUntil = max(ts + 3600, window_reset)
                continue
            return acc
        return None

    def mark_quota_full(self, account_id: str) -> None:
        if account_id in self.accounts:
            self.accounts[account_id].status = "QUOTA_FULL"

    def mark_daily_upload_limit(
        self,
        account_id: str,
        *,
        cooldown_seconds: float = DAILY_LIMIT_COOLDOWN_SECONDS,
        now_sec: float | None = None,
    ) -> float:
        ts = float(now_sec if now_sec is not None else time.time())
        until = ts + max(300.0, float(cooldown_seconds))
        if account_id in self.accounts:
            acc = self.accounts[account_id]
            acc.status = "DAILY_LIMIT"
            acc.dailyLimitUntil = until
        return until

    def mark_relogin_required(self, account_id: str) -> None:
        if account_id in self.accounts:
            self.accounts[account_id].status = "RELOGIN_REQUIRED"

    def update_token(self, account_id: str, access_token: str, expires_at: float) -> None:
        if account_id in self.accounts:
            acc = self.accounts[account_id]
            acc.accessToken = access_token
            acc.expiresAt = expires_at
            if acc.status == "RELOGIN_REQUIRED":
                acc.status = "OK"

    def deduct_quota_estimate(self, account_id: str, uploaded_bytes: int, *, now_sec: float | None = None) -> None:
        ts = float(now_sec if now_sec is not None else time.time())
        if account_id in self.accounts:
            acc = self.accounts[account_id]
            if not acc.dailyWindowStartedAt or (ts - acc.dailyWindowStartedAt) >= DAILY_WINDOW_SECONDS:
                acc.dailyWindowStartedAt = ts
                acc.dailyUploadedBytes = 0
            acc.dailyUploadedBytes += max(0, int(uploaded_bytes))
            if acc.quotaTotal > 0:
                acc.quotaUsed += uploaded_bytes
                acc.quotaFree = max(0, acc.quotaFree - uploaded_bytes)


class DriveUploader:
    def __init__(
        self,
        *,
        token_refresh_cb: Callable[[str], Awaitable[dict[str, Any] | None]] | None = None,
        next_account_cb: Callable[[str, int], Awaitable[list[dict[str, Any]] | None]] | None = None,
    ) -> None:
        self.token_refresh_cb = token_refresh_cb
        self.next_account_cb = next_account_cb
        self._folder_cache: dict[tuple[str, str, str], str] = {}
        self._folder_locks: dict[tuple[str, str, str], asyncio.Lock] = {}
        self._refresh_locks: dict[str, asyncio.Lock] = {}
        self._terabox = TeraboxUploader()
        self._io_executor = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="drive-io")
        limits = httpx.Limits(max_connections=64, max_keepalive_connections=16, keepalive_expiry=20.0)
        transport: httpx.AsyncBaseTransport | None = None
        try:
            transport = httpx.AsyncHTTPTransport(local_address="0.0.0.0", retries=2, limits=limits)
        except Exception:
            transport = None
        client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(connect=15.0, read=45.0, write=45.0, pool=30.0),
            "limits": limits,
            "follow_redirects": True,
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        self._client = httpx.AsyncClient(**client_kwargs)

    async def _run_io(self, fn: Callable[..., Any], *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._io_executor, fn, *args)

    async def close(self) -> None:
        await self._client.aclose()
        self._io_executor.shutdown(wait=False, cancel_futures=True)

    def _folder_lock(self, account_id: str, parent_id: str, name: str) -> asyncio.Lock:
        key = (account_id, parent_id, name.casefold())
        if key not in self._folder_locks:
            self._folder_locks[key] = asyncio.Lock()
        return self._folder_locks[key]

    async def _refresh_oauth_token(self, acc: DriveAccount) -> str:
        lock = self._refresh_locks.setdefault(acc.id, asyncio.Lock())
        async with lock:
            # 1. Local refresh if refreshToken + clientId provided
            if acc.refreshToken and acc.clientId:
                data = {
                    "client_id": acc.clientId,
                    "refresh_token": acc.refreshToken,
                    "grant_type": "refresh_token",
                }
                if acc.clientSecret:
                    data["client_secret"] = acc.clientSecret
                resp = await asyncio.wait_for(self._client.post(TOKEN_URL, data=data), timeout=20.0)
                if resp.status_code < 400:
                    payload = resp.json()
                    acc.accessToken = str(payload.get("access_token") or "")
                    acc.expiresAt = time.time() * 1000 + max(60, int(payload.get("expires_in") or 3600) - 60) * 1000
                    return acc.accessToken

            # 2. Ask Local Server via Cloudflare Relay
            if self.token_refresh_cb:
                refreshed = await self.token_refresh_cb(acc.id)
                if refreshed and refreshed.get("accessToken"):
                    acc.accessToken = str(refreshed["accessToken"])
                    acc.expiresAt = float(refreshed.get("expiresAt") or (time.time() * 1000 + 3000 * 1000))
                    return acc.accessToken

            raise DriveAuthExpiredError(acc.id, f"Không thể làm mới token cho Drive account {acc.email or acc.id}")

    async def _ensure_valid_token(self, acc: DriveAccount, *, force: bool = False) -> str:
        if acc.authMode == "web_session":
            return _sapisid_hash(acc.cookies) or f"Bearer {acc.accessToken}"
        now_ms = time.time() * 1000
        if not force and acc.accessToken and (not acc.expiresAt or acc.expiresAt > now_ms + 60_000):
            return acc.accessToken
        return await self._refresh_oauth_token(acc)

    async def _oauth_request(self, acc: DriveAccount, method: str, url: str, **kwargs: Any) -> httpx.Response:
        extra_headers = dict(kwargs.pop("headers", None) or {})
        force_refresh_flag = bool(kwargs.pop("_force_refresh", False))
        is_write = method.upper() in {"POST", "PUT", "PATCH"}
        max_attempts = 3 if is_write else 4
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            token = await self._ensure_valid_token(acc, force=(attempt > 0 and force_refresh_flag))
            headers = {"Authorization": f"Bearer {token}", **extra_headers}
            try:
                resp = await asyncio.wait_for(
                    self._client.request(method, url, headers=headers, **kwargs),
                    timeout=60.0,
                )
            except (asyncio.TimeoutError, httpx.TransportError) as net_err:
                last_exc = net_err
                if attempt < max_attempts - 1:
                    await asyncio.sleep(min(2 ** attempt, 4 if is_write else 8))
                    continue
                raise RuntimeError(f"Drive API network/timeout error: {net_err}") from net_err
            if resp.status_code == 401 and attempt == 0:
                await self._ensure_valid_token(acc, force=True)
                continue
            if resp.status_code == 401:
                raise DriveAuthExpiredError(acc.id, f"Drive OAuth 401 Unauthorized ({acc.email})")
            snippet = resp.text[:600]
            if _is_daily_upload_limit_immediate(resp.status_code, snippet):
                raise DriveDailyUploadLimitError(
                    acc.id,
                    f"Drive account {acc.email or acc.id} chạm giới hạn upload 750GB/ngày: {snippet[:200]}",
                )
            if _is_quota_error(resp.status_code, snippet):
                raise DriveQuotaExceededError(acc.id, f"Drive account {acc.email or acc.id} hết dung lượng/quota: {snippet[:200]}")
            if is_write and _is_upload_rate_limit_403(resp.status_code, snippet) and attempt >= max_attempts - 1:
                raise DriveDailyUploadLimitError(
                    acc.id,
                    f"Drive account {acc.email or acc.id} hết hạn mức upload 750GB/ngày (userRateLimitExceeded): {snippet[:200]}",
                )
            if _is_transient_rate(resp.status_code, snippet) and attempt < max_attempts - 1:
                await asyncio.sleep(min(2 ** attempt, 4 if is_write else 8))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"Drive API HTTP {resp.status_code}: {resp.text[:300]}")
            return resp
        raise RuntimeError(f"Drive API request failed after retries: {last_exc}" if last_exc else "Drive API request failed after retries")

    def _web_headers(self, acc: DriveAccount, extra: dict[str, str] | None = None) -> dict[str, str]:
        cookie_str = "; ".join(f"{k}={v}" for k, v in (acc.cookies or {}).items() if k and v)
        auth = _sapisid_hash(acc.cookies) or (f"Bearer {acc.accessToken}" if acc.accessToken else "")
        headers = {
            "origin": DRIVE_WEB_ORIGIN,
            "referer": f"{DRIVE_WEB_ORIGIN}/",
            "x-goog-authuser": str(acc.authuser or "0"),
            **({"cookie": cookie_str} if cookie_str else {}),
            **({"Authorization": auth} if auth else {}),
        }
        if extra:
            headers.update(extra)
        return headers

    def _web_key(self, acc: DriveAccount) -> str:
        keys = acc.apiKeys or {}
        return str(keys.get("drivefrontend-pa.clients6.google.com") or keys.get("clients6.google.com") or DRIVE_WEB_API_KEY)

    async def ensure_folder_path(self, acc: DriveAccount, relative_dir: str, root_id: str = "root") -> str:
        parts = [p for p in str(relative_dir or "").replace("\\", "/").strip("/").split("/") if p and p not in {".", ".."}]
        current = root_id or "root"
        for part in parts:
            cache_key = (acc.id, current, part.casefold())
            if cache_key in self._folder_cache:
                current = self._folder_cache[cache_key]
                continue
            async with self._folder_lock(acc.id, current, part):
                if cache_key in self._folder_cache:
                    current = self._folder_cache[cache_key]
                    continue
                if acc.authMode == "web_session":
                    fid = await self._web_find_or_create_folder(acc, current, part)
                else:
                    fid = await self._oauth_find_or_create_folder(acc, current, part)
                self._folder_cache[cache_key] = fid
                current = fid
        return current

    async def _oauth_find_or_create_folder(self, acc: DriveAccount, parent_id: str, name: str) -> str:
        q = f"'{_q_escape(parent_id)}' in parents and name='{_q_escape(name)}' and mimeType='{FOLDER_MIME}' and trashed=false"
        resp = await self._oauth_request(
            acc,
            "GET",
            f"{DRIVE_API}/files",
            params={"q": q, "fields": "files(id,name)", "supportsAllDrives": "true", "includeItemsFromAllDrives": "true", "pageSize": "5"},
        )
        match = next(iter(resp.json().get("files") or []), None)
        if match:
            return str(match["id"])
        created = await self._oauth_request(
            acc,
            "POST",
            f"{DRIVE_API}/files",
            params={"fields": FIELDS, "supportsAllDrives": "true"},
            json={"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]},
        )
        return str(created.json()["id"])

    async def _web_find_or_create_folder(self, acc: DriveAccount, parent_id: str, name: str) -> str:
        key = self._web_key(acc)
        q = f"'{_q_escape(parent_id)}' in parents and title='{_q_escape(name)}' and mimeType='{FOLDER_MIME}' and trashed = false"
        resp = await asyncio.wait_for(
            self._client.get(
                f"{DRIVE_WEB_FILES_API}/files",
                params={"supportsTeamDrives": "true", "includeTeamDriveItems": "true", "q": q, "fields": "items(id,title)", "key": key},
                headers=self._web_headers(acc),
            ),
            timeout=45.0,
        )
        if resp.status_code in (401, 403):
            if _is_quota_error(resp.status_code, resp.text):
                raise DriveQuotaExceededError(acc.id, resp.text[:200])
            raise DriveAuthExpiredError(acc.id, "Drive web session expired")
        body = json.loads(resp.text.lstrip(")]}'\n") or "{}")
        match = next(iter(body.get("items") or []), None)
        if match:
            return str(match["id"])
        created = await asyncio.wait_for(
            self._client.post(
                f"{DRIVE_WEB_FILES_API}/files",
                params={"supportsTeamDrives": "true", "fields": "id,title", "key": key},
                headers=self._web_headers(acc),
                json={"title": name, "mimeType": FOLDER_MIME, "parents": [{"id": parent_id}]},
            ),
            timeout=45.0,
        )
        if created.status_code >= 400:
            raise RuntimeError(f"Drive web create folder error {created.status_code}: {created.text[:200]}")
        c_body = json.loads(created.text.lstrip(")]}'\n") or "{}")
        return str(c_body["id"])

    async def upload_file(
        self,
        acc: DriveAccount,
        local_path: Path,
        drive_relative_dir: str,
        *,
        remote_name: str | None = None,
        replace_existing: bool = False,
        target_folder_id: str = "",
        progress_cb: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")
        if getattr(acc, "provider", "drive") == "terabox":
            try:
                return await self._terabox.upload_file(
                    acc,
                    local_path,
                    drive_relative_dir,
                    remote_name=remote_name,
                    replace_existing=replace_existing,
                    progress_cb=progress_cb,
                )
            except TeraboxQuotaError as tb_q:
                raise DriveQuotaExceededError(acc.id, str(tb_q)) from tb_q
            except TeraboxFileSizeLimitError as tb_fs:
                raise DriveFileSizeLimitError(acc.id, str(tb_fs)) from tb_fs
            except TeraboxAuthError as tb_a:
                raise DriveAuthExpiredError(acc.id, str(tb_a)) from tb_a
        parent_id = str(target_folder_id).strip() or await self.ensure_folder_path(acc, drive_relative_dir)
        name = remote_name or local_path.name
        size = local_path.stat().st_size
        ext = Path(name).suffix.lower()
        explicit_video_mimes = {
            ".mkv": "video/x-matroska",
            ".mp4": "video/mp4",
            ".m4v": "video/x-m4v",
            ".ts": "video/mp2t",
            ".webm": "video/webm",
            ".flv": "video/x-flv",
            ".mov": "video/quicktime",
        }
        mime = explicit_video_mimes.get(ext) or mimetypes.guess_type(name)[0] or "application/octet-stream"

        if acc.authMode == "web_session":
            return await self._web_upload_file(acc, local_path, parent_id, name, mime, size, progress_cb)

        existing_id = ""
        if replace_existing:
            q = f"'{_q_escape(parent_id)}' in parents and name='{_q_escape(name)}' and trashed=false"
            list_resp = await self._oauth_request(
                acc,
                "GET",
                f"{DRIVE_API}/files",
                params={"q": q, "fields": "files(id,name)", "supportsAllDrives": "true", "includeItemsFromAllDrives": "true", "pageSize": "2"},
            )
            hit = next(iter(list_resp.json().get("files") or []), None)
            if hit:
                existing_id = str(hit["id"])

        meta_dict: dict[str, Any] = {"name": name}
        if not existing_id:
            meta_dict["parents"] = [parent_id]

        if size <= MULTIPART_MAX:
            boundary = f"ctbcap-drv-{int(time.time() * 1000)}"
            raw = await self._run_io(local_path.read_bytes)
            body = _multipart_body(boundary, meta_dict, mime, raw)
            method = "PATCH" if existing_id else "POST"
            url = f"{DRIVE_UPLOAD_API}/files/{existing_id}" if existing_id else f"{DRIVE_UPLOAD_API}/files"
            resp = await self._oauth_request(
                acc,
                method,
                url,
                params={"uploadType": "multipart", "fields": FIELDS, "supportsAllDrives": "true"},
                headers={"Content-Type": f"multipart/related; boundary={boundary}"},
                content=body,
            )
            if progress_cb:
                await progress_cb(size, size)
            data = resp.json()
            return {
                "fileId": data.get("id"),
                "name": data.get("name") or name,
                "size": int(data.get("size") or size),
                "driveFolderId": parent_id,
                "webViewLink": data.get("webViewLink") or f"https://drive.google.com/drive/folders/{parent_id}",
                "driveAccountId": acc.id,
                "driveAccountEmail": acc.email,
            }

        # Resumable upload (> 5MB)
        method = "PATCH" if existing_id else "POST"
        url = f"{DRIVE_UPLOAD_API}/files/{existing_id}" if existing_id else f"{DRIVE_UPLOAD_API}/files"
        init = await self._oauth_request(
            acc,
            method,
            url,
            params={"uploadType": "resumable", "fields": FIELDS, "supportsAllDrives": "true"},
            headers={
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": mime,
                "X-Upload-Content-Length": str(size),
            },
            content=json.dumps(meta_dict),
        )
        session_uri = init.headers.get("Location") or init.headers.get("location")
        if not session_uri:
            raise RuntimeError("Drive resumable session URI missing")

        chunk_sz = _pick_upload_chunk_size(size)
        chunk_timeout = 110.0 if chunk_sz >= UPLOAD_CHUNK_SIZE_LARGE else (75.0 if chunk_sz >= UPLOAD_CHUNK_SIZE_MEDIUM else 55.0)
        offset = 0
        with local_path.open("rb") as fh:
            while offset < size:
                data = await self._run_io(_read_at, fh, offset, min(chunk_sz, size - offset))
                if not data:
                    break
                end = offset + len(data) - 1
                for attempt in range(5):
                    token = await self._ensure_valid_token(acc)
                    try:
                        resp = await asyncio.wait_for(
                            self._client.put(
                                session_uri,
                                headers={
                                    "Authorization": f"Bearer {token}",
                                    "Content-Length": str(len(data)),
                                    "Content-Range": f"bytes {offset}-{end}/{size}",
                                },
                                content=data,
                            ),
                            timeout=chunk_timeout,
                        )
                    except (asyncio.TimeoutError, httpx.TransportError) as net_err:
                        probed, probed_json = await self._probe_resumable_status(acc, session_uri, size)
                        if probed_json is not None:
                            if progress_cb:
                                await progress_cb(size, size)
                            return {
                                "fileId": probed_json.get("id"),
                                "name": probed_json.get("name") or name,
                                "size": int(probed_json.get("size") or size),
                                "driveFolderId": parent_id,
                                "webViewLink": probed_json.get("webViewLink") or f"https://drive.google.com/drive/folders/{parent_id}",
                                "driveAccountId": acc.id,
                                "driveAccountEmail": acc.email,
                            }
                        if probed is not None and probed >= size:
                            if progress_cb:
                                await progress_cb(size, size)
                            return {
                                "fileId": "",
                                "name": name,
                                "size": size,
                                "driveFolderId": parent_id,
                                "webViewLink": f"https://drive.google.com/drive/folders/{parent_id}",
                                "driveAccountId": acc.id,
                                "driveAccountEmail": acc.email,
                            }
                        if probed is not None and probed > offset:
                            offset = probed
                            if progress_cb:
                                await progress_cb(min(offset, size), size)
                            break
                        if attempt < 4:
                            await asyncio.sleep(min(2 ** attempt, 4))
                            continue
                        raise RuntimeError(f"Drive chunk upload timeout/network error after retries: {net_err}") from net_err

                    if resp.status_code in (200, 201):
                        if progress_cb:
                            await progress_cb(size, size)
                        res_json = resp.json()
                        return {
                            "fileId": res_json.get("id"),
                            "name": res_json.get("name") or name,
                            "size": int(res_json.get("size") or size),
                            "driveFolderId": parent_id,
                            "webViewLink": res_json.get("webViewLink") or f"https://drive.google.com/drive/folders/{parent_id}",
                            "driveAccountId": acc.id,
                            "driveAccountEmail": acc.email,
                        }
                    if resp.status_code == 308:
                        rng = resp.headers.get("Range") or resp.headers.get("range") or ""
                        next_offset = int(rng.rsplit("-", 1)[1]) + 1 if "-" in rng else end + 1
                        if next_offset <= offset:
                            if attempt < 4:
                                await asyncio.sleep(1.0)
                                continue
                            raise RuntimeError(f"Drive resumable upload offset stalled at {offset}/{size}")
                        offset = next_offset
                        if progress_cb:
                            await progress_cb(offset, size)
                        break
                    if resp.status_code == 401 and attempt == 0:
                        await self._ensure_valid_token(acc, force=True)
                        continue
                    if resp.status_code == 401:
                        raise DriveAuthExpiredError(acc.id, "Drive OAuth 401 during chunk upload")
                    chunk_snip = resp.text[:500]
                    if _is_daily_upload_limit_immediate(resp.status_code, chunk_snip):
                        raise DriveDailyUploadLimitError(
                            acc.id,
                            f"Chạm giới hạn upload 750GB/ngày trên {acc.email or acc.id}: {chunk_snip[:200]}",
                        )
                    if _is_quota_error(resp.status_code, chunk_snip):
                        raise DriveQuotaExceededError(acc.id, f"Quota exceeded on {acc.email}: {chunk_snip[:200]}")
                    if _is_upload_rate_limit_403(resp.status_code, chunk_snip) and attempt >= 2:
                        raise DriveDailyUploadLimitError(
                            acc.id,
                            f"Hết hạn mức upload 750GB/ngày trên {acc.email or acc.id} (userRateLimitExceeded): {chunk_snip[:200]}",
                        )
                    if _is_transient_rate(resp.status_code, chunk_snip) and attempt < 4:
                        await asyncio.sleep(min(2 ** attempt, 4))
                        continue
                    raise RuntimeError(f"Drive chunk upload error HTTP {resp.status_code}: {resp.text[:300]}")
        raise RuntimeError("Drive resumable upload ended unexpectedly")

    async def _probe_resumable_status(self, acc: DriveAccount, session_uri: str, total_size: int) -> tuple[int | None, dict[str, Any] | None]:
        try:
            token = await self._ensure_valid_token(acc)
            resp = await asyncio.wait_for(
                self._client.put(
                    session_uri,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Length": "0",
                        "Content-Range": f"bytes */{total_size}",
                    },
                ),
                timeout=15.0,
            )
            if resp.status_code in (200, 201):
                try:
                    return total_size, resp.json()
                except Exception:
                    return total_size, None
            if resp.status_code == 308:
                rng = resp.headers.get("Range") or resp.headers.get("range") or ""
                return (int(rng.rsplit("-", 1)[1]) + 1 if "-" in rng else 0), None
        except Exception:
            return None, None
        return None, None

    async def _probe_resumable_offset(self, acc: DriveAccount, session_uri: str, total_size: int) -> int | None:
        probed, _ = await self._probe_resumable_status(acc, session_uri, total_size)
        return probed

    async def _web_upload_file(
        self,
        acc: DriveAccount,
        local_path: Path,
        parent_id: str,
        name: str,
        mime: str,
        size: int,
        progress_cb: Callable[[int, int], Awaitable[None]] | None,
    ) -> dict[str, Any]:
        key = self._web_key(acc)
        init_payload = json.dumps({"title": name, "mimeType": mime, "parents": [{"id": parent_id}]})
        init = await asyncio.wait_for(
            self._client.post(
                f"{DRIVE_WEB_UPLOAD_API}/files",
                params={"uploadType": "resumable", "supportsTeamDrives": "true", "key": key},
                headers=self._web_headers(acc, {
                    "content-type": "application/json",
                    "x-upload-content-type": mime,
                    "x-upload-content-length": str(size),
                }),
                content=init_payload,
            ),
            timeout=45.0,
        )
        if _is_daily_upload_limit_immediate(init.status_code, init.text) or _is_upload_rate_limit_403(init.status_code, init.text):
            raise DriveDailyUploadLimitError(acc.id, init.text[:200])
        if _is_quota_error(init.status_code, init.text):
            raise DriveQuotaExceededError(acc.id, init.text[:200])
        if init.status_code in (401, 403):
            raise DriveAuthExpiredError(acc.id, "Drive web session expired")
        if init.status_code >= 400:
            raise RuntimeError(f"Drive web init error HTTP {init.status_code}: {init.text[:200]}")
        session_uri = init.headers.get("Location") or init.headers.get("location")
        if not session_uri:
            raise RuntimeError("Drive web resumable session missing")

        chunk_sz = _pick_upload_chunk_size(size)
        chunk_timeout = 115.0 if chunk_sz >= UPLOAD_CHUNK_SIZE_LARGE else 65.0
        offset = 0
        with local_path.open("rb") as fh:
            while offset < size:
                data = await self._run_io(_read_at, fh, offset, min(chunk_sz, size - offset))
                if not data:
                    break
                end = offset + len(data) - 1
                for attempt in range(5):
                    try:
                        resp = await asyncio.wait_for(
                            self._client.put(
                                session_uri,
                                headers=self._web_headers(acc, {
                                    "content-length": str(len(data)),
                                    "content-range": f"bytes {offset}-{end}/{size}",
                                    "content-type": mime,
                                }),
                                content=data,
                            ),
                            timeout=chunk_timeout,
                        )
                    except (asyncio.TimeoutError, httpx.TransportError) as net_err:
                        if attempt < 4:
                            await asyncio.sleep(min(2 ** attempt, 4))
                            continue
                        raise RuntimeError(f"Drive web chunk upload timeout/network error: {net_err}") from net_err

                    if resp.status_code in (200, 201):
                        if progress_cb:
                            await progress_cb(size, size)
                        body = json.loads(resp.text.lstrip(")]}'\n") or "{}")
                        return {
                            "fileId": body.get("id") or "",
                            "name": body.get("title") or name,
                            "size": size,
                            "driveFolderId": parent_id,
                            "webViewLink": f"https://drive.google.com/drive/folders/{parent_id}",
                            "driveAccountId": acc.id,
                            "driveAccountEmail": acc.email,
                        }
                    if resp.status_code == 308:
                        rng = resp.headers.get("Range") or resp.headers.get("range") or ""
                        next_offset = int(rng.rsplit("-", 1)[1]) + 1 if "-" in rng else end + 1
                        if next_offset <= offset:
                            if attempt < 4:
                                await asyncio.sleep(1.0)
                                continue
                            raise RuntimeError(f"Drive web upload offset stalled at {offset}/{size}")
                        offset = next_offset
                        if progress_cb:
                            await progress_cb(offset, size)
                        break
                    if _is_daily_upload_limit_immediate(resp.status_code, resp.text) or _is_upload_rate_limit_403(resp.status_code, resp.text):
                        raise DriveDailyUploadLimitError(acc.id, resp.text[:200])
                    if _is_quota_error(resp.status_code, resp.text):
                        raise DriveQuotaExceededError(acc.id, resp.text[:200])
                    if resp.status_code == 401:
                        raise DriveAuthExpiredError(acc.id, "Drive web session expired")
                    if _is_transient_rate(resp.status_code, resp.text) and attempt < 4:
                        await asyncio.sleep(min(2 ** attempt, 4))
                        continue
                    raise RuntimeError(f"Drive web upload error HTTP {resp.status_code}: {resp.text[:200]}")
        raise RuntimeError("Drive web upload ended early")

    async def upload_with_failover(
        self,
        pool: DriveAccountPool,
        local_path: Path,
        drive_relative_dir: str,
        *,
        preferred_account_id: str = "",
        preferred_folder_id: str = "",
        preferred_folder_account_id: str = "",
        remote_name: str | None = None,
        replace_existing: bool = False,
        on_log: Callable[[str], None] | None = None,
        on_failover: Callable[[str, str, str], Awaitable[None]] | None = None,
        progress_cb: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """
        Upload a file using DriveAccountPool.
        Automatically switches to the next eligible Drive account on quota errors.
        """
        size = local_path.stat().st_size
        tried_ids: set[str] = set()
        current_pref = preferred_account_id

        while True:
            acc = pool.pick_account(required_bytes=size, preferred_id=current_pref, exclude_ids=tried_ids)
            if not acc and self.next_account_cb:
                extra = await self.next_account_cb(current_pref, size)
                if extra:
                    pool.sync_accounts(extra)
                    acc = pool.pick_account(required_bytes=size, preferred_id=current_pref, exclude_ids=tried_ids)
            if not acc:
                raise AllDriveAccountsExhaustedError(
                    "Tất cả tài khoản Google Drive trong Pool đã hết dung lượng hoặc hết hạn đăng nhập."
                )

            folder_acc_id = preferred_folder_account_id or preferred_account_id
            use_folder_id = preferred_folder_id if (preferred_folder_id and folder_acc_id and acc.id == folder_acc_id) else ""
            if on_log:
                slot = pool.account_slot_number(acc.id)
                prov = getattr(acc, "provider", "drive") or "drive"
                on_log(f"[Drive Pool] Đang upload {remote_name or local_path.name} -> #{slot} ({prov}: {acc.email or acc.displayName or acc.id})")
            try:
                res = await self.upload_file(
                    acc,
                    local_path,
                    drive_relative_dir,
                    remote_name=remote_name,
                    replace_existing=replace_existing,
                    target_folder_id=use_folder_id,
                    progress_cb=progress_cb,
                )
                pool.deduct_quota_estimate(acc.id, size)
                return res
            except DriveDailyUploadLimitError as d_err:
                tried_ids.add(acc.id)
                old_slot = pool.account_slot_number(acc.id)
                pool.mark_daily_upload_limit(acc.id)
                # Always pick next eligible account strictly in fixed sequential order (#1 -> #2 -> #3 -> ...)
                next_acc = pool.pick_account(required_bytes=size, preferred_id="", exclude_ids=tried_ids)
                next_slot = pool.account_slot_number(next_acc.id) if next_acc else 0
                if on_log:
                    next_desc = f"#{next_slot} ({next_acc.email or next_acc.id})" if next_acc else "hết tài khoản khả dụng"
                    on_log(
                        f"[Drive Pool] Tài khoản #{old_slot} ({acc.email or acc.id}) đã hết hạn mức upload 750GB/ngày ({d_err}). "
                        f"Chuyển theo thứ tự cố định sang {next_desc}..."
                    )
                if on_failover:
                    await on_failover(acc.id, next_acc.id if next_acc else "", "DAILY_LIMIT")
                current_pref = ""
            except DriveFileSizeLimitError as fs_err:
                tried_ids.add(acc.id)
                old_slot = pool.account_slot_number(acc.id)
                next_acc = pool.pick_account(required_bytes=size, preferred_id="", exclude_ids=tried_ids)
                next_slot = pool.account_slot_number(next_acc.id) if next_acc else 0
                if on_log:
                    next_desc = f"#{next_slot} ({next_acc.email or next_acc.id})" if next_acc else "hết tài khoản khả dụng"
                    on_log(
                        f"[Drive Pool] Tài khoản #{old_slot} ({acc.email or acc.id}) giới hạn dung lượng 1 file ({fs_err}). "
                        f"Chuyển sang {next_desc}..."
                    )
                if on_failover:
                    await on_failover(acc.id, next_acc.id if next_acc else "", "FILE_SIZE_LIMIT")
                current_pref = ""
            except DriveQuotaExceededError as q_err:
                tried_ids.add(acc.id)
                old_slot = pool.account_slot_number(acc.id)
                pool.mark_quota_full(acc.id)
                next_acc = pool.pick_account(required_bytes=size, preferred_id="", exclude_ids=tried_ids)
                next_slot = pool.account_slot_number(next_acc.id) if next_acc else 0
                if on_log:
                    next_desc = f"#{next_slot} ({next_acc.email or next_acc.id})" if next_acc else "hết tài khoản khả dụng"
                    on_log(
                        f"[Drive Pool] Tài khoản #{old_slot} ({acc.email or acc.id}) đã đầy dung lượng ({q_err}). "
                        f"Chuyển theo thứ tự cố định sang {next_desc}..."
                    )
                if on_failover:
                    await on_failover(acc.id, next_acc.id if next_acc else "", "QUOTA_FULL")
                current_pref = ""
            except DriveAuthExpiredError as a_err:
                tried_ids.add(acc.id)
                old_slot = pool.account_slot_number(acc.id)
                pool.mark_relogin_required(acc.id)
                next_acc = pool.pick_account(required_bytes=size, preferred_id="", exclude_ids=tried_ids)
                next_slot = pool.account_slot_number(next_acc.id) if next_acc else 0
                if on_log:
                    next_desc = f"#{next_slot} ({next_acc.email or next_acc.id})" if next_acc else "hết tài khoản khả dụng"
                    on_log(
                        f"[Drive Pool] Tài khoản #{old_slot} ({acc.email or acc.id}) hết phiên đăng nhập ({a_err}). "
                        f"Chuyển theo thứ tự cố định sang {next_desc}..."
                    )
                if on_failover:
                    await on_failover(acc.id, next_acc.id if next_acc else "", "RELOGIN_REQUIRED")
                current_pref = ""

    async def list_manifest_files(self, acc: DriveAccount, *, page_size: int = 100) -> list[dict[str, Any]]:
        if getattr(acc, "provider", "drive") == "terabox":
            return await self._terabox.list_manifest_files(acc)
        if acc.authMode == "web_session":
            key = self._web_key(acc)
            q = "title='_session_manifest.json' and trashed = false"
            resp = await self._client.get(
                f"{DRIVE_WEB_FILES_API}/files",
                params={"supportsTeamDrives": "true", "includeTeamDriveItems": "true", "q": q, "fields": "items(id,title,parents,modifiedDate,fileSize)", "key": key},
                headers=self._web_headers(acc),
            )
            if resp.status_code >= 400:
                return []
            body = json.loads(resp.text.lstrip(")]}'\n") or "{}")
            return [
                {
                    "id": str(it.get("id") or ""),
                    "name": str(it.get("title") or "_session_manifest.json"),
                    "parents": [str(p.get("id") or "") for p in (it.get("parents") or []) if p.get("id")],
                    "modifiedTime": it.get("modifiedDate") or "",
                }
                for it in (body.get("items") or [])
                if it.get("id")
            ]

        resp = await self._oauth_request(
            acc,
            "GET",
            f"{DRIVE_API}/files",
            params={
                "q": "name='_session_manifest.json' and trashed=false",
                "fields": "files(id,name,parents,modifiedTime,size)",
                "orderBy": "modifiedTime desc",
                "pageSize": str(page_size),
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            },
        )
        return list(resp.json().get("files") or [])

    async def read_json_file(self, acc: DriveAccount, file_id: str) -> dict[str, Any]:
        if getattr(acc, "provider", "drive") == "terabox":
            return await self._terabox.read_json_file(acc, file_id)
        if acc.authMode == "web_session":
            key = self._web_key(acc)
            resp = await self._client.get(
                f"{DRIVE_WEB_FILES_API}/files/{file_id}",
                params={"alt": "media", "supportsTeamDrives": "true", "key": key},
                headers=self._web_headers(acc),
            )
            resp.raise_for_status()
            return json.loads(resp.text)

        resp = await self._oauth_request(
            acc,
            "GET",
            f"{DRIVE_API}/files/{file_id}",
            params={"alt": "media", "supportsAllDrives": "true"},
        )
        return resp.json()

    async def download_file(
        self,
        acc: DriveAccount,
        file_id: str,
        dest_path: Path,
        *,
        progress_cb: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> Path:
        if getattr(acc, "provider", "drive") == "terabox":
            return await self._terabox.download_file(acc, file_id, dest_path, progress_cb=progress_cb)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
        url = (
            f"{DRIVE_WEB_FILES_API}/files/{file_id}"
            if acc.authMode == "web_session"
            else f"{DRIVE_API}/files/{file_id}"
        )
        params = (
            {"alt": "media", "supportsTeamDrives": "true", "key": self._web_key(acc)}
            if acc.authMode == "web_session"
            else {"alt": "media", "supportsAllDrives": "true"}
        )

        need_refresh = False
        for attempt in range(4):
            headers = (
                self._web_headers(acc)
                if acc.authMode == "web_session"
                else {"Authorization": f"Bearer {await self._ensure_valid_token(acc, force=need_refresh)}"}
            )
            need_refresh = False
            try:
                async with self._client.stream("GET", url, params=params, headers=headers) as resp:
                    if resp.status_code == 401 and acc.authMode != "web_session" and attempt == 0:
                        need_refresh = True
                        continue
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                        await asyncio.sleep(min(2 ** attempt, 8))
                        continue
                    if resp.status_code == 404:
                        body = (await resp.aread()).decode("utf-8", errors="ignore")
                        raise DrivePartMissingError(file_id, f"Drive download HTTP 404: {body[:200]}")
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="ignore")
                        raise RuntimeError(f"Drive download HTTP {resp.status_code}: {body[:250]}")

                    ctype = str(resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                    is_media_ext = dest_path.suffix.lower() in {".mkv", ".mp4", ".ts", ".webm", ".flv", ".mov", ".m4v"}
                    if is_media_ext and ctype in {"text/html", "application/json", "text/plain", "application/xhtml+xml"}:
                        body = (await resp.aread()).decode("utf-8", errors="ignore")
                        raise RuntimeError(f"Drive download returned non-media {ctype}: {body[:200]}")

                    total = int(resp.headers.get("content-length") or 0)
                    done = 0
                    first_chunk_checked = False
                    fh = await self._run_io(lambda: tmp_path.open("wb", buffering=4 * 1024 * 1024))
                    try:
                        async for chunk in resp.aiter_bytes(chunk_size=2 * 1024 * 1024):
                            if not chunk:
                                continue
                            if is_media_ext and not first_chunk_checked:
                                first_chunk_checked = True
                                head = chunk.lstrip()[:64].lower()
                                if (
                                    head.startswith(b"<!doctype html")
                                    or head.startswith(b"<html")
                                    or head.startswith(b")]}'")
                                    or (head.startswith(b"{") and b'"error"' in chunk[:512].lower())
                                ):
                                    snippet = chunk[:200].decode("utf-8", errors="ignore")
                                    raise RuntimeError(f"Drive download returned HTML/JSON instead of media: {snippet}")
                            await self._run_io(fh.write, chunk)
                            done += len(chunk)
                            if progress_cb:
                                await progress_cb(done, total)
                    finally:
                        await self._run_io(fh.close)
                    if done <= 0:
                        raise RuntimeError(f"Drive download returned empty 0-byte response ({file_id})")
                    if total > 0 and done < total:
                        raise RuntimeError(f"Drive download truncated ({done}/{total} bytes) for {file_id}")
                    tmp_path.replace(dest_path)
                    return dest_path
            except DrivePartMissingError:
                tmp_path.unlink(missing_ok=True)
                raise
            except Exception:
                tmp_path.unlink(missing_ok=True)
                if attempt >= 3:
                    raise
                await asyncio.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"Không thể tải file {file_id} từ Drive")

    async def delete_file(self, acc: DriveAccount, file_id: str) -> bool:
        if not file_id:
            return False
        if getattr(acc, "provider", "drive") == "terabox":
            try:
                return await self._terabox.delete_file(acc, file_id)
            except Exception:
                return False
        try:
            if acc.authMode == "web_session":
                resp = await self._client.delete(
                    f"{DRIVE_WEB_FILES_API}/files/{file_id}",
                    params={"supportsTeamDrives": "true", "key": self._web_key(acc)},
                    headers=self._web_headers(acc),
                )
                return resp.status_code < 400
            resp = await self._oauth_request(
                acc,
                "DELETE",
                f"{DRIVE_API}/files/{file_id}",
                params={"supportsAllDrives": "true"},
            )
            return resp.status_code < 400
        except Exception:
            return False

    async def trash_file(self, acc: DriveAccount, file_id: str) -> bool:
        if not file_id:
            return False
        try:
            if acc.authMode == "web_session":
                resp = await self._client.post(
                    f"{DRIVE_WEB_FILES_API}/files/{file_id}/trash",
                    params={"supportsTeamDrives": "true", "key": self._web_key(acc)},
                    headers=self._web_headers(acc),
                )
                return resp.status_code < 400
            resp = await self._oauth_request(
                acc,
                "PATCH",
                f"{DRIVE_API}/files/{file_id}",
                params={"supportsAllDrives": "true"},
                json={"trashed": True},
            )
            return resp.status_code < 400
        except Exception:
            return False

    async def get_file_parents(self, acc: DriveAccount, file_id: str) -> list[str]:
        if not file_id:
            return []
        if getattr(acc, "provider", "drive") == "terabox":
            norm = "/" + str(file_id).strip("/")
            parent = norm.rsplit("/", 1)[0] or "/"
            return [parent] if norm != "/" else []
        try:
            if acc.authMode == "web_session":
                key = self._web_key(acc)
                resp = await self._client.get(
                    f"{DRIVE_WEB_FILES_API}/files/{file_id}",
                    params={"supportsTeamDrives": "true", "fields": "id,parents,labels(trashed)", "key": key},
                    headers=self._web_headers(acc),
                )
                if resp.status_code >= 400:
                    return []
                body = json.loads(resp.text.lstrip(")]}'\n") or "{}")
                if (body.get("labels") or {}).get("trashed"):
                    return []
                return [str(p.get("id") or "") for p in (body.get("parents") or []) if p.get("id")]
            resp = await self._oauth_request(
                acc,
                "GET",
                f"{DRIVE_API}/files/{file_id}",
                params={"fields": "id,parents,trashed", "supportsAllDrives": "true"},
            )
            data = resp.json()
            if data.get("trashed"):
                return []
            return [str(p) for p in (data.get("parents") or []) if p]
        except Exception:
            return []

    def invalidate_folder_cache(self, folder_id: str = "") -> None:
        if not folder_id:
            self._folder_cache.clear()
            return
        stale = [k for k, v in self._folder_cache.items() if v == folder_id or k[1] == folder_id]
        for k in stale:
            self._folder_cache.pop(k, None)

    async def find_all_existing_folder_paths(self, acc: DriveAccount, relative_dir: str, root_id: str = "root") -> list[str]:
        """Read-only folder path lookup returning all matching leaf folder IDs without creating missing folders."""
        if getattr(acc, "provider", "drive") == "terabox":
            return await self._terabox.find_existing_folder_path(acc, relative_dir)
        parts = [p for p in str(relative_dir or "").replace("\\", "/").strip("/").split("/") if p and p not in {".", ".."}]
        if not parts:
            return []
        current_parents = [root_id or "root"]
        for part in parts:
            next_parents: list[str] = []
            for current in current_parents:
                if acc.authMode == "web_session":
                    key = self._web_key(acc)
                    q = f"'{_q_escape(current)}' in parents and title='{_q_escape(part)}' and mimeType='{FOLDER_MIME}' and trashed = false"
                    resp = await self._client.get(
                        f"{DRIVE_WEB_FILES_API}/files",
                        params={"supportsTeamDrives": "true", "includeTeamDriveItems": "true", "q": q, "fields": "items(id,title)", "key": key},
                        headers=self._web_headers(acc),
                    )
                    if resp.status_code >= 400:
                        continue
                    body = json.loads(resp.text.lstrip(")]}'\n") or "{}")
                    for hit in (body.get("items") or []):
                        if hit.get("id") and str(hit["id"]) not in next_parents:
                            next_parents.append(str(hit["id"]))
                else:
                    q = f"'{_q_escape(current)}' in parents and name='{_q_escape(part)}' and mimeType='{FOLDER_MIME}' and trashed=false"
                    try:
                        resp = await self._oauth_request(
                            acc,
                            "GET",
                            f"{DRIVE_API}/files",
                            params={"q": q, "fields": "files(id,name)", "supportsAllDrives": "true", "includeItemsFromAllDrives": "true", "pageSize": "10"},
                        )
                    except Exception:
                        continue
                    for hit in (resp.json().get("files") or []):
                        if hit.get("id") and str(hit["id"]) not in next_parents:
                            next_parents.append(str(hit["id"]))
            if not next_parents:
                return []
            current_parents = next_parents
        return current_parents

    async def find_existing_folder_path(self, acc: DriveAccount, relative_dir: str, root_id: str = "root") -> str | None:
        """Read-only folder path lookup without creating missing folders."""
        found = await self.find_all_existing_folder_paths(acc, relative_dir, root_id=root_id)
        return found[0] if found else None

    async def find_folder_by_name(self, acc: DriveAccount, folder_name: str) -> list[dict[str, Any]]:
        if getattr(acc, "provider", "drive") == "terabox":
            return []
        clean_name = str(folder_name or "").strip()
        if not clean_name:
            return []
        try:
            if acc.authMode == "web_session":
                key = self._web_key(acc)
                q = f"title='{_q_escape(clean_name)}' and mimeType='{FOLDER_MIME}' and trashed = false"
                resp = await self._client.get(
                    f"{DRIVE_WEB_FILES_API}/files",
                    params={"supportsTeamDrives": "true", "includeTeamDriveItems": "true", "q": q, "fields": "items(id,title,parents)", "key": key},
                    headers=self._web_headers(acc),
                )
                if resp.status_code >= 400:
                    return []
                body = json.loads(resp.text.lstrip(")]}'\n") or "{}")
                return [
                    {
                        "id": str(it["id"]),
                        "name": str(it.get("title") or clean_name),
                        "parents": [str(p.get("id") or "") for p in (it.get("parents") or []) if p.get("id")],
                    }
                    for it in (body.get("items") or [])
                    if it.get("id")
                ]
            q = f"name='{_q_escape(clean_name)}' and mimeType='{FOLDER_MIME}' and trashed=false"
            resp = await self._oauth_request(
                acc,
                "GET",
                f"{DRIVE_API}/files",
                params={"q": q, "fields": "files(id,name,parents)", "supportsAllDrives": "true", "includeItemsFromAllDrives": "true", "pageSize": "10"},
            )
            return list(resp.json().get("files") or [])
        except Exception:
            return []

    async def _list_files_in_folder_checked(self, acc: DriveAccount, folder_id: str) -> tuple[bool, list[dict[str, Any]]]:
        """
        Return (scan_succeeded, files) for non-trashed items in `folder_id`, supporting pagination up to 5000 items.
        Respects monkeypatched `self.list_files_in_folder` in unit tests.
        """
        if not folder_id:
            return False, []
        if getattr(self.list_files_in_folder, "__func__", None) is not DriveUploader.list_files_in_folder:
            try:
                res = await self.list_files_in_folder(acc, folder_id)
                return True, list(res or [])
            except Exception:
                return False, []
        if getattr(acc, "provider", "drive") == "terabox":
            return await self._terabox.list_files_in_folder(acc, folder_id)
        try:
            out: list[dict[str, Any]] = []
            page_token = ""
            if acc.authMode == "web_session":
                key = self._web_key(acc)
                q = f"'{_q_escape(folder_id)}' in parents and trashed = false"
                for _ in range(10):
                    params: dict[str, str] = {
                        "supportsTeamDrives": "true",
                        "includeTeamDriveItems": "true",
                        "q": q,
                        "fields": "nextPageToken,items(id,title,fileSize,mimeType)",
                        "maxResults": "500",
                        "key": key,
                    }
                    if page_token:
                        params["pageToken"] = page_token
                    resp = await self._client.get(
                        f"{DRIVE_WEB_FILES_API}/files",
                        params=params,
                        headers=self._web_headers(acc),
                    )
                    if resp.status_code == 404:
                        return True, []
                    if resp.status_code >= 400:
                        return False, []
                    body = json.loads(resp.text.lstrip(")]}'\n") or "{}")
                    for it in (body.get("items") or []):
                        if it.get("id"):
                            out.append({
                                "id": str(it["id"]),
                                "name": str(it.get("title") or ""),
                                "size": int(it.get("fileSize") or 0),
                                "mimeType": str(it.get("mimeType") or ""),
                            })
                    page_token = str(body.get("nextPageToken") or "")
                    if not page_token:
                        break
                return True, out

            q = f"'{_q_escape(folder_id)}' in parents and trashed=false"
            for _ in range(10):
                params = {
                    "q": q,
                    "fields": "nextPageToken,files(id,name,size,mimeType)",
                    "supportsAllDrives": "true",
                    "includeItemsFromAllDrives": "true",
                    "pageSize": "500",
                }
                if page_token:
                    params["pageToken"] = page_token
                resp = await self._oauth_request(
                    acc,
                    "GET",
                    f"{DRIVE_API}/files",
                    params=params,
                )
                body = resp.json()
                for f in (body.get("files") or []):
                    if f.get("id"):
                        out.append({
                            "id": str(f["id"]),
                            "name": str(f.get("name") or ""),
                            "size": int(f.get("size") or 0),
                            "mimeType": str(f.get("mimeType") or ""),
                        })
                page_token = str(body.get("nextPageToken") or "")
                if not page_token:
                    break
            return True, out
        except Exception as exc:
            if "404" in str(exc):
                return True, []
            return False, []

    async def list_files_in_folder(self, acc: DriveAccount, folder_id: str) -> list[dict[str, Any]]:
        _, files = await self._list_files_in_folder_checked(acc, folder_id)
        return files

    async def find_file_across_accounts(
        self,
        pool: DriveAccountPool,
        file_name: str,
        *,
        preferred_account_id: str = "",
    ) -> tuple[DriveAccount, dict[str, Any]] | None:
        clean_name = str(file_name or "").strip()
        if not clean_name:
            return None
        accounts = [a for a in pool.accounts.values() if a.status != "RELOGIN_REQUIRED"]
        if preferred_account_id and preferred_account_id in pool.accounts:
            pref = pool.accounts[preferred_account_id]
            accounts = [pref] + [a for a in accounts if a.id != preferred_account_id]

        for acc in accounts:
            try:
                if acc.authMode == "web_session":
                    key = self._web_key(acc)
                    q = f"title='{_q_escape(clean_name)}' and trashed = false"
                    resp = await self._client.get(
                        f"{DRIVE_WEB_FILES_API}/files",
                        params={"supportsTeamDrives": "true", "includeTeamDriveItems": "true", "q": q, "fields": "items(id,title,fileSize,parents)", "key": key},
                        headers=self._web_headers(acc),
                    )
                    if resp.status_code >= 400:
                        continue
                    body = json.loads(resp.text.lstrip(")]}'\n") or "{}")
                    hit = next(iter(body.get("items") or []), None)
                    if hit and hit.get("id"):
                        parents = [str(p.get("id") or "") for p in (hit.get("parents") or []) if p.get("id")]
                        return acc, {
                            "id": str(hit["id"]),
                            "name": str(hit.get("title") or clean_name),
                            "size": int(hit.get("fileSize") or 0),
                            "driveFolderId": parents[0] if parents else "",
                        }
                else:
                    q = f"name='{_q_escape(clean_name)}' and trashed=false"
                    resp = await self._oauth_request(
                        acc,
                        "GET",
                        f"{DRIVE_API}/files",
                        params={"q": q, "fields": "files(id,name,size,parents)", "supportsAllDrives": "true", "includeItemsFromAllDrives": "true", "pageSize": "5"},
                    )
                    hit = next(iter(resp.json().get("files") or []), None)
                    if hit and hit.get("id"):
                        parents = list(hit.get("parents") or [])
                        return acc, {
                            "id": str(hit["id"]),
                            "name": str(hit.get("name") or clean_name),
                            "size": int(hit.get("size") or 0),
                            "driveFolderId": str(parents[0]) if parents else "",
                        }
            except Exception:
                continue
        return None

    async def delete_folder_tree(self, acc: DriveAccount, folder_id: str) -> bool:
        """Completely delete a session part folder (and all its child part/manifest files) on Google Drive."""
        if not folder_id:
            return False
        if await self.delete_file(acc, folder_id):
            self.invalidate_folder_cache(folder_id)
            return True
        # Fallback 1: delete children concurrently (parts, manifest, nested items), then delete the folder
        children = await self.list_files_in_folder(acc, folder_id)
        del_sem = asyncio.Semaphore(8)

        async def _del_child(ch_item: dict[str, Any]) -> None:
            cid = str(ch_item.get("id") or "")
            if not cid:
                return
            async with del_sem:
                if not await self.delete_file(acc, cid):
                    await self.trash_file(acc, cid)

        if children:
            await asyncio.gather(*(_del_child(ch) for ch in children))
        ok = await self.delete_file(acc, folder_id)
        if not ok:
            # Fallback 2: if Drive permissions forbid permanent DELETE (e.g. Shared Drive role), move folder to Trash
            ok = await self.trash_file(acc, folder_id)
        if ok:
            self.invalidate_folder_cache(folder_id)
        return ok

    @staticmethod
    def _extract_part_index(file_name: str, fallback_idx: int = 0) -> int:
        m = re.search(r"_part(\d+)", str(file_name or ""), re.IGNORECASE)
        if m:
            return int(m.group(1))
        return int(fallback_idx or 0)

    @staticmethod
    def parent_relative_dir(drive_relative_dir: str, root_folder: str = "CtbCap_Recordings", username: str = "") -> str:
        clean = str(drive_relative_dir or "").replace("\\", "/").strip("/")
        segments = [s for s in clean.split("/") if s and s not in {".", ".."}]
        if len(segments) >= 2:
            return "/".join(segments[:-1])
        if username:
            return f"{root_folder}/{username}"
        return clean or root_folder

    async def discover_session_parts_across_accounts(
        self,
        pool: DriveAccountPool,
        *,
        drive_relative_dir: str = "",
        folder_name: str = "",
        username: str = "",
        known_parts: list[dict[str, Any]] | None = None,
        known_folders_by_account: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """
        Scan ALL accounts in DriveAccountPool (including QUOTA_FULL accounts) to:
        1. Find all video part files belonging to this session across every account.
        2. Collect every (DriveAccount, part_folder_id) so the part folders can be completely deleted after merge.
        3. Identify the primary Drive account & parent directory ('chỗ có folder part gốc') where the merged video belongs.
        """
        clean_rel = str(drive_relative_dir or "").replace("\\", "/").strip("/")
        derived_folder_name = str(folder_name or (clean_rel.rsplit("/", 1)[-1] if "/" in clean_rel else clean_rel)).strip()
        parent_rel = self.parent_relative_dir(clean_rel, username=username)

        part_folders_map: dict[tuple[str, str], tuple[DriveAccount, str]] = {}
        known_by_key: dict[str, dict[str, Any]] = {}
        live_parts_by_key: dict[str, dict[str, Any]] = {}
        authoritative_live_folders: set[tuple[str, str]] = set()
        missing_manifest_parts: list[dict[str, Any]] = []

        # Seed known folder IDs first
        for aid, fid in (known_folders_by_account or {}).items():
            acc_obj = pool.accounts.get(str(aid))
            if acc_obj and fid:
                part_folders_map[(acc_obj.id, str(fid))] = (acc_obj, str(fid))

        # Collect known parts from manifest / caller as hints (reconciled against live non-trashed Drive folders below)
        for idx_pos, kp in enumerate(known_parts or [], start=1):
            if not isinstance(kp, dict):
                continue
            fname = str(kp.get("fileName") or kp.get("name") or "").strip()
            fid = str(kp.get("fileId") or "").strip()
            p_idx = self._extract_part_index(fname, int(kp.get("index") or idx_pos))
            aid = str(kp.get("driveAccountId") or "").strip()
            dfid = str(kp.get("driveFolderId") or "").strip()
            if aid and dfid and aid in pool.accounts:
                part_folders_map[(aid, dfid)] = (pool.accounts[aid], dfid)
            key = fname.lower() if fname else f"id:{fid or idx_pos}"
            known_by_key[key] = {
                "index": p_idx,
                "fileName": fname or f"part{p_idx:03d}.mkv",
                "fileId": fid,
                "size": int(kp.get("size") or 0),
                "driveFolderId": dfid,
                "driveAccountId": aid,
                "driveAccountEmail": str(kp.get("driveAccountEmail") or (pool.accounts[aid].email if aid in pool.accounts else "")),
            }

        # Live-scan every Drive account in the pool IN PARALLEL for this session's part folder (trashed=false ground truth)
        video_ext_re = re.compile(r"\.(mkv|mp4|ts|flv|webm)$", re.IGNORECASE)
        eligible_accounts = [a for a in pool.accounts.values() if a.status != "RELOGIN_REQUIRED"]
        folder_parents_map: dict[tuple[str, str], str] = {}
        known_account_ids = {str(v.get("driveAccountId") or "") for v in known_by_key.values() if v.get("driveAccountId")}
        scan_sem = asyncio.Semaphore(8)

        async def _scan_one_account(acc: DriveAccount) -> list[tuple[str, str, bool, list[dict[str, Any]]]]:
            async with scan_sem:
                candidate_folder_ids: list[str] = [
                    fid for (a_id, fid) in list(part_folders_map.keys()) if a_id == acc.id
                ]
                local_parents: dict[str, str] = {}
                # Fast 1-RTT lookup by unique session folder name (also returns parents in the same response!)
                if derived_folder_name:
                    matches = await self.find_folder_by_name(acc, derived_folder_name)
                    for m_it in matches:
                        mfid = str(m_it.get("id") or "")
                        if mfid:
                            mparents = [str(p) for p in (m_it.get("parents") or []) if p]
                            if mparents:
                                local_parents[mfid] = mparents[0]
                            if mfid not in candidate_folder_ids:
                                candidate_folder_ids.append(mfid)
                # Only fall back to multi-hop path traversal when name lookup found nothing on this account
                if clean_rel and not candidate_folder_ids:
                    for found_fid in await self.find_all_existing_folder_paths(acc, clean_rel):
                        if found_fid and found_fid not in candidate_folder_ids:
                            candidate_folder_ids.append(found_fid)

                if not candidate_folder_ids:
                    return []

                async def _inspect_folder(fid: str) -> tuple[str, str, bool, list[dict[str, Any]]]:
                    parent_id = local_parents.get(fid, "")
                    if not parent_id:
                        f_parents = await self.get_file_parents(acc, fid)
                        if f_parents:
                            parent_id = f_parents[0]
                    scan_ok, files = await self._list_files_in_folder_checked(acc, fid)
                    return fid, parent_id, scan_ok, files

                return list(await asyncio.gather(*(_inspect_folder(fid) for fid in candidate_folder_ids)))

        per_acc_results = await asyncio.gather(*(_scan_one_account(acc) for acc in eligible_accounts))
        for acc, folder_entries in zip(eligible_accounts, per_acc_results):
            for fid, parent_id, scan_ok, files in folder_entries:
                part_folders_map[(acc.id, fid)] = (acc, fid)
                if parent_id:
                    folder_parents_map[(acc.id, fid)] = parent_id
                if scan_ok:
                    authoritative_live_folders.add((acc.id, fid))
                for f in files:
                    fname = str(f.get("name") or "").strip()
                    if not fname or fname.startswith("_") or not video_ext_re.search(fname):
                        continue
                    if re.search(r"_FULL\.(mp4|mkv)$", fname, re.IGNORECASE) or fname.lower() in {
                        f"{derived_folder_name.lower()}.mkv",
                        f"{derived_folder_name.lower()}.mp4",
                    }:
                        continue
                    p_idx = self._extract_part_index(fname, 0)
                    key = fname.lower()
                    prev_entry = live_parts_by_key.get(key) or known_by_key.get(key)
                    live_parts_by_key[key] = {
                        "index": p_idx or (prev_entry["index"] if prev_entry else 0),
                        "fileName": fname,
                        "fileId": str(f["id"]),
                        "size": int(f.get("size") or (prev_entry["size"] if prev_entry else 0)),
                        "driveFolderId": fid,
                        "driveAccountId": acc.id,
                        "driveAccountEmail": acc.email,
                    }

        # Reconcile manifest `known_parts` against live Drive folders:
        # - If live folder listing(s) succeeded, any manifest part missing from its scanned folder (deleted/trashed by user)
        #   MUST be pruned so we never resurrect trashed bad parts or crash with HTTP 404!
        parts_by_key: dict[str, dict[str, Any]] = dict(live_parts_by_key)
        if authoritative_live_folders:
            for key, kp in known_by_key.items():
                if key in parts_by_key:
                    continue
                kp_acc = str(kp.get("driveAccountId") or "")
                kp_fld = str(kp.get("driveFolderId") or "")
                if kp_acc and kp_fld and (kp_acc, kp_fld) in authoritative_live_folders:
                    missing_manifest_parts.append(kp)
                    continue
                # Manifest entry had no folderId (or spilled to an unscanned folder): verify via non-trashed search
                found = (
                    await self.find_file_across_accounts(pool, kp["fileName"], preferred_account_id=kp_acc)
                    if kp.get("fileName")
                    else None
                )
                if found:
                    f_acc, f_meta = found
                    resolved_item = {
                        **kp,
                        "fileId": str(f_meta["id"]),
                        "driveAccountId": f_acc.id,
                        "driveAccountEmail": f_acc.email,
                        "size": int(f_meta.get("size") or kp.get("size") or 0),
                    }
                    if f_meta.get("driveFolderId"):
                        resolved_item["driveFolderId"] = str(f_meta["driveFolderId"])
                        part_folders_map[(f_acc.id, resolved_item["driveFolderId"])] = (f_acc, resolved_item["driveFolderId"])
                        if (f_acc.id, resolved_item["driveFolderId"]) not in folder_parents_map:
                            f_parents = await self.get_file_parents(f_acc, resolved_item["driveFolderId"])
                            if f_parents:
                                folder_parents_map[(f_acc.id, resolved_item["driveFolderId"])] = f_parents[0]
                    parts_by_key[key] = resolved_item
                else:
                    missing_manifest_parts.append(kp)
        else:
            # Fallback when folder listing was unavailable (e.g. flat files without folder or offline mock tests)
            parts_by_key = dict(known_by_key)
            for key, item in list(parts_by_key.items()):
                need_lookup = (not item.get("fileId")) or (item.get("driveAccountId") not in pool.accounts)
                if need_lookup and item.get("fileName"):
                    found = await self.find_file_across_accounts(
                        pool,
                        item["fileName"],
                        preferred_account_id=str(item.get("driveAccountId") or ""),
                    )
                    if found:
                        f_acc, f_meta = found
                        item["fileId"] = str(f_meta["id"])
                        item["driveAccountId"] = f_acc.id
                        item["driveAccountEmail"] = f_acc.email
                        if f_meta.get("size"):
                            item["size"] = int(f_meta["size"])
                        if f_meta.get("driveFolderId"):
                            item["driveFolderId"] = str(f_meta["driveFolderId"])
                            part_folders_map[(f_acc.id, item["driveFolderId"])] = (f_acc, item["driveFolderId"])
                            if (f_acc.id, item["driveFolderId"]) not in folder_parents_map:
                                f_parents = await self.get_file_parents(f_acc, item["driveFolderId"])
                                if f_parents:
                                    folder_parents_map[(f_acc.id, item["driveFolderId"])] = f_parents[0]

        sorted_parts = sorted(
            parts_by_key.values(),
            key=lambda p: (int(p.get("index") or 999999), str(p.get("fileName") or "")),
        )

        # Primary account = account holding the earliest part (part001 / original part folder)
        primary_acc_id = ""
        primary_part_folder_id = ""
        for p in sorted_parts:
            aid = str(p.get("driveAccountId") or "")
            if aid and aid in pool.accounts:
                primary_acc_id = aid
                primary_part_folder_id = str(p.get("driveFolderId") or "")
                break
        if not primary_acc_id and part_folders_map:
            first_acc, first_fid = next(iter(part_folders_map.values()))
            primary_acc_id = first_acc.id
            primary_part_folder_id = first_fid

        primary_parent_folder_id = ""
        if primary_acc_id:
            if primary_part_folder_id and (primary_acc_id, primary_part_folder_id) in folder_parents_map:
                primary_parent_folder_id = folder_parents_map[(primary_acc_id, primary_part_folder_id)]
            else:
                for (aid, fid), pfid in folder_parents_map.items():
                    if aid == primary_acc_id and pfid:
                        primary_parent_folder_id = pfid
                        break

        return {
            "parts": sorted_parts,
            "missingManifestParts": sorted(
                missing_manifest_parts,
                key=lambda p: (int(p.get("index") or 999999), str(p.get("fileName") or "")),
            ),
            "partFolders": list(part_folders_map.values()),
            "primaryAccountId": primary_acc_id,
            "primaryParentFolderId": primary_parent_folder_id,
            "parentRelativeDir": parent_rel,
            "folderName": derived_folder_name,
        }

    async def scan_sessions(self, pool: DriveAccountPool) -> list[dict[str, Any]]:
        sessions_by_id: dict[str, dict[str, Any]] = {}
        for acc in list(pool.accounts.values()):
            if acc.status == "RELOGIN_REQUIRED":
                continue
            try:
                files = await self.list_manifest_files(acc)
            except Exception:
                continue
            for mf in files:
                fid = str(mf.get("id") or "")
                if not fid:
                    continue
                try:
                    data = await self.read_json_file(acc, fid)
                except Exception:
                    continue
                sid = str(data.get("session_id") or data.get("sessionId") or "")
                if not sid:
                    continue
                uploaded = list(data.get("uploaded_parts") or data.get("uploadedParts") or [])
                parts_meta = list(data.get("parts") or [])
                size_by_name = {str(p.get("fileName") or ""): int(p.get("size") or 0) for p in parts_meta}
                norm_parts: list[dict[str, Any]] = []
                for up in uploaded:
                    fname = str(up.get("fileName") or up.get("name") or "")
                    norm_parts.append({
                        "index": int(up.get("index") or 0),
                        "fileName": fname,
                        "fileId": str(up.get("fileId") or ""),
                        "size": int(up.get("size") or size_by_name.get(fname, 0)),
                        "driveFolderId": str(up.get("driveFolderId") or ""),
                        "driveAccountId": str(up.get("driveAccountId") or acc.id),
                        "driveAccountEmail": str(up.get("driveAccountEmail") or acc.email),
                    })
                norm_parts.sort(key=lambda x: (x["index"], x["fileName"]))
                merged_full = data.get("merged_full_file") or data.get("mergedFullFile")
                active_fid = (
                    (data.get("drive_folders_by_account") or {}).get(data.get("active_drive_account_id") or "")
                    or (norm_parts[-1]["driveFolderId"] if norm_parts else "")
                )
                candidate = {
                    "sessionId": sid,
                    "username": str(data.get("username") or ""),
                    "platform": str(data.get("platform") or "stripchat"),
                    "folderName": str(data.get("folder_name") or data.get("folderName") or ""),
                    "driveRelativeDir": str(data.get("drive_relative_dir") or data.get("driveRelativeDir") or ""),
                    "qualityLabel": str(data.get("quality_label") or data.get("qualityLabel") or "Auto"),
                    "status": str(data.get("status") or ""),
                    "startedAt": float(data.get("started_at") or data.get("startedAt") or 0),
                    "lastActivityAt": float(data.get("last_activity_at") or data.get("lastActivityAt") or 0),
                    "parts": norm_parts,
                    "partCount": len(norm_parts),
                    "totalSizeBytes": sum(p["size"] for p in norm_parts),
                    "mergedFullFile": merged_full,
                    "provider": getattr(acc, "provider", "drive"),
                    "driveAccountId": str(data.get("active_drive_account_id") or acc.id),
                    "driveAccountEmail": str(data.get("active_drive_email") or acc.email),
                    "driveFolderUrl": (
                        f"{(acc.regionHost or 'https://www.terabox.com').rstrip('/')}/main?category=all&path={active_fid}"
                        if getattr(acc, "provider", "drive") == "terabox" and active_fid
                        else (f"https://drive.google.com/drive/folders/{active_fid}" if active_fid else "")
                    ),
                    "manifestFileId": fid,
                }
                prev = sessions_by_id.get(sid)
                if not prev:
                    sessions_by_id[sid] = candidate
                else:
                    # Union parts across multiple Drive accounts so split-quota sessions combine all parts seamlessly
                    by_name = {
                        (p["fileName"].lower() if p["fileName"] else f"id:{p['fileId']}"): p
                        for p in prev["parts"]
                    }
                    for np in candidate["parts"]:
                        k = np["fileName"].lower() if np["fileName"] else f"id:{np['fileId']}"
                        if k not in by_name or (not by_name[k].get("fileId") and np.get("fileId")):
                            by_name[k] = np
                    merged_parts = sorted(by_name.values(), key=lambda x: (x["index"], x["fileName"]))
                    newer = candidate if candidate["lastActivityAt"] >= prev["lastActivityAt"] else prev
                    sessions_by_id[sid] = {
                        **newer,
                        "parts": merged_parts,
                        "partCount": len(merged_parts),
                        "totalSizeBytes": sum(p["size"] for p in merged_parts),
                        "mergedFullFile": candidate["mergedFullFile"] or prev["mergedFullFile"],
                        "driveFolderUrl": newer["driveFolderUrl"] or prev["driveFolderUrl"] or candidate["driveFolderUrl"],
                    }
        out = list(sessions_by_id.values())
        out.sort(key=lambda s: (s.get("username", "").lower(), -(s.get("lastActivityAt") or 0)))
        return out

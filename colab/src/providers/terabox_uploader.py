from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import re
import time
import zlib
from pathlib import Path, PurePosixPath
from typing import Any, Awaitable, Callable
from urllib.parse import quote, urlparse, urlunparse

import httpx

from ..config import DRIVE_ROOT_FOLDER

DEFAULT_HOST = "https://www.terabox.com"
VALIDATION_HOSTS = (
    "https://www.terabox.com",
    "https://www.1024terabox.com",
    "https://www.terabox.app",
    "https://dm.terabox.com",
    "https://dm.terabox.app",
)
CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
CONST_PARAMS = {"app_id": "250528", "web": "1", "channel": "dubox", "clienttype": "0"}
UPLOAD_PART_SIZE = 4 * 1024 * 1024
MAX_TERABOX_PARTS = 1024


def _pick_terabox_part_size(file_size: int) -> int:
    sz = max(0, int(file_size or 0))
    if sz <= 4 * 1024 * 1024 * 1024:
        return UPLOAD_PART_SIZE
    if sz <= 16 * 1024 * 1024 * 1024:
        return 16 * 1024 * 1024
    if sz <= 32 * 1024 * 1024 * 1024:
        return 32 * 1024 * 1024
    raw = (sz + MAX_TERABOX_PARTS - 1) // MAX_TERABOX_PARTS
    aligned = ((raw + UPLOAD_PART_SIZE - 1) // UPLOAD_PART_SIZE) * UPLOAD_PART_SIZE
    return min(128 * 1024 * 1024, max(32 * 1024 * 1024, aligned))
LOCATE_TTL = 600.0
UPLOAD_CONCURRENCY = 32
FALLBACK_UPLOAD_HOSTS = (
    "https://dm1-cdata.terabox.com",
    "https://dm2-cdata.terabox.com",
    "https://kul-cdata.terabox.com",
)
JS_PATTERNS = (
    r"fn%28%22([0-9A-Fa-f]+)%22%29",
    r'"jsToken"\s*:\s*"([0-9A-Fa-f]+)"',
    r"jsToken['\"]?\s*[:=]\s*['\"]([0-9A-Fa-f]+)['\"]",
)
BD_PATTERNS = (
    r'"bdstoken"\s*:\s*"([0-9a-f]{32})"',
    r"bdstoken['\"]?\s*[:=]\s*['\"]([0-9a-f]{32})['\"]",
)
RELOGIN_ERRNOS = {111, -62, 6, -6, 4000023}
QUOTA_ERRNOS = {11, -11, 31024}
FILE_SIZE_LIMIT_ERRNOS = {58}
TOKEN_EXPIRED_ERRNOS = {4000020, 4000023, 450016}
DLINK_SUFFIXES = ("terabox.com", "nephobox.com")
DLINK_PREFIXES = ("dm", "kul")


class TeraboxQuotaError(RuntimeError):
    pass


class TeraboxFileSizeLimitError(RuntimeError):
    pass


class TeraboxAuthError(RuntimeError):
    pass


def _first_match(patterns: tuple[str, ...], text: str) -> str:
    for pat in patterns:
        m = re.search(pat, text or "")
        if m:
            return m.group(1)
    return ""


def _dlink_candidates(dlink: str, entry: dict[str, Any] | None = None) -> list[str]:
    parsed = urlparse(dlink)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return [dlink] if dlink else []
    out = [dlink]

    def add(host: str) -> None:
        host = host.strip().lower().rstrip(".")
        if not host or not any(host == s or host.endswith("." + s) for s in DLINK_SUFFIXES):
            return
        mirrored = urlunparse((parsed.scheme, host, parsed.path, parsed.params, parsed.query, parsed.fragment))
        if mirrored not in out:
            out.append(mirrored)

    prefix, _, suffix = parsed.netloc.lower().partition(".")
    if not any(suffix == s or suffix.endswith("." + s) for s in DLINK_SUFFIXES):
        suffix = "terabox.com"
    src = str((entry or {}).get("src_location") or "").strip().lower()
    if src and src.replace("-", "").isalnum():
        for hs in dict.fromkeys([suffix, *DLINK_SUFFIXES]):
            add(f"{src}-d.{hs}")
    for hs in dict.fromkeys([suffix, *DLINK_SUFFIXES]):
        for hp in dict.fromkeys([prefix.removesuffix("-d"), *DLINK_PREFIXES]):
            if hp:
                add(f"{hp}-d.{hs}")
    return out


def _compute_hashes(path: Path, part_size: int = UPLOAD_PART_SIZE) -> dict[str, Any]:
    file_hash = hashlib.md5()
    slice_hash = hashlib.md5()
    crc = 0
    chunks: list[str] = []
    left = 256 * 1024
    step = max(UPLOAD_PART_SIZE, int(part_size or UPLOAD_PART_SIZE))
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(step), b""):
            file_hash.update(chunk)
            crc = zlib.crc32(chunk, crc)
            if left > 0:
                take = min(left, len(chunk))
                slice_hash.update(chunk[:take])
                left -= take
            chunks.append(hashlib.md5(chunk).hexdigest())
    if not chunks:
        chunks.append(hashlib.md5(b"").hexdigest())
    return {
        "file": file_hash.hexdigest(),
        "slice": slice_hash.hexdigest(),
        "crc32": crc & 0xFFFFFFFF,
        "chunks": chunks,
    }


def _read_part(path: Path, idx: int, read_len: int, part_size: int = UPLOAD_PART_SIZE) -> bytes:
    step = max(UPLOAD_PART_SIZE, int(part_size or UPLOAD_PART_SIZE))
    with path.open("rb") as fh:
        fh.seek(idx * step)
        return fh.read(read_len)


class TeraboxUploader:
    """Async TeraBox client for Colab (ported from VaultBox/colab/src/providers/terabox.py)."""

    def __init__(self) -> None:
        self._locate_cache: dict[str, tuple[list[str], float]] = {}
        self._folder_cache: set[str] = set()
        self._folder_paths: dict[str, str] = {}
        self._folder_locks: dict[str, asyncio.Lock] = {}
        self._ready_accounts: set[str] = set()
        self._clients: dict[str, httpx.AsyncClient] = {}
        self._retired_clients: list[httpx.AsyncClient] = []

    def _get_client(self, acc: Any, *, upload: bool = False) -> httpx.AsyncClient:
        acc_id = str(getattr(acc, "id", "") or id(acc))
        key = f"{acc_id}:{'up' if upload else 'api'}"
        c = self._clients.get(key)
        if c is not None and not getattr(c, "is_closed", False):
            if hasattr(c, "cookies") and hasattr(c.cookies, "set"):
                for ck, cv in self._cookies(acc).items():
                    c.cookies.set(ck, cv)
            return c
        if upload:
            limits = httpx.Limits(max_connections=64, max_keepalive_connections=32, keepalive_expiry=20.0)
            kwargs: dict[str, Any] = {
                "cookies": self._cookies(acc),
                "timeout": httpx.Timeout(60.0, connect=10.0, write=60.0, pool=30.0),
                "headers": {"User-Agent": CHROME_UA},
                "limits": limits,
            }
            try:
                kwargs["transport"] = httpx.AsyncHTTPTransport(local_address="0.0.0.0", limits=limits)
            except Exception:
                pass
            c = httpx.AsyncClient(**kwargs)
        else:
            limits = httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=20.0)
            kwargs = {
                "cookies": self._cookies(acc),
                "timeout": httpx.Timeout(20.0, connect=10.0),
                "headers": {"User-Agent": CHROME_UA},
                "follow_redirects": True,
                "limits": limits,
            }
            try:
                kwargs["transport"] = httpx.AsyncHTTPTransport(local_address="0.0.0.0", limits=limits)
            except Exception:
                pass
            c = httpx.AsyncClient(**kwargs)
        self._clients[key] = c
        return c

    async def _reset_client(self, acc: Any, *, upload: bool | None = None) -> None:
        """Detach cached client(s) so new requests get a fresh pool without closing clients still in use by concurrent uploads."""
        acc_id = str(getattr(acc, "id", "") or id(acc))
        keys = (
            [f"{acc_id}:up", f"{acc_id}:api"]
            if upload is None
            else [f"{acc_id}:{'up' if upload else 'api'}"]
        )
        for key in keys:
            c = self._clients.pop(key, None)
            if c is not None:
                self._retired_clients.append(c)
        while len(self._retired_clients) > 8:
            old = self._retired_clients.pop(0)
            if hasattr(old, "aclose"):
                try:
                    await old.aclose()
                except Exception:
                    pass

    def _base(self, acc: Any) -> str:
        return (getattr(acc, "regionHost", "") or DEFAULT_HOST).rstrip("/")

    def _cookies(self, acc: Any) -> dict[str, str]:
        return dict(getattr(acc, "cookies", {}) or {})

    def _remember_cookies(self, acc: Any, resp: Any) -> None:
        rc = getattr(resp, "cookies", None)
        if not rc:
            return
        cur = getattr(acc, "cookies", None)
        if not isinstance(cur, dict):
            cur = {}
            acc.cookies = cur
        for k, v in rc.items():
            if k and v:
                cur[k] = v

    def _headers(self, acc: Any, extra: dict[str, str] | None = None) -> dict[str, str]:
        base = self._base(acc)
        h = {
            "User-Agent": CHROME_UA,
            "Referer": f"{base}/main?category=all",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "X-Requested-With": "XMLHttpRequest",
        }
        if extra:
            h.update(extra)
        return h

    async def _ensure_ready(self, client: httpx.AsyncClient, acc: Any) -> None:
        acc_id = str(getattr(acc, "id", "") or "")
        if acc_id and acc_id in self._ready_accounts:
            await self._bootstrap_tokens(client, acc)
            return
        cur_base = self._base(acc)
        hosts = [cur_base, *[h for h in VALIDATION_HOSTS if h != cur_base]]
        for host in hosts:
            try:
                params = dict(CONST_PARAMS)
                if getattr(acc, "jstoken", ""):
                    params["jsToken"] = acc.jstoken
                resp = await client.get(
                    f"{host}/passport/get_info",
                    params=params,
                    headers=self._headers(acc, {"Referer": f"{host}/main?category=all"}),
                    timeout=15.0,
                )
                self._remember_cookies(acc, resp)
                data = resp.json()
                if isinstance(data, dict) and "data" in data:
                    acc.regionHost = host
                    break
            except Exception:
                continue
        if acc_id:
            self._ready_accounts.add(acc_id)
        await self._bootstrap_tokens(client, acc)

    def _check_errno(self, payload: dict[str, Any], ctx: str) -> None:
        raw = payload.get("errno") if payload.get("errno") is not None else payload.get("error_code")
        if raw in (None, 0, "0"):
            return
        errno = int(raw)
        msg = payload.get("errmsg") or payload.get("error_msg") or payload.get("show_msg") or f"errno={errno}"
        if errno in RELOGIN_ERRNOS:
            raise TeraboxAuthError(f"{ctx}: phiên TeraBox hết hạn ({msg})")
        if errno in QUOTA_ERRNOS:
            raise TeraboxQuotaError(f"{ctx}: hết dung lượng TeraBox ({msg})")
        if errno in FILE_SIZE_LIMIT_ERRNOS or "vip limit" in str(msg).lower():
            raise TeraboxFileSizeLimitError(f"{ctx}: vượt giới hạn dung lượng 1 file của TeraBox Free ({msg})")
        raise RuntimeError(f"{ctx}: TeraBox error errno={errno} ({msg})")

    async def _bootstrap_tokens(self, client: httpx.AsyncClient, acc: Any, *, force: bool = False) -> None:
        if not force and getattr(acc, "jstoken", ""):
            return
        base = self._base(acc)
        resp = await client.get(
            f"{base}/main?category=all",
            headers={"User-Agent": CHROME_UA, "Referer": f"{base}/", "Accept": "text/html,*/*", "Accept-Language": "en-US,en;q=0.9"},
            follow_redirects=True,
        )
        self._remember_cookies(acc, resp)
        js = _first_match(JS_PATTERNS, resp.text)
        bds = _first_match(BD_PATTERNS, resp.text)
        if js:
            acc.jstoken = js
        if bds:
            acc.bdstoken = bds
        if not getattr(acc, "jstoken", ""):
            raise TeraboxAuthError("Không lấy được jsToken từ TeraBox (cookie ndus có thể đã hết hạn).")

    async def _find_child_folder(self, client: httpx.AsyncClient, acc: Any, parent: str, name: str) -> str:
        base = self._base(acc)
        target_low = name.strip().lower()
        for page in range(1, 11):
            try:
                resp = await client.get(
                    f"{base}/api/list",
                    params={**CONST_PARAMS, "order": "time", "desc": 1, "dir": parent or "/", "num": 500, "page": page, "showempty": 0},
                    headers=self._headers(acc),
                )
                self._remember_cookies(acc, resp)
                payload = resp.json()
                if payload.get("errno") not in (None, 0, "0"):
                    break
                items = list(payload.get("list") or [])
                for item in items:
                    if int(item.get("isdir") or 0) == 1:
                        fname = str(item.get("server_filename") or "").strip()
                        if fname.lower() == target_low and item.get("path"):
                            return str(item["path"])
                if len(items) < 500:
                    break
            except Exception:
                break
        return ""

    async def ensure_folder_path(self, acc: Any, relative_dir: str, root_folder: str = DRIVE_ROOT_FOLDER) -> str:
        rel_parts = [s.strip() for s in str(relative_dir or "").split("/") if s.strip()]
        if rel_parts and rel_parts[0].lower() == str(root_folder or "").strip().lower():
            segments = rel_parts
        else:
            segments = [root_folder, *rel_parts] if root_folder else rel_parts
        if not segments:
            return "/"
        full_candidate = "/" + "/".join(segments)
        full_cache_key = f"{acc.id}:{full_candidate}"
        if full_cache_key in self._folder_cache:
            return self._folder_paths.get(full_cache_key.lower(), full_candidate)

        client = self._get_client(acc, upload=False)
        await self._ensure_ready(client, acc)
        base = self._base(acc)
        cur = ""
        for seg in segments:
            parent_dir = cur or "/"
            next_candidate = f"{cur}/{seg}"
            cache_key = f"{acc.id}:{next_candidate}"
            low_key = cache_key.lower()
            if cache_key in self._folder_cache or low_key in self._folder_paths:
                cur = self._folder_paths.get(low_key, next_candidate)
                continue
            lock_key = f"{acc.id}:{parent_dir.lower()}:{seg.lower()}"
            lock = self._folder_locks.setdefault(lock_key, asyncio.Lock())
            async with lock:
                if cache_key in self._folder_cache or low_key in self._folder_paths:
                    cur = self._folder_paths.get(low_key, next_candidate)
                    continue
                existing = await self._find_child_folder(client, acc, parent_dir, seg)
                if existing:
                    cur = existing
                    self._folder_cache.add(cache_key)
                    self._folder_paths[low_key] = existing
                    continue
                created_path = next_candidate
                for attempt in range(2):
                    resp = await client.post(
                        f"{base}/api/create",
                        params={**CONST_PARAMS, "a": "commit", "jsToken": acc.jstoken},
                        data={"path": next_candidate, "isdir": "1", "block_list": "[]"},
                        headers=self._headers(acc, {"Content-Type": "application/x-www-form-urlencoded"}),
                    )
                    self._remember_cookies(acc, resp)
                    payload = resp.json()
                    errno = payload.get("errno")
                    if errno == -8:
                        found = await self._find_child_folder(client, acc, parent_dir, seg)
                        if found:
                            created_path = found
                        break
                    if errno is not None and int(errno) in TOKEN_EXPIRED_ERRNOS and attempt == 0:
                        await self._bootstrap_tokens(client, acc, force=True)
                        continue
                    self._check_errno(payload, f"mkdir({next_candidate})")
                    if payload.get("path"):
                        created_path = str(payload["path"])
                    break
                cur = created_path
                self._folder_cache.add(cache_key)
                self._folder_paths[low_key] = cur
        return cur or "/"

    async def _locate_upload_hosts(self, client: httpx.AsyncClient, acc: Any, *, force: bool = False) -> list[str]:
        base = self._base(acc)
        if not force:
            cached = self._locate_cache.get(base)
            if cached and cached[1] > time.time():
                return cached[0]
        hosts: list[str] = []
        try:
            prefix = (urlparse(base).hostname or "").split(".", 1)[0]
            if prefix and prefix != "www":
                hosts.append(f"https://{prefix}-d.terabox.com")
        except Exception:
            pass
        hosts.extend(["https://d.terabox.com", "https://dm-d.terabox.com"])
        seen: set[str] = set()
        for host in hosts:
            if host in seen:
                continue
            seen.add(host)
            try:
                resp = await client.get(
                    f"{host}/rest/2.0/pcs/file",
                    params={"method": "locateupload", **CONST_PARAMS},
                    headers={
                        **self._headers(acc, {"Referer": f"{base}/vietnamese/main?category=all"}),
                        "Content-Type": "application/json;charset=UTF-8",
                    },
                    timeout=5.0,
                )
                self._remember_cookies(acc, resp)
                payload = resp.json()
                collected: list[str] = []
                hv = payload.get("host")
                if hv:
                    collected.append(f"https://{str(hv).removeprefix('https://').removeprefix('http://').strip('/')}")
                for s in (payload.get("server") or []):
                    if s:
                        u = f"https://{str(s).removeprefix('https://').removeprefix('http://').strip('/')}"
                        if u not in collected:
                            collected.append(u)
                if collected:
                    for fb in FALLBACK_UPLOAD_HOSTS:
                        if fb not in collected:
                            collected.append(fb)
                    self._locate_cache[base] = (collected, time.time() + LOCATE_TTL)
                    return collected
            except Exception:
                continue
        return list(FALLBACK_UPLOAD_HOSTS)

    async def _precreate_upload(
        self,
        client: httpx.AsyncClient,
        acc: Any,
        remote_path: str,
        folder_path: str,
        size: int,
        hashes: dict[str, Any],
        rtype: str,
    ) -> str:
        pre: dict[str, Any] = {}
        last_exc: Exception | None = None
        for attempt in range(4):
            base = self._base(acc)
            try:
                resp = await client.post(
                    f"{base}/api/precreate",
                    params={**CONST_PARAMS, "jsToken": acc.jstoken},
                    data={
                        "path": remote_path,
                        "autoinit": "1",
                        "target_path": folder_path,
                        "block_list": json.dumps(hashes["chunks"]),
                        "size": str(size),
                        "rtype": rtype,
                        "file_limit_switch_v34": "true",
                        "g_identity": "",
                        "local_mtime": "0",
                        "content-md5": hashes["file"],
                        "slice-md5": hashes["slice"],
                        "content-crc32": str(hashes["crc32"]),
                    },
                    headers=self._headers(acc, {"Content-Type": "application/x-www-form-urlencoded"}),
                )
            except (httpx.HTTPError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt < 3:
                    await self._reset_client(acc, upload=True)
                    client = self._get_client(acc, upload=True)
                    acc_id = str(getattr(acc, "id", "") or "")
                    if acc_id:
                        self._ready_accounts.discard(acc_id)
                    await self._ensure_ready(client, acc)
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise
            self._remember_cookies(acc, resp)
            pre = resp.json()
            errno = pre.get("errno")
            if errno is not None and int(errno) in TOKEN_EXPIRED_ERRNOS and attempt < 2:
                await self._bootstrap_tokens(client, acc, force=True)
                continue
            self._check_errno(pre, f"precreate({remote_path})")
            break
        else:
            if last_exc:
                raise last_exc

        upload_id = str(pre.get("uploadid") or pre.get("upload_id") or "")
        if not upload_id:
            raise RuntimeError(f"TeraBox precreate không trả về uploadid: {pre}")
        return upload_id

    async def upload_file(
        self,
        acc: Any,
        local_path: Path,
        relative_dir: str,
        *,
        remote_name: str | None = None,
        replace_existing: bool = False,
        progress_cb: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        name = remote_name or local_path.name
        size = local_path.stat().st_size
        folder_path = await self.ensure_folder_path(acc, relative_dir)
        remote_path = f"{folder_path.rstrip('/')}/{name}"
        rtype = "3" if replace_existing else "2"
        part_size = _pick_terabox_part_size(size)
        hashes = await asyncio.to_thread(_compute_hashes, local_path, part_size)
        block_list = hashes["chunks"]

        client = self._get_client(acc, upload=True)
        await self._ensure_ready(client, acc)
        base = self._base(acc)

        part_sizes = [0] if size == 0 else [min(part_size, size - off) for off in range(0, size, part_size)]
        conc_tiers = (UPLOAD_CONCURRENCY, 16, 8) if part_size <= UPLOAD_PART_SIZE else ((12, 4) if part_size <= 16 * 1024 * 1024 else (6, 3))
        part_timeout_s = max(45.0, (part_size / (4 * 1024 * 1024)) * 45.0)
        part_timeout = httpx.Timeout(part_timeout_s, connect=10.0, write=part_timeout_s, pool=30.0)
        upload_hosts = list(await self._locate_upload_hosts(client, acc))

        created: dict[str, Any] = {}
        committed_ok = False
        last_err: Exception | None = None
        for locate_pass in range(2):
            for host_idx, uhost in enumerate(upload_hosts):
                upload_id = await self._precreate_upload(client, acc, remote_path, folder_path, size, hashes, rtype)
                done_parts: set[int] = set()
                done_bytes = 0
                prog_lock = asyncio.Lock()
                uploaded_ok = False
                for conc in conc_tiers:
                    try:
                        sem = asyncio.Semaphore(conc)
                        abort_host = False

                        async def run_part(idx: int, psize: int) -> None:
                            nonlocal done_bytes, abort_host
                            if idx in done_parts or abort_host:
                                return
                            async with sem:
                                if idx in done_parts or abort_host:
                                    return
                                data = await asyncio.to_thread(_read_part, local_path, idx, psize, part_size)
                                for attempt in range(4):
                                    if abort_host:
                                        return
                                    try:
                                        active_client = self._get_client(acc, upload=True)
                                        r = await active_client.post(
                                            f"{uhost}/rest/2.0/pcs/superfile2",
                                            params={
                                                "method": "upload",
                                                **CONST_PARAMS,
                                                "path": remote_path,
                                                "uploadid": upload_id,
                                                "partseq": str(idx),
                                            },
                                            files={"file": ("blob", data, "application/octet-stream")},
                                            headers={"Origin": base, "Referer": f"{base}/"},
                                            timeout=part_timeout,
                                        )
                                        self._remember_cookies(acc, r)
                                        r.raise_for_status()
                                        p = r.json()
                                        self._check_errno(p, f"superfile2 part {idx}")
                                        done_parts.add(idx)
                                        if progress_cb:
                                            async with prog_lock:
                                                done_bytes += psize
                                                await progress_cb(done_bytes, size)
                                        return
                                    except httpx.HTTPStatusError as exc:
                                        if exc.response is not None and exc.response.status_code in (401, 403):
                                            abort_host = True
                                            raise
                                        if attempt >= 3:
                                            raise
                                        await asyncio.sleep(0.4 * (attempt + 1))
                                    except (TeraboxAuthError, TeraboxQuotaError, TeraboxFileSizeLimitError):
                                        abort_host = True
                                        raise
                                    except Exception as exc:
                                        if "closed" in str(exc).lower():
                                            await self._reset_client(acc, upload=True)
                                        if attempt >= 3:
                                            raise
                                        await asyncio.sleep(0.4 * (attempt + 1))

                        pending_tasks = [
                            run_part(i, ps)
                            for i, ps in enumerate(part_sizes)
                            if i not in done_parts
                        ]
                        if pending_tasks:
                            await asyncio.gather(*pending_tasks)
                        uploaded_ok = True
                        break
                    except httpx.HTTPStatusError as exc:
                        last_err = exc
                        if exc.response is not None and exc.response.status_code in (401, 403):
                            break
                        continue
                    except (TeraboxAuthError, TeraboxQuotaError, TeraboxFileSizeLimitError):
                        raise
                    except Exception as exc:
                        last_err = exc
                        continue

                if not uploaded_ok:
                    continue

                # Commit the uploaded superfile; if PCS returns transient errno 10 / 31355, retry briefly,
                # and if it persists on this upload host, demote this host and try the next upload host.
                commit_host_failed = False
                for c_attempt in range(3):
                    base = self._base(acc)
                    try:
                        commit_resp = await client.post(
                            f"{base}/api/create",
                            params={**CONST_PARAMS, "a": "commit", "jsToken": acc.jstoken},
                            data={
                                "path": remote_path,
                                "size": str(size),
                                "isdir": "0",
                                "uploadid": upload_id,
                                "target_path": folder_path,
                                "block_list": json.dumps(block_list),
                                "content-md5": hashes["file"],
                                "slice-md5": hashes["slice"],
                                "content-crc32": str(hashes["crc32"]),
                                "rtype": rtype,
                                "local_mtime": "0",
                            },
                            headers=self._headers(acc, {"Content-Type": "application/x-www-form-urlencoded"}),
                        )
                    except (httpx.HTTPError, TimeoutError, OSError) as exc:
                        last_err = exc
                        if c_attempt < 2:
                            await self._reset_client(acc, upload=True)
                            client = self._get_client(acc, upload=True)
                            await asyncio.sleep(0.6 * (c_attempt + 1))
                            continue
                        commit_host_failed = True
                        break
                    self._remember_cookies(acc, commit_resp)
                    created = commit_resp.json()
                    c_errno = created.get("errno")
                    if c_errno is not None and int(c_errno) in TOKEN_EXPIRED_ERRNOS and c_attempt < 2:
                        await self._bootstrap_tokens(client, acc, force=True)
                        continue
                    if c_errno is not None and int(c_errno) in {10, 31355}:
                        if c_attempt < 1:
                            await asyncio.sleep(1.0)
                            continue
                        try:
                            self._check_errno(created, f"commit({remote_path})")
                        except Exception as c_exc:
                            last_err = c_exc
                        commit_host_failed = True
                        break
                    self._check_errno(created, f"commit({remote_path})")
                    committed_ok = True
                    break

                if committed_ok:
                    break
                if commit_host_failed:
                    # Demote flaky upload host so subsequent parts & retries prefer healthy edges first
                    cached = self._locate_cache.get(base)
                    if cached and uhost in cached[0] and len(cached[0]) > 1:
                        rotated = [h for h in cached[0] if h != uhost] + [uhost]
                        self._locate_cache[base] = (rotated, cached[1])
                    continue

            if committed_ok:
                break
            # All upload hosts failed: invalidate cache, refresh tokens & locate hosts once
            self._locate_cache.pop(base, None)
            if locate_pass == 0 and (
                (isinstance(last_err, httpx.HTTPStatusError) and last_err.response is not None and last_err.response.status_code in (401, 403))
                or "errno=10" in str(last_err or "")
                or "errno=31355" in str(last_err or "")
            ):
                await self._bootstrap_tokens(client, acc, force=True)
                upload_hosts = list(await self._locate_upload_hosts(client, acc, force=True))
                continue
            break

        if not committed_ok:
            raise last_err or RuntimeError(f"TeraBox upload thất bại cho {remote_path}")

        return {
            "id": remote_path,
            "fileId": remote_path,
            "remotePath": remote_path,
            "provider": "terabox",
            "name": name,
            "size": size,
            "webViewLink": f"{base}/main?category=all&path={quote(folder_path)}",
            "driveFolderId": folder_path,
            "driveAccountId": acc.id,
            "driveAccountEmail": acc.email or acc.displayName,
        }

    async def get_dlink(self, acc: Any, remote_path: str) -> dict[str, Any]:
        base = self._base(acc)
        async with httpx.AsyncClient(cookies=self._cookies(acc), timeout=httpx.Timeout(30.0, connect=15.0)) as client:
            for attempt in range(2):
                resp = await client.get(
                    f"{base}/api/filemetas",
                    params={**CONST_PARAMS, "target": json.dumps([remote_path]), "dlink": "1"},
                    headers=self._headers(acc),
                )
                payload = resp.json()
                errno = payload.get("errno")
                if errno is not None and int(errno) in TOKEN_EXPIRED_ERRNOS and attempt == 0:
                    await self._bootstrap_tokens(client, acc, force=True)
                    continue
                self._check_errno(payload, f"filemetas({remote_path})")
                info = list(payload.get("info") or [])
                if not info or not info[0].get("dlink"):
                    raise RuntimeError(f"Không lấy được dlink TeraBox cho {remote_path}")
                return info[0]
        raise RuntimeError(f"Không lấy được dlink TeraBox cho {remote_path}")

    async def download_file(
        self,
        acc: Any,
        remote_path: str,
        dest_path: Path,
        *,
        progress_cb: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> Path:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
        entry = await self.get_dlink(acc, remote_path)
        base = self._base(acc)
        last_err: Exception | None = None
        async with httpx.AsyncClient(
            cookies=self._cookies(acc),
            timeout=httpx.Timeout(120.0, connect=30.0),
            follow_redirects=True,
        ) as client:
            for dl_round in range(2):
                if dl_round > 0:
                    await self._bootstrap_tokens(client, acc, force=True)
                    entry = await self.get_dlink(acc, remote_path)
                candidates = _dlink_candidates(str(entry["dlink"]), entry)
                cookie_hdr = "; ".join(f"{k}={v}" for k, v in self._cookies(acc).items())
                dl_headers = {
                    "User-Agent": CHROME_UA,
                    "Referer": f"{base}/",
                    "Accept": "*/*",
                    **({"Cookie": cookie_hdr} if cookie_hdr else {}),
                }
                for url in candidates:
                    try:
                        async with client.stream("GET", url, headers=dl_headers) as resp:
                            if resp.status_code >= 400:
                                continue
                            ctype = str(resp.headers.get("content-type") or "").lower()
                            if "application/json" in ctype or "text/html" in ctype:
                                continue
                            total = int(resp.headers.get("content-length") or entry.get("size") or 0)
                            done = 0
                            with tmp_path.open("wb") as fh:
                                async for chunk in resp.aiter_bytes(chunk_size=2 * 1024 * 1024):
                                    if not chunk:
                                        continue
                                    fh.write(chunk)
                                    done += len(chunk)
                                    if progress_cb:
                                        await progress_cb(done, total)
                            if done > 0 and (total <= 0 or done >= total):
                                tmp_path.replace(dest_path)
                                return dest_path
                    except Exception as exc:
                        last_err = exc
                        tmp_path.unlink(missing_ok=True)
        raise last_err or RuntimeError(f"Không thể tải {remote_path} từ TeraBox CDN")

    async def read_json_file(self, acc: Any, remote_path: str) -> dict[str, Any]:
        entry = await self.get_dlink(acc, remote_path)
        base = self._base(acc)
        async with httpx.AsyncClient(cookies=self._cookies(acc), timeout=httpx.Timeout(30.0, connect=15.0), follow_redirects=True) as client:
            for url in _dlink_candidates(str(entry["dlink"]), entry):
                try:
                    resp = await client.get(url, headers={"User-Agent": CHROME_UA, "Referer": f"{base}/"})
                    if resp.status_code < 400:
                        return resp.json()
                except Exception:
                    continue
        raise RuntimeError(f"Không đọc được JSON TeraBox: {remote_path}")

    async def list_manifest_files(self, acc: Any, root_folder: str = DRIVE_ROOT_FOLDER) -> list[dict[str, Any]]:
        base = self._base(acc)
        manifests: list[dict[str, Any]] = []
        stack = [f"/{root_folder.strip('/')}"]
        visited = 0
        async with httpx.AsyncClient(cookies=self._cookies(acc), timeout=httpx.Timeout(30.0, connect=15.0)) as client:
            while stack and visited < 150:
                cur_dir = stack.pop()
                visited += 1
                try:
                    resp = await client.get(
                        f"{base}/api/list",
                        params={**CONST_PARAMS, "dir": cur_dir, "num": 200, "page": 1, "order": "time", "desc": 1},
                        headers=self._headers(acc),
                    )
                    payload = resp.json()
                    if payload.get("errno") not in (None, 0, "0"):
                        continue
                    for item in (payload.get("list") or []):
                        p = str(item.get("path") or "")
                        if int(item.get("isdir") or 0) == 1:
                            if p:
                                stack.append(p)
                        elif str(item.get("server_filename") or "") == "_session_manifest.json":
                            manifests.append({"id": p, "name": "_session_manifest.json", "dir": cur_dir})
                except Exception:
                    continue
        return manifests

    async def delete_file(self, acc: Any, remote_path: str) -> bool:
        if not remote_path:
            return False
        base = self._base(acc)
        async with httpx.AsyncClient(cookies=self._cookies(acc), timeout=httpx.Timeout(30.0, connect=15.0)) as client:
            await self._bootstrap_tokens(client, acc)
            for attempt in range(2):
                resp = await client.post(
                    f"{base}/api/filemanager",
                    params={**CONST_PARAMS, "opera": "delete", "async": "2", "onnest": "fail", "jsToken": acc.jstoken},
                    data={"filelist": json.dumps([remote_path])},
                    headers=self._headers(acc, {"Content-Type": "application/x-www-form-urlencoded"}),
                )
                payload = resp.json()
                errno = payload.get("errno")
                if errno is not None and int(errno) in TOKEN_EXPIRED_ERRNOS and attempt == 0:
                    await self._bootstrap_tokens(client, acc, force=True)
                    continue
                self._check_errno(payload, f"delete({remote_path})")
                break
        return True

    async def list_files_in_folder(self, acc: Any, folder_path: str) -> tuple[bool, list[dict[str, Any]]]:
        if not folder_path:
            return False, []
        base = self._base(acc)
        target = "/" + str(folder_path).strip("/")
        out: list[dict[str, Any]] = []
        async with httpx.AsyncClient(cookies=self._cookies(acc), timeout=httpx.Timeout(30.0, connect=15.0)) as client:
            for page in range(1, 11):
                resp = await client.get(
                    f"{base}/api/list",
                    params={**CONST_PARAMS, "dir": target, "num": 500, "page": page, "order": "name", "desc": 0},
                    headers=self._headers(acc),
                )
                payload = resp.json()
                errno = payload.get("errno")
                if errno not in (None, 0, "0"):
                    return (page > 1), out
                items = list(payload.get("list") or [])
                for item in items:
                    if int(item.get("isdir") or 0) == 1:
                        continue
                    p = str(item.get("path") or "")
                    fname = str(item.get("server_filename") or PurePosixPath(p).name)
                    out.append({
                        "id": p,
                        "name": fname,
                        "size": int(item.get("size") or 0),
                        "mimeType": mimetypes.guess_type(fname)[0] or "application/octet-stream",
                    })
                if len(items) < 500:
                    break
        return True, out

    async def find_existing_folder_path(self, acc: Any, relative_dir: str, root_folder: str = DRIVE_ROOT_FOLDER) -> list[str]:
        rel_parts = [s.strip() for s in str(relative_dir or "").replace("\\", "/").split("/") if s.strip() and s.strip() not in {".", ".."}]
        if not rel_parts:
            return []
        if rel_parts[0].lower() == str(root_folder or "").strip().lower():
            target = "/" + "/".join(rel_parts)
        else:
            target = "/" + "/".join(([root_folder] if root_folder else []) + rel_parts)
        parent = str(PurePosixPath(target).parent)
        leaf = PurePosixPath(target).name
        base = self._base(acc)
        async with httpx.AsyncClient(cookies=self._cookies(acc), timeout=httpx.Timeout(30.0, connect=15.0)) as client:
            try:
                resp = await client.get(
                    f"{base}/api/list",
                    params={**CONST_PARAMS, "dir": parent, "num": 500, "page": 1, "order": "name", "desc": 0},
                    headers=self._headers(acc),
                )
                payload = resp.json()
                if payload.get("errno") not in (None, 0, "0"):
                    return []
                for item in (payload.get("list") or []):
                    if int(item.get("isdir") or 0) == 1 and str(item.get("server_filename") or "") == leaf:
                        p = str(item.get("path") or target)
                        return [p]
            except Exception:
                return []
        return []

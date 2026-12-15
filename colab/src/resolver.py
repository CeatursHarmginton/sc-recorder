from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from datetime import datetime
from typing import Any, Awaitable, Callable
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit

import httpx

from .intro_guard import analyze_hls_playlist_for_intro
from .proxy_pool import FIRST_WINNER_RACE_COUNTRIES, GeoProxyPool, mask_proxy_url

CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"
)
DEFAULT_PLAYER_KEY = "B0p93vi8Uj6AYyZb"
PLAYER_KEY_TTL = 6 * 3600

_cached_pkey: str = DEFAULT_PLAYER_KEY
_cached_pkey_at: float = 0.0
_pkey_lock = asyncio.Lock()

try:
    from curl_cffi.requests import AsyncSession as _CurlAsyncSession  # type: ignore
except Exception:
    _CurlAsyncSession = None


def is_valid_live_hls_playlist(text: str) -> bool:
    """Reject Stripchat Mouflon CPA VOD advert stubs (#EXT-X-MOUFLON-ADVERT / #EXT-X-ENDLIST) and pure-intro playlists."""
    if not text or "#EXTM3U" not in text:
        return False
    if "#EXT-X-MOUFLON-ADVERT" in text or "/cpa/" in text:
        return False
    if "#EXT-X-STREAM-INF" not in text and (
        "#EXT-X-PLAYLIST-TYPE:VOD" in text or "#EXT-X-ENDLIST" in text
    ):
        return False
    if "#EXT-X-STREAM-INF" not in text:
        analysis = analyze_hls_playlist_for_intro(text)
        if analysis.only_intro_present:
            return False
    return True


def normalize_stripchat_hls_url(url: str, pkey: str = "") -> str:
    """
    Ensure Stripchat CDN (.m3u8 on doppiocdn / sacdnssedge) always carries
    standard non-v2 `playlistType=standard&pkey=...` so FFmpeg receives real live
    fMP4/TS segments instead of the 12s `#EXT-X-MOUFLON-ADVERT` VOD clip or `psch=v2` decoy `media.mp4`.
    """
    raw = str(url or "").strip()
    if not raw or ".m3u8" not in raw:
        return raw
    try:
        sp = urlsplit(raw)
    except Exception:
        return raw
    host = (sp.hostname or "").lower()
    if "doppiocdn." not in host and "sacdnssedge." not in host:
        return raw

    eff_pkey = str(pkey or _cached_pkey or DEFAULT_PLAYER_KEY).strip() or DEFAULT_PLAYER_KEY
    pairs = parse_qsl(sp.query, keep_blank_values=True)
    q_map: dict[str, str] = {k: v for k, v in pairs}

    psch = str(q_map.get("psch") or "").strip().lower()
    is_v2_psch = bool(psch and psch != "v1")
    if is_v2_psch:
        q_map.pop("psch", None)
        q_map["pkey"] = eff_pkey
    elif not q_map.get("pkey"):
        q_map["pkey"] = eff_pkey

    if not q_map.get("playlistType"):
        q_map["playlistType"] = "standard"

    is_master = "/master/" in (sp.path or "") or (sp.path or "").endswith("_auto.m3u8")
    if not is_master and "preferredVideoCodec" not in q_map:
        q_map["preferredVideoCodec"] = "h264"

    ordered_keys = ["playlistType", "psch", "pkey", "preferredVideoCodec"]
    new_pairs: list[tuple[str, str]] = []
    for k in ordered_keys:
        if k in q_map and q_map[k] != "":
            new_pairs.append((k, q_map[k]))
    for k, v in q_map.items():
        if k not in ordered_keys:
            new_pairs.append((k, v))

    return urlunsplit((sp.scheme, sp.netloc, sp.path, urlencode(new_pairs), sp.fragment))


def _parse_iso_ms(val: Any) -> int | None:
    if isinstance(val, (int, float)) and val > 0:
        return int(val * 1000) if val < 1_000_000_000_000 else int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            ms = int(dt.timestamp() * 1000)
            return ms if ms > 0 else None
        except Exception:
            return None
    return None


def effective_quality_height(q: dict[str, Any]) -> int:
    """
    Return the standard p-tier short-side resolution so both landscape (1920x1080 -> 1080)
    and vertical mobile streams (1080x1920 -> 1080, 720x1280 -> 720) map to their true HD tier,
    while 2K (2560x1440 -> 1440) and 4K (3840x2160 -> 2160) map above 1080.
    """
    h = int(q.get("height") or 0)
    res = str(q.get("resolution") or "").strip()
    m = re.match(r"^(\d+)x(\d+)$", res)
    if m:
        w_res, h_res = int(m.group(1)), int(m.group(2))
        if w_res > 0 and h_res > 0:
            return min(w_res, h_res)
    return h


def preferred_quality_sort_key(q: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
    """
    Descending sort key capping preferred max quality at 1080p:
      1. Tier 3 (720p..1080p): prefer highest <= 1080p (1080p > ... > 720p)
      2. Tier 2 (> 1080p, e.g. 2K/4K): only when NO 720p..1080p exists; prefer closest to 1080p (2K > 4K) over <720p
      3. Tier 1 (< 720p, e.g. 480p/240p): last resort when no >= 720p exists; prefer highest (540p > 480p > 240p)
    """
    eff_h = effective_quality_height(q)
    raw_h = int(q.get("height") or 0)
    is_src = 1 if q.get("isSource") else 0
    fps = int(q.get("fps") or 0)
    bw = int(q.get("bandwidth") or 0)
    if 720 <= eff_h <= 1080:
        return (3, eff_h, raw_h, is_src, fps, bw)
    if eff_h > 1080:
        return (2, -eff_h, -raw_h, is_src, fps, bw)
    if eff_h > 0:
        return (1, eff_h, raw_h, is_src, fps, bw)
    return (0, 0, 0, is_src, fps, bw)


def _normalize_quality_label(label: str) -> str:
    s = (label or "").lower()
    s = re.sub(r"\s*60\s*fps", "60", s)
    s = re.sub(r"\(nguồn\)|\(source\)", "", s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"^auto\((.*)\)$", r"\1", s)
    return s


def find_matching_quality(
    qualities: list[dict[str, Any]],
    previous_label: str = "",
    previous_url: str = "",
) -> dict[str, Any] | None:
    if not qualities:
        return None
    norm_prev = _normalize_quality_label(previous_label)
    if norm_prev in {"best", "highest", "max"}:
        return next((q for q in qualities if not q.get("isAuto")), qualities[0])
    if norm_prev == "auto":
        return next((q for q in qualities if q.get("isAuto")), qualities[0])
    if norm_prev in {"source", "nguồn"}:
        by_src = next((q for q in qualities if not q.get("isAuto") and (q.get("isSource") or q.get("qualityStr") == "source")), None)
        if by_src:
            return by_src
    wants_src = bool(re.search(r"nguồn|source", previous_label or "", re.IGNORECASE))
    if norm_prev:
        if wants_src:
            by_lbl_src = next(
                (q for q in qualities if not q.get("isAuto") and q.get("isSource") and _normalize_quality_label(q.get("label", "")) == norm_prev),
                None,
            )
            if by_lbl_src:
                return by_lbl_src
        by_lbl = next((q for q in qualities if not q.get("isAuto") and _normalize_quality_label(q.get("label", "")) == norm_prev), None)
        if by_lbl:
            return by_lbl
        m_num = re.match(r"^(\d{3,4})$", norm_prev)
        if m_num:
            target_p = f"{m_num.group(1)}p"
            by_num = next((q for q in qualities if not q.get("isAuto") and _normalize_quality_label(q.get("label", "")).startswith(target_p)), None)
            if by_num:
                return by_num
        m_h = re.match(r"^(\d{3,4})p", norm_prev)
        if m_h:
            target_h = int(m_h.group(1))
            by_h = next(
                (
                    q for q in qualities
                    if not q.get("isAuto") and (int(q.get("height") or 0) == target_h or effective_quality_height(q) == target_h)
                ),
                None,
            )
            if by_h:
                return by_h
    if previous_url:
        m_url = re.search(r"_(\d+p\d*)\.m3u8", previous_url, re.IGNORECASE)
        if m_url:
            uq = _normalize_quality_label(m_url.group(1))
            by_u = next((q for q in qualities if not q.get("isAuto") and _normalize_quality_label(q.get("label", "")) == uq), None)
            if by_u:
                return by_u
    return None


def extract_stripchat_state(html: str) -> dict[str, Any] | None:
    marker = "window.__PRELOADED_STATE__ = "
    idx = html.find(marker)
    if idx < 0:
        return None
    start = idx + len(marker)
    while start < len(html) and html[start].isspace():
        start += 1
    if start >= len(html) or html[start] != "{":
        return None
    try:
        decoder = json.JSONDecoder()
        obj, _ = decoder.raw_decode(html[start:])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


_RESERVED_PATH_SEGMENTS = {
    "",
    "girls",
    "couples",
    "men",
    "trans",
    "categories",
    "tags",
    "tag",
    "login",
    "signup",
    "register",
    "api",
    "about",
    "support",
    "privacy",
    "terms",
    "dmca",
    "404",
    "banned",
    "geo-blocked",
    "search",
}


def _extract_redirected_username(final_url: str) -> str:
    if not final_url:
        return ""
    try:
        path = (urlsplit(final_url).path or "").strip("/")
    except Exception:
        return ""
    if not path or "/" in path:
        return ""
    if path.lower() in _RESERVED_PATH_SEGMENTS:
        return ""
    if not re.match(r"^[A-Za-z0-9_.-]{2,64}$", path):
        return ""
    return path


class StreamResolver:
    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=8.0, read=10.0, write=8.0, pool=10.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            follow_redirects=True,
            headers={"User-Agent": CHROME_UA},
        )
        self.proxy_pool = GeoProxyPool()
        self._geo_retry_until: dict[str, float] = {}
        self._resolved_hls_proxy: dict[str, dict[str, Any]] = {}
        self._last_resolve_diag: dict[str, dict[str, Any]] = {}
        self._bg_geo_tasks: set[asyncio.Task[Any]] = set()
        self._bg_geo_inflight_users: set[str] = set()
        self._bg_geo_sem = asyncio.Semaphore(2)

    async def close(self) -> None:
        if self._bg_geo_tasks:
            pending = list(self._bg_geo_tasks)
            for t in pending:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self._bg_geo_tasks.clear()
            self._bg_geo_inflight_users.clear()
        await self._client.aclose()

    @staticmethod
    def _httpx_proxy_kwarg(proxy_url: str) -> dict[str, Any]:
        params = inspect.signature(httpx.AsyncClient.__init__).parameters
        if "proxy" in params:
            return {"proxy": proxy_url}
        return {"proxies": proxy_url}

    def clear_geo_cooldown(self, username: str) -> None:
        ul = str(username or "").strip().lower()
        if ul:
            self._geo_retry_until.pop(ul, None)

    async def _http_get_via_proxy(
        self,
        url: str,
        proxy_url: str,
        headers: dict[str, str] | None = None,
        *,
        prefer_curl: bool = False,
        timeout_sec: float = 5.0,
    ) -> tuple[int, str, str]:
        req_headers = {"User-Agent": CHROME_UA, **(headers or {})}
        clean_proxy = str(proxy_url or "").strip()
        if not clean_proxy:
            return await self._http_get_with_url(url, headers, prefer_curl=prefer_curl)
        if prefer_curl and _CurlAsyncSession is not None:
            async with _CurlAsyncSession(impersonate="chrome", timeout=timeout_sec) as sess:
                r = await sess.get(url, headers=req_headers, proxy=clean_proxy, allow_redirects=True)
                return int(r.status_code), str(r.text or ""), str(getattr(r, "url", "") or url)
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=min(4.0, timeout_sec), read=timeout_sec, write=4.0, pool=4.0),
            follow_redirects=True,
            headers={"User-Agent": CHROME_UA},
            **self._httpx_proxy_kwarg(clean_proxy),
        ) as p_client:
            resp = await p_client.get(url, headers=req_headers)
            return int(resp.status_code), str(resp.text or ""), str(resp.url or url)

    async def _http_get_with_url(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        *,
        prefer_curl: bool = False,
    ) -> tuple[int, str, str]:
        req_headers = {"User-Agent": CHROME_UA, **(headers or {})}
        if prefer_curl and _CurlAsyncSession is not None:
            try:
                async with _CurlAsyncSession(impersonate="chrome", timeout=9) as sess:
                    r = await sess.get(url, headers=req_headers, allow_redirects=True)
                    return int(r.status_code), str(r.text or ""), str(getattr(r, "url", "") or url)
            except Exception:
                pass
        resp = await self._client.get(url, headers=req_headers)
        return int(resp.status_code), str(resp.text or ""), str(resp.url or url)

    async def _http_get(self, url: str, headers: dict[str, str] | None = None, *, prefer_curl: bool = False) -> tuple[int, str]:
        status, text, _ = await self._http_get_with_url(url, headers, prefer_curl=prefer_curl)
        return status, text

    async def fetch_stripchat_model_by_id(self, model_id: str | int) -> dict[str, Any]:
        """
        Lightweight ~250-byte JSON lookup by permanent Stripchat numeric model ID.
        Resolves current username even if old username redirect expired (404) or was taken by another user.
        """
        mid = str(model_id or "").strip()
        if not mid.isdigit():
            return {"ok": False}
        for domain in ("https://stripchat.com", "https://vi.stripchat.global"):
            try:
                st, text = await self._http_get(
                    f"{domain}/api/front/models/{mid}",
                    {"Accept": "application/json"},
                )
                if 200 <= st < 300 and text:
                    data = json.loads(text)
                    uname = str(data.get("username") or "").strip()
                    if uname and str(data.get("id") or "") == mid:
                        room_status = str(data.get("status") or "off")
                        raw_live = bool(data.get("isLive"))
                        raw_online = bool(data.get("isOnline"))
                        # OBS / external RTMP / mobile broadcasters often report status="public", isLive=true, isOnline=false
                        is_public_online = (room_status == "public") and (raw_live or raw_online)
                        return {
                            "ok": True,
                            "modelId": mid,
                            "canonicalUsername": uname,
                            "isDeleted": bool(data.get("isDeleted")),
                            "isBlocked": bool(data.get("isBlocked")),
                            "isOnline": is_public_online,
                            "isLive": raw_live or is_public_online,
                            "roomStatus": room_status,
                            "avatarUrl": data.get("avatarUrl") or None,
                            "statusChangedAt": _parse_iso_ms(data.get("statusChangedAt")),
                        }
            except Exception:
                continue
        return {"ok": False}

    async def _maybe_refresh_pkey(self, script_url: str) -> None:
        global _cached_pkey, _cached_pkey_at
        if not script_url or (time.time() - _cached_pkey_at < PLAYER_KEY_TTL and _cached_pkey_at > 0):
            return
        async with _pkey_lock:
            if time.time() - _cached_pkey_at < PLAYER_KEY_TTL and _cached_pkey_at > 0:
                return
            try:
                status, text = await self._http_get(script_url, {"Accept": "*/*"})
                if 200 <= status < 300 and text:
                    m = re.search(r"""\.set\(\s*["']pkey["']\s*,\s*["']([A-Za-z0-9_-]{8,32})["']\s*\)""", text)
                    if m:
                        _cached_pkey = m.group(1)
                        _cached_pkey_at = time.time()
            except Exception:
                pass

    def _parse_stripchat_html(
        self,
        html: str,
        final_url: str,
        clean_req_user: str,
        status: int,
    ) -> dict[str, Any]:
        state = extract_stripchat_state(html)
        is_online = False
        is_live = False
        is_geo_banned = False
        geo_model_id = ""
        geo_username = ""
        stream_name = None
        model_id = ""
        canonical_username = ""
        previous_username = ""
        room_status = "off"
        avatar_url = None
        cover_url = None
        viewers_count = 0
        ticket_rate = 0
        private_rate = 0
        status_changed_at: int | None = None
        broadcast_settings: dict[str, Any] = {}

        if state and (state.get("viewCam") or state.get("viewCamBase")):
            vc = state.get("viewCam") or {}
            vcb = state.get("viewCamBase") or {}
            vcb_model = vcb.get("model") or {}
            vc_model = vc.get("model") or {}
            bs = vcb.get("broadcastSettings") or {}

            vcb_err = vcb.get("error") if isinstance(vcb.get("error"), dict) else {}
            vc_err = vc.get("error") if isinstance(vc.get("error"), dict) else {}
            err_obj = vcb_err or vc_err
            err_type = str(err_obj.get("type") or "").strip().lower()
            if err_type in {"geobanned", "geo_banned", "geoblocked"}:
                is_geo_banned = True
                err_m = err_obj.get("model") if isinstance(err_obj.get("model"), dict) else {}
                if err_m.get("id"):
                    geo_model_id = str(err_m["id"]).strip()
                if err_m.get("username"):
                    geo_username = str(err_m["username"]).strip()

            raw_mid = vcb_model.get("id") or vc_model.get("id") or geo_model_id
            model_id = str(raw_mid).strip() if raw_mid else ""
            canonical_username = str(
                vcb_model.get("username")
                or vc_model.get("username")
                or vcb_model.get("login")
                or vc_model.get("login")
                or geo_username
                or ""
            ).strip()
            previous_username = str(
                vcb_model.get("previousUsername")
                or vc_model.get("previousUsername")
                or ""
            ).strip()

            room_status = str(vcb_model.get("status") or vc_model.get("status") or "off")
            is_live = bool(vcb_model.get("isLive") or vc_model.get("isLive"))
            is_online = (not is_geo_banned) and (
                (vc.get("isCamAvailable") is True)
                or (vcb_model.get("isLive") is True and room_status == "public")
            )
            raw_sname = vcb_model.get("streamName") or vcb_model.get("id")
            stream_name = str(raw_sname) if (raw_sname and not is_geo_banned) else None
            avatar_url = vc_model.get("avatarUrl") or vcb_model.get("avatarUrl")
            cover_url = (
                vc_model.get("previewUrl")
                or vc_model.get("previewUrlThumbBig")
                or vcb_model.get("previewUrl")
                or vcb_model.get("previewUrlThumbBig")
            )
            viewers_count = int(vc.get("viewersCount") or vcb.get("viewersCount") or 0)
            ticket_rate = int(vc_model.get("ticketRate") or vc_model.get("groupRate") or 0)
            private_rate = int(vc_model.get("privateRate") or 0)
            status_changed_at = _parse_iso_ms(
                vcb_model.get("statusChangedAt")
                or vc_model.get("statusChangedAt")
                or vc_model.get("wentIdleAt")
                or vcb_model.get("wentIdleAt")
            )
            broadcast_settings = {
                "fps": int(bs.get("fps") or 0),
                "width": int(bs.get("width") or 0),
                "height": int(bs.get("height") or 0),
                "isSourcePreset": bool(bs.get("isSourcePreset")),
                "presets": list(bs.get("presets") or []),
            }
        else:
            is_online = '"isCamAvailable":true' in html
            is_live = is_online
            room_status = "public" if is_online else "off"
            m_sn = re.search(r'"streamName":"([^"]+)"', html)
            if m_sn:
                stream_name = m_sn.group(1)
            m_sc = re.search(r'"statusChangedAt":"([^"]+)"', html)
            if m_sc:
                status_changed_at = _parse_iso_ms(m_sc.group(1))
            if stream_name:
                redir_u = _extract_redirected_username(final_url)
                if redir_u:
                    canonical_username = redir_u

        if not canonical_username:
            redir_u = _extract_redirected_username(final_url)
            if redir_u and redir_u.lower() != clean_req_user.lower():
                canonical_username = redir_u

        if not avatar_url:
            m_av = re.search(r'"avatarUrl":"(https?:[^"]+)"', html)
            if m_av:
                avatar_url = m_av.group(1).replace("\\/", "/")
        if not cover_url:
            m_og = re.search(r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\'](https?:[^"\']+)["\']', html, re.IGNORECASE)
            if m_og:
                cover_url = m_og.group(1)
        if not avatar_url and cover_url:
            avatar_url = cover_url

        clean_presets = [p for p in broadcast_settings.get("presets", []) if "blurred" not in str(p)]
        bs_h = int(broadcast_settings.get("height") or 0)
        bs_fps = int(broadcast_settings.get("fps") or 0)
        preset_max_h = max(
            (int(m.group(1)) for p in clean_presets if (m := re.match(r"^(\d+)", str(p).strip()))),
            default=0,
        )
        if bs_h > preset_max_h:
            max_quality = f"{bs_h}p{' 60fps' if bs_fps >= 50 else ''}"
        else:
            max_quality = clean_presets[0] if clean_presets else (
                f"{bs_h}p" if bs_h else None
            )
        return {
            "ok": True,
            "rateLimited": False,
            "httpStatus": status,
            "modelId": model_id,
            "canonicalUsername": canonical_username or clean_req_user,
            "previousUsername": previous_username,
            "isOnline": is_online,
            "isLive": is_live,
            "isGeoBanned": is_geo_banned,
            "geoBanned": is_geo_banned,
            "isTicketShow": is_live and room_status in {"ticketShow", "groupShow"},
            "roomStatus": room_status,
            "streamName": stream_name,
            "avatarUrl": avatar_url,
            "coverUrl": cover_url,
            "viewersCount": viewers_count,
            "ticketRate": ticket_rate,
            "privateRate": private_rate,
            "statusChangedAt": status_changed_at,
            "broadcastSettings": broadcast_settings,
            "maxQuality": max_quality,
        }

    async def _probe_single_proxy_stripchat(
        self,
        proxy_entry: Any,
        encoded_user: str,
        clean_req_user: str,
        *,
        timeout_sec: float = 3.8,
    ) -> tuple[str, Any, dict[str, Any] | None]:
        hdrs = {
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        saw_valid_geobanned_html = False
        try:
            st, html, fin = await self._http_get_via_proxy(
                f"https://stripchat.com/{encoded_user}",
                proxy_entry.url,
                hdrs,
                prefer_curl=True,
                timeout_sec=timeout_sec,
            )
            if 200 <= st < 300 and html and ("__PRELOADED_STATE__" in html or "viewCamBase" in html):
                parsed = self._parse_stripchat_html(html, fin, clean_req_user, st)
                if not parsed.get("isGeoBanned") and (parsed.get("modelId") or parsed.get("streamName")):
                    return "unlocked", proxy_entry, parsed
                # Proxy worked cleanly at HTTP/Cloudflare level, only this proxy's country is also geoBanned for this model
                if parsed.get("isGeoBanned"):
                    saw_valid_geobanned_html = True
        except asyncio.CancelledError:
            # Cancelled because another country already won the First-Winner Race -> never mark this proxy bad!
            raise
        except Exception:
            pass
        if saw_valid_geobanned_html:
            return "geobanned_region", proxy_entry, None
        self.proxy_pool.mark_bad(proxy_entry.url)
        return "dead", proxy_entry, None

    @staticmethod
    def _select_diverse_country_wave(
        public_cands: list[Any],
        *,
        used_urls: set[str],
        banned_regions: set[str],
        wave_size: int = 8,
    ) -> list[Any]:
        """Pick up to `wave_size` (default 8) distinct-country proxies prioritizing NL, DE, SG, JP, GB, CA, FR, AU."""
        avail = [
            c
            for c in public_cands
            if c.url not in used_urls and (not c.region or str(c.region).upper() not in banned_regions)
        ]
        if not avail:
            return []
        priority_rank = {cc: idx for idx, cc in enumerate(FIRST_WINNER_RACE_COUNTRIES)}
        avail.sort(key=lambda c: priority_rank.get(str(c.region or "").upper(), 99))

        wave: list[Any] = []
        seen_regions_in_wave: set[str] = set()
        for c in avail:
            reg = str(c.region or "").upper()
            if reg and reg in seen_regions_in_wave:
                continue
            if reg:
                seen_regions_in_wave.add(reg)
            wave.append(c)
            used_urls.add(c.url)
            if len(wave) >= wave_size:
                return wave

        for c in avail:
            if c.url in used_urls:
                continue
            wave.append(c)
            used_urls.add(c.url)
            if len(wave) >= wave_size:
                break
        return wave

    def _finalize_unblocked_hit(
        self,
        clean_req_user: str,
        win_entry: Any,
        parsed: dict[str, Any],
        *,
        default_region_label: str = "Auto",
    ) -> dict[str, Any]:
        ul = clean_req_user.lower()
        self.proxy_pool.mark_good(win_entry.url)
        self.proxy_pool.set_sticky(
            clean_req_user,
            proxy_id=win_entry.id,
            proxy_url=win_entry.url,
            region=win_entry.region,
        )
        self._geo_retry_until.pop(ul, None)
        return {
            **parsed,
            "viaProxyUrl": win_entry.url,
            "viaProxyMasked": mask_proxy_url(win_entry.url),
            "unblockedProxyId": win_entry.id,
            "unblockedRegion": win_entry.region or win_entry.label or default_region_label,
            "wasGeoBannedDirect": True,
        }

    async def _unlock_stripchat_geoban(
        self,
        clean_req_user: str,
        encoded_user: str,
        *,
        force_probe: bool = False,
        refresh_proxies: bool = False,
        priority_only: bool = False,
    ) -> dict[str, Any] | None:
        ul = clean_req_user.lower()
        now_m = time.monotonic()
        if not priority_only and not force_probe and now_m < self._geo_retry_until.get(ul, 0.0):
            return None

        include_pub = (not priority_only) and self.proxy_pool.auto_public_enabled
        candidates = await self.proxy_pool.get_candidates(
            clean_req_user,
            self._http_get,
            include_public=include_pub,
            force_refresh=refresh_proxies,
        )
        if not candidates and include_pub:
            candidates = await self.proxy_pool.get_candidates(
                clean_req_user,
                self._http_get,
                include_public=True,
                force_refresh=True,
            )
        if not candidates:
            if not priority_only:
                self._geo_retry_until[ul] = now_m + 60.0
            return None

        banned_regions: set[str] = set()
        priority_cands = [c for c in candidates if c.source in {"sticky", "custom"}]
        public_cands = [c for c in candidates if c.source not in {"sticky", "custom"}]

        # 1. Test pre-pinned sticky / user custom candidates first (sticky succeeds in 1 hop ~0.25s!)
        for cand in priority_cands:
            reg = str(cand.region or "").upper()
            if reg and reg in banned_regions:
                continue
            t_sec = 2.8 if cand.source == "sticky" else 3.8
            kind, win_entry, parsed = await self._probe_single_proxy_stripchat(
                cand,
                encoded_user,
                clean_req_user,
                timeout_sec=t_sec,
            )
            if kind == "unlocked" and isinstance(parsed, dict):
                return self._finalize_unblocked_hit(
                    clean_req_user,
                    win_entry,
                    parsed,
                    default_region_label="Proxy",
                )
            if kind == "geobanned_region" and reg:
                banned_regions.add(reg)

        if priority_only or not public_cands:
            if not priority_only:
                self._geo_retry_until[ul] = time.monotonic() + 90.0
            return None

        # 2. First-Winner Race across 8 distinct priority countries simultaneously (NL, DE, SG, JP, GB, CA, FR, AU):
        #    First proxy to unlock at ~0.3s wins immediately and cancels the other 7 tasks!
        used_urls: set[str] = set()
        for _wave_idx in range(4):
            wave = self._select_diverse_country_wave(
                public_cands,
                used_urls=used_urls,
                banned_regions=banned_regions,
                wave_size=8,
            )
            if not wave:
                break
            tasks = [
                asyncio.create_task(
                    self._probe_single_proxy_stripchat(c, encoded_user, clean_req_user, timeout_sec=3.8)
                )
                for c in wave
            ]
            winner: tuple[Any, dict[str, Any]] | None = None
            try:
                for fut in asyncio.as_completed(tasks):
                    try:
                        res = await fut
                    except BaseException:
                        continue
                    if not isinstance(res, tuple) or len(res) != 3:
                        continue
                    kind, entry, payload = res
                    if kind == "unlocked" and isinstance(payload, dict):
                        winner = (entry, payload)
                        break
                    if kind == "geobanned_region" and entry.region:
                        banned_regions.add(str(entry.region).upper())
            finally:
                for t in tasks:
                    if not t.done():
                        t.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

            if winner is not None:
                win_entry, parsed = winner
                return self._finalize_unblocked_hit(
                    clean_req_user,
                    win_entry,
                    parsed,
                    default_region_label="Auto",
                )

        self._geo_retry_until[ul] = time.monotonic() + 90.0
        return None

    async def prepin_stripchat_region(
        self,
        username: str,
        *,
        refresh_proxies: bool = False,
    ) -> dict[str, Any] | None:
        """Discover and pin an unbanned region for a Geo-Banned streamer even while they are Offline."""
        clean_u = str(username or "").strip()
        if not clean_u:
            return None
        return await self._unlock_stripchat_geoban(
            clean_u,
            quote(clean_u, safe=""),
            force_probe=True,
            refresh_proxies=refresh_proxies,
        )

    def schedule_background_region_pin(
        self,
        username: str,
        on_pinned: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> bool:
        clean_u = str(username or "").strip()
        ul = clean_u.lower()
        if not clean_u or ul in self._bg_geo_inflight_users:
            return False
        has_any_source = self.proxy_pool.auto_public_enabled or any(
            p.enabled and not self.proxy_pool.is_bad(p.url) for p in self.proxy_pool.custom_proxies
        )
        if not has_any_source:
            return False

        self._bg_geo_inflight_users.add(ul)

        async def _runner() -> None:
            try:
                async with self._bg_geo_sem:
                    unlocked = await self.prepin_stripchat_region(clean_u)
                if unlocked and on_pinned is not None:
                    await on_pinned(unlocked)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            finally:
                self._bg_geo_inflight_users.discard(ul)

        task = asyncio.create_task(_runner())
        self._bg_geo_tasks.add(task)
        task.add_done_callback(self._bg_geo_tasks.discard)
        return True

    async def fetch_stripchat_model_info(
        self,
        username: str,
        *,
        known_model_id: str = "",
        _allow_id_fallback: bool = True,
        force_proxy_probe: bool = False,
        refresh_proxies: bool = False,
        fetch_offline_meta: bool = False,
    ) -> dict[str, Any]:
        clean_req_user = str(username).strip()
        clean_known_id = str(known_model_id or "").strip()
        encoded = quote(clean_req_user, safe="")
        domains = ("https://stripchat.com", "https://vi.stripchat.global")
        last_status = 0

        for domain in domains:
            try:
                status, html, final_url = await self._http_get_with_url(
                    f"{domain}/{encoded}",
                    {
                        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                        "Accept-Language": "en-US,en;q=0.9",
                    },
                    prefer_curl=True,
                )
                last_status = status
                if status == 429:
                    return {"ok": False, "rateLimited": True, "httpStatus": 429, "isOnline": False}
                if status == 404:
                    if _allow_id_fallback and clean_known_id.isdigit():
                        by_id = await self.fetch_stripchat_model_by_id(clean_known_id)
                        new_u = str(by_id.get("canonicalUsername") or "").strip()
                        if by_id.get("ok") and not by_id.get("isDeleted") and new_u and new_u.lower() != clean_req_user.lower():
                            return await self.fetch_stripchat_model_info(
                                new_u,
                                known_model_id=clean_known_id,
                                _allow_id_fallback=False,
                                force_proxy_probe=force_proxy_probe,
                            )
                    return {"ok": True, "rateLimited": False, "httpStatus": 404, "isOnline": False, "isLive": False, "roomStatus": "off", "streamName": None}
                if 200 <= status < 300:
                    m_mmp = re.search(r"https://mmp\.doppiocdn\.[^\"'\s/]+/player/mmp/[^\"'\s]+/main\.js", html)
                    mmp_script_url = m_mmp.group(0) if m_mmp else ""
                    if not mmp_script_url:
                        m_ver = re.search(r'"mmpVersion"\s*:\s*"(v[\d.]+)"', html)
                        if m_ver:
                            mmp_script_url = f"https://mmp.doppiocdn.com/player/mmp/{m_ver.group(1)}/main.js"
                    if mmp_script_url:
                        if _cached_pkey_at == 0.0:
                            await self._maybe_refresh_pkey(mmp_script_url)
                        else:
                            asyncio.create_task(self._maybe_refresh_pkey(mmp_script_url))

                    parsed = self._parse_stripchat_html(html, final_url, clean_req_user, status)
                    model_id = str(parsed.get("modelId") or "")

                    # Guard against old username being claimed by a different person when we know original modelId
                    if (
                        _allow_id_fallback
                        and clean_known_id.isdigit()
                        and model_id
                        and model_id != clean_known_id
                    ):
                        by_id = await self.fetch_stripchat_model_by_id(clean_known_id)
                        new_u = str(by_id.get("canonicalUsername") or "").strip()
                        if by_id.get("ok") and not by_id.get("isDeleted") and new_u and new_u.lower() != clean_req_user.lower():
                            return await self.fetch_stripchat_model_info(
                                new_u,
                                known_model_id=clean_known_id,
                                _allow_id_fallback=False,
                                force_proxy_probe=force_proxy_probe,
                            )

                    if parsed.get("isGeoBanned"):
                        # 1. Fast ~80ms unblocked API lookup by permanent numeric modelId FIRST:
                        #    Accurately distinguishes truly OFFLINE models from LIVE Geo-Banned models (including OBS/Mobile).
                        lookup_id = model_id or clean_known_id
                        by_id: dict[str, Any] = {}
                        if lookup_id.isdigit():
                            by_id = await self.fetch_stripchat_model_by_id(lookup_id)
                            if by_id.get("ok"):
                                parsed["modelId"] = lookup_id
                                parsed["canonicalUsername"] = by_id.get("canonicalUsername") or parsed["canonicalUsername"]
                                parsed["isOnline"] = bool(by_id.get("isOnline"))
                                parsed["isLive"] = bool(by_id.get("isLive"))
                                parsed["roomStatus"] = str(by_id.get("roomStatus") or parsed["roomStatus"])
                                parsed["isTicketShow"] = bool(parsed["isLive"] and parsed["roomStatus"] in {"ticketShow", "groupShow"})
                                if not parsed.get("avatarUrl") and by_id.get("avatarUrl"):
                                    parsed["avatarUrl"] = by_id["avatarUrl"]
                                if not parsed.get("statusChangedAt") and by_id.get("statusChangedAt"):
                                    parsed["statusChangedAt"] = by_id["statusChangedAt"]

                                # Attach any pre-pinned sticky region immediately (0ms lookup!)
                                sticky_now = self.proxy_pool.get_sticky(clean_req_user)
                                if sticky_now:
                                    parsed["unblockedRegion"] = str(sticky_now.get("region") or "Proxy")
                                    parsed["unblockedProxyId"] = str(sticky_now.get("proxyId") or "sticky")
                                    parsed["viaProxyUrl"] = str(sticky_now.get("proxyUrl") or "")

                                # 1a. Confirmed truly offline:
                                #     - Default polls return immediately (0 proxy requests) when statusChangedAt is already handled.
                                #     - When statusChangedAt is missing (models/{id} omits it) and fetch_offline_meta or force_proxy_probe
                                #       is requested, probe the pre-pinned sticky/custom proxy (1 fast hop) to read statusChangedAt from SSR.
                                if not parsed["isOnline"] and not parsed["isLive"]:
                                    if fetch_offline_meta and not parsed.get("statusChangedAt"):
                                        unlocked_off = await self._unlock_stripchat_geoban(
                                            clean_req_user,
                                            encoded,
                                            force_probe=force_proxy_probe,
                                            refresh_proxies=refresh_proxies,
                                            priority_only=True,
                                        )
                                        if unlocked_off:
                                            return {**unlocked_off, "confirmedOffline": True}
                                        if force_proxy_probe:
                                            unlocked_off_full = await self._unlock_stripchat_geoban(
                                                clean_req_user,
                                                encoded,
                                                force_probe=True,
                                                refresh_proxies=refresh_proxies,
                                            )
                                            if unlocked_off_full:
                                                return {**unlocked_off_full, "confirmedOffline": True}
                                    parsed["confirmedOffline"] = True
                                    return parsed

                                # 1b. Model IS live -> try pre-pinned sticky / user custom proxy first (1 fast hop ~0.25s)
                                unlocked_fast = await self._unlock_stripchat_geoban(
                                    clean_req_user,
                                    encoded,
                                    force_probe=force_proxy_probe,
                                    refresh_proxies=refresh_proxies,
                                    priority_only=True,
                                )
                                if unlocked_fast:
                                    return unlocked_fast

                                # 1c. Instant Direct-CDN fast path (~0.2s total to live video without waiting on 40 public proxies!)
                                if parsed.get("isOnline"):
                                    parsed["streamName"] = lookup_id
                                    parsed["directCdnByModelId"] = True
                                    self.schedule_background_region_pin(clean_req_user)
                                    return parsed

                        # 2. Fallback when modelId lookup is unavailable -> run 8-country First-Winner Race
                        unlocked = await self._unlock_stripchat_geoban(
                            clean_req_user,
                            encoded,
                            force_probe=force_proxy_probe,
                            refresh_proxies=refresh_proxies,
                        )
                        if unlocked:
                            return unlocked

                        if parsed.get("isOnline") and lookup_id.isdigit():
                            parsed["streamName"] = lookup_id
                            parsed["directCdnByModelId"] = True
                        return parsed

                    return parsed
            except Exception:
                continue

        return {"ok": False, "rateLimited": False, "httpStatus": last_status, "isOnline": False}

    async def _hls_get(self, url: str, headers: dict[str, str], proxy_url: str = "") -> tuple[int, str, bool]:
        """Fetch HLS playlist trying direct IP first (with curl_cffi fallback); only use proxy if direct is blocked/failed."""
        st, txt = 0, ""
        for use_curl in (False, True):
            if use_curl and _CurlAsyncSession is None:
                continue
            try:
                st, txt = await self._http_get(url, headers, prefer_curl=use_curl)
                if 200 <= st < 400 and is_valid_live_hls_playlist(txt):
                    return st, txt, False
            except Exception:
                st, txt = 0, ""
        if proxy_url:
            for use_curl in (False, True):
                if use_curl and _CurlAsyncSession is None:
                    continue
                try:
                    p_st, p_txt, _ = await self._http_get_via_proxy(
                        url,
                        proxy_url,
                        headers,
                        prefer_curl=use_curl,
                        timeout_sec=7.5,
                    )
                    if 200 <= p_st < 400 and is_valid_live_hls_playlist(p_txt):
                        return p_st, p_txt, True
                except Exception:
                    pass
        return st, txt, False

    async def get_stripchat_qualities(
        self,
        username: str,
        *,
        refresh_proxies: bool = False,
    ) -> list[dict[str, Any]]:
        ul_key = str(username or "").strip().lower()
        self._resolved_hls_proxy.pop(ul_key, None)
        self._last_resolve_diag.pop(ul_key, None)
        info = await self.fetch_stripchat_model_info(
            username,
            force_proxy_probe=True,
            refresh_proxies=refresh_proxies,
        )
        if not info.get("ok"):
            self._last_resolve_diag[ul_key] = {"reason": "network_error", "httpStatus": info.get("httpStatus", 0)}
            return []
        if not info.get("isOnline"):
            r_status = str(info.get("roomStatus") or "off")
            is_live_non_pub = bool(info.get("isLive")) and r_status not in {"off", "public"}
            self._last_resolve_diag[ul_key] = {
                "reason": "private_show" if is_live_non_pub else "offline",
                "roomStatus": r_status,
                "geoBanned": bool(info.get("isGeoBanned") or info.get("geoBanned")),
                "confirmedOffline": bool(info.get("confirmedOffline") or not info.get("isLive")),
                "modelId": str(info.get("modelId") or ""),
            }
            return []
        if not info.get("streamName"):
            self._last_resolve_diag[ul_key] = {
                "reason": "geoban_locked" if (info.get("isGeoBanned") or info.get("geoBanned")) else "no_stream",
                "roomStatus": str(info.get("roomStatus") or "public"),
                "geoBanned": bool(info.get("isGeoBanned") or info.get("geoBanned")),
                "modelId": str(info.get("modelId") or ""),
            }
            return []

        via_proxy_url = str(info.get("viaProxyUrl") or "").strip()
        ffmpeg_proxy_url = ""
        if via_proxy_url:
            self._resolved_hls_proxy[ul_key] = {
                "viaProxyUrl": via_proxy_url,
                "unblockedProxyId": info.get("unblockedProxyId") or "",
                "unblockedRegion": info.get("unblockedRegion") or "",
                "ffmpegProxyUrl": "",
            }
        elif info.get("directCdnByModelId"):
            self._resolved_hls_proxy[ul_key] = {
                "viaProxyUrl": "",
                "unblockedProxyId": "direct_cdn_id",
                "unblockedRegion": "Direct-CDN",
                "ffmpegProxyUrl": "",
            }

        stream_name = str(info["streamName"])
        bs = info.get("broadcastSettings") or {}
        api_fps = int(bs.get("fps") or 0)
        api_is_source = bool(bs.get("isSourcePreset"))
        api_height = int(bs.get("height") or 0)
        api_presets = list(bs.get("presets") or [])
        has_60 = api_fps >= 50
        pkey = _cached_pkey or DEFAULT_PLAYER_KEY

        master_q = f"?playlistType=standard&pkey={quote(pkey)}"
        master_candidates = [
            f"https://edge-hls.doppiocdn.org/hls/{stream_name}/master/{stream_name}_auto.m3u8{master_q}",
            f"https://edge-hls.doppiocdn.com/hls/{stream_name}/master/{stream_name}_auto.m3u8{master_q}",
            f"https://edge-hls.doppiocdn.org/hls/{stream_name}/master/{stream_name}.m3u8{master_q}",
            f"https://edge-hls.doppiocdn.com/hls/{stream_name}/master/{stream_name}.m3u8{master_q}",
            f"https://edge-hls.sacdnssedge.com/hls/{stream_name}/master/{stream_name}_auto.m3u8{master_q}",
            f"https://edge-hls.sacdnssedge.com/hls/{stream_name}/master/{stream_name}.m3u8{master_q}",
        ]

        hls_path = "b-hls-29"
        doppio_hls_domain = "media-hls.doppiocdn.org"
        parsed_hls_domain = ""
        seen: set[str] = set()
        qualities: list[dict[str, Any]] = []

        def est_bw(h: int, fps60: bool = False) -> int:
            mult = 1.5 if fps60 else 1.0
            if h >= 1080:
                return round(4500000 * mult)
            if h >= 960:
                return round(4000000 * mult)
            if h >= 720:
                return round(2500000 * mult)
            if h >= 540:
                return round(2000000 * mult)
            if h >= 480:
                return round(1500000 * mult)
            if h >= 360:
                return round(800000 * mult)
            return round(500000 * mult)

        escaped_sname = re.escape(stream_name)

        def parse_master(text: str, base_url: str) -> list[dict[str, Any]]:
            nonlocal hls_path, doppio_hls_domain, parsed_hls_domain
            out: list[dict[str, Any]] = []
            pm = re.search(r"/(b-hls-\d+)/", text)
            if pm:
                hls_path = pm.group(1)
            lines = text.splitlines()
            for i, raw in enumerate(lines):
                line = raw.strip()
                if not line.startswith("#EXT-X-STREAM-INF"):
                    continue
                url_line = ""
                for j in range(i + 1, min(i + 4, len(lines))):
                    cand_line = lines[j].strip()
                    if not cand_line:
                        continue
                    if not cand_line.startswith("#"):
                        url_line = cand_line
                    break
                if not url_line or "blurred" in url_line:
                    continue
                rm = re.search(r"RESOLUTION=(\d+)x(\d+)", line)
                bm = re.search(r"BANDWIDTH=(\d+)", line)
                fm = re.search(r"FRAME-RATE=([\d.]+)", line)
                nm = re.search(r'NAME="([^"]+)"', line)
                raw_name = nm.group(1).strip() if nm else ""
                is_src = raw_name.lower() == "source" or bool(
                    re.search(rf"/{escaped_sname}/{escaped_sname}\.m3u8|/([^/?#]+)/\1\.m3u8", url_line)
                )
                h = int(rm.group(2)) if rm else (api_height if is_src else int(re.match(r"(\d+)", raw_name).group(1)) if re.match(r"(\d+)", raw_name) else 0)
                if is_src and h <= 0:
                    h = api_height if api_height > 0 else 1080
                w = int(rm.group(1)) if rm else (int(bs.get("width") or 0) if (is_src and bs.get("width")) else round(h * 16 / 9))
                fr = round(float(fm.group(1))) if fm else (api_fps or 30)
                fps60 = fr >= 50 or "60" in raw_name
                q_str = "source" if is_src else re.sub(r"\s+", "", raw_name or f"{h}p{'60' if fps60 else ''}")
                bw = int(bm.group(1)) if bm else est_bw(h, fps60)
                resolved = normalize_stripchat_hls_url(
                    url_line if url_line.startswith("http") else urljoin(base_url, url_line),
                    pkey,
                )
                try:
                    host = urlsplit(resolved).hostname
                    if host:
                        parsed_hls_domain = host
                        if "doppiocdn." in host:
                            doppio_hls_domain = host
                except Exception:
                    pass
                if h > 0:
                    lbl = f"{h}p{' 60fps' if fps60 else ''} (nguồn)" if is_src else (f"{h}p 60fps" if fps60 else f"{h}p")
                    out.append({
                        "resolution": f"{w}x{h}",
                        "height": h,
                        "fps": fr,
                        "bandwidth": bw,
                        "label": lbl,
                        "qualityStr": q_str,
                        "url": resolved,
                        "isSource": is_src,
                    })
            return out

        hdrs = {"Origin": "https://stripchat.com", "Referer": "https://stripchat.com/"}
        direct_cdn_confirmed = False

        def _has_expected_top_quality() -> bool:
            if not qualities:
                return False
            has_src = any(q.get("isSource") for q in qualities)
            max_h = max((int(q.get("height") or 0) for q in qualities), default=0)
            if has_src and (api_height <= 0 or max_h >= api_height):
                return True
            if api_height > 0:
                return max_h >= api_height and (not api_is_source or has_src)
            return max_h >= 720 and has_src

        async def _try_master_candidates(proxy_u: str, candidates: list[str] | None = None) -> None:
            nonlocal ffmpeg_proxy_url, direct_cdn_confirmed
            for m_url in (candidates or master_candidates):
                try:
                    st, text, used_proxy_for_cdn = await self._hls_get(m_url, hdrs, proxy_url=proxy_u)
                    if 200 <= st < 300 and "#EXT-X-STREAM-INF" in text:
                        if used_proxy_for_cdn and proxy_u:
                            ffmpeg_proxy_url = proxy_u
                        else:
                            direct_cdn_confirmed = True
                        for item in parse_master(text, m_url):
                            if item["qualityStr"] not in seen:
                                seen.add(item["qualityStr"])
                                qualities.append(item)
                        if "doppiocdn." in m_url and _has_expected_top_quality():
                            break
                except Exception:
                    continue

        await _try_master_candidates(via_proxy_url)

        # Safety net: if Direct-CDN fast path was blocked on CDN, immediately run 8-country First-Winner Race and retry via winning proxy
        if not qualities and info.get("directCdnByModelId") and not via_proxy_url:
            clean_u = str(username or "").strip()
            unlocked_cdn = await self._unlock_stripchat_geoban(
                clean_u,
                quote(clean_u, safe=""),
                force_probe=True,
                refresh_proxies=refresh_proxies,
            )
            if unlocked_cdn and unlocked_cdn.get("viaProxyUrl"):
                via_proxy_url = str(unlocked_cdn["viaProxyUrl"]).strip()
                self._resolved_hls_proxy[ul_key] = {
                    "viaProxyUrl": via_proxy_url,
                    "unblockedProxyId": unlocked_cdn.get("unblockedProxyId") or "",
                    "unblockedRegion": unlocked_cdn.get("unblockedRegion") or "",
                    "ffmpegProxyUrl": "",
                }
                await _try_master_candidates(via_proxy_url)

        async def _probe_missing_presets() -> None:
            max_so_far = max((int(q.get("height") or 0) for q in qualities), default=0)
            probe_set: list[str] = []
            # Note: Stripchat often sets isSourcePreset=False (or omits broadcastSettings on directCdnByModelId)
            # even when 720p/1080p/1440p `source` exists on doppiocdn!
            if "source" not in seen:
                probe_set.append("source")
            if api_height > 0 and api_height > max_so_far:
                if has_60 and f"{api_height}p60" not in seen and f"{api_height}p60" not in probe_set:
                    probe_set.append(f"{api_height}p60")
                if f"{api_height}p" not in seen and f"{api_height}p" not in probe_set:
                    probe_set.append(f"{api_height}p")
            for p in api_presets:
                ps = str(p)
                if "blurred" not in ps and ps not in seen and ps not in probe_set:
                    probe_set.append(ps)
            # When stream is 2K/4K (>1080p) and master/presets lacked 1080p or 720p (e.g. Direct-CDN fast path),
            # probe 1080p and 720p on doppiocdn so 1080p/720p can be preferred over 2K/4K whenever available.
            if max(max_so_far, api_height) > 1080:
                for hd_preset in ("1080p60" if has_60 else "", "1080p", "720p60" if has_60 else "", "720p"):
                    if hd_preset and hd_preset not in seen and hd_preset not in probe_set:
                        probe_set.append(hd_preset)

            if not probe_set:
                return

            suffix = f"?playlistType=standard&pkey={quote(pkey)}&preferredVideoCodec=h264"
            media_domains: list[str] = []
            for dom in (doppio_hls_domain, "media-hls.doppiocdn.org", "media-hls.doppiocdn.com", parsed_hls_domain):
                if dom and dom not in media_domains:
                    media_domains.append(dom)

            async def _probe(q_str: str) -> dict[str, Any] | None:
                is_src = q_str == "source"
                # `source` is only reliably served by doppiocdn, never by sacdnssedge if sacdnssedge omitted it
                domains_to_try = [d for d in media_domains if "doppiocdn." in d] if is_src else media_domains
                if not domains_to_try:
                    domains_to_try = media_domains

                # Only fall back to proxy during preset probing if direct CDN wasn't confirmed or top quality is still missing
                probe_proxy = via_proxy_url if (not direct_cdn_confirmed or not _has_expected_top_quality()) else ""
                found = None
                for dom in domains_to_try:
                    base = (
                        f"https://{dom}/{hls_path}/{stream_name}/{stream_name}.m3u8"
                        if is_src
                        else f"https://{dom}/{hls_path}/{stream_name}/{stream_name}_{q_str}.m3u8"
                    )
                    for candidate in (base + suffix, base):
                        try:
                            st, txt, used_proxy_for_cdn = await self._hls_get(candidate, hdrs, proxy_url=probe_proxy)
                            if 200 <= st < 400 and is_valid_live_hls_playlist(txt):
                                if used_proxy_for_cdn and probe_proxy:
                                    nonlocal ffmpeg_proxy_url
                                    ffmpeg_proxy_url = probe_proxy
                                found = normalize_stripchat_hls_url(candidate, pkey)
                                break
                        except Exception:
                            pass
                    if found:
                        break
                if not found:
                    return None
                m_h = re.match(r"^(\d+)p", q_str)
                h = api_height if is_src else (int(m_h.group(1)) if m_h else 0)
                if is_src and h <= 0:
                    h = max(max_so_far, 720)
                if h <= 0:
                    return None
                w = int(bs.get("width") or 0) if (is_src and bs.get("width") and api_height == h) else round(h * 16 / 9)
                fps60 = has_60 if is_src else ("60" in q_str)
                fr = api_fps if has_60 else (60 if fps60 else 30)
                lbl = f"{h}p{' 60fps' if fps60 else ''} (nguồn)" if is_src else (f"{h}p 60fps" if fps60 else f"{h}p")
                return {
                    "resolution": f"{w}x{h}",
                    "height": h,
                    "fps": fr,
                    "bandwidth": est_bw(h, fps60),
                    "label": lbl,
                    "qualityStr": q_str,
                    "url": found,
                    "isSource": is_src,
                }

            probed = await asyncio.gather(*(_probe(p) for p in probe_set), return_exceptions=True)
            for item in probed:
                if isinstance(item, dict) and item["qualityStr"] not in seen:
                    seen.add(item["qualityStr"])
                    qualities.append(item)

        await _probe_missing_presets()

        # Warm-up guard: if SSR reports higher resolution (e.g. 720p) yet we only got 480p (common right as stream goes live),
        # retry doppiocdn master + source probe once after a brief pause before settling for a lower quality.
        max_detected_h = max((int(q.get("height") or 0) for q in qualities), default=0)
        if api_height > 0 and max_detected_h < api_height and "source" not in seen:
            await asyncio.sleep(1.0)
            await _try_master_candidates(via_proxy_url, master_candidates[:3])
            await _probe_missing_presets()
            max_detected_h = max((int(q.get("height") or 0) for q in qualities), default=0)

        for q in qualities:
            if q.get("isSource") and int(q.get("height") or 0) < max_detected_h:
                q["height"] = max_detected_h
                fps60 = int(q.get("fps") or 0) >= 50
                q["resolution"] = f"{round(max_detected_h * 16 / 9)}x{max_detected_h}"
                q["label"] = f"{max_detected_h}p{' 60fps' if fps60 else ''} (nguồn)"

        qualities.sort(
            key=preferred_quality_sort_key,
            reverse=True,
        )
        if qualities:
            best = qualities[0]
            qualities.insert(0, {
                "resolution": "auto",
                "height": 0,
                "bandwidth": 0,
                "label": f"Auto ({best['label']})",
                "url": best["url"],
                "isAuto": True,
                "actualQuality": best["qualityStr"],
            })
        if via_proxy_url:
            entry = self._resolved_hls_proxy.setdefault(ul_key, {})
            entry["ffmpegProxyUrl"] = ffmpeg_proxy_url
        if not qualities and (info.get("isGeoBanned") or info.get("geoBanned") or info.get("directCdnByModelId")):
            self._last_resolve_diag[ul_key] = {
                "reason": "geoban_locked",
                "roomStatus": str(info.get("roomStatus") or "public"),
                "geoBanned": True,
                "modelId": str(info.get("modelId") or ""),
            }
        return qualities

    async def fetch_chaturbate_info(self, username: str) -> dict[str, Any]:
        clean_req_user = str(username).strip()
        url = f"https://chaturbate.com/api/chatvideocontext/{quote(clean_req_user, safe='')}/"
        try:
            st, text, final_url = await self._http_get_with_url(
                url,
                {"Accept": "application/json", "Accept-Language": "en-US,en;q=0.9"},
            )
            if st == 429:
                return {"ok": False, "rateLimited": True, "httpStatus": 429, "isOnline": False}
            if 200 <= st < 300 and text:
                data = json.loads(text)
                canonical_u = str(data.get("broadcaster_username") or "").strip()
                if not canonical_u and final_url:
                    m_cb = re.search(r"/api/chatvideocontext/([^/?#]+)/?", final_url, re.IGNORECASE)
                    if m_cb:
                        canonical_u = m_cb.group(1).strip()
                effective_u = canonical_u or clean_req_user
                room_status = str(data.get("room_status") or "offline")
                hls_source = str(data.get("hls_source") or "")
                is_online = room_status == "public" or ("edge" in hls_source and ".m3u8" in hls_source)
                enc_u = quote(effective_u, safe="")
                return {
                    "ok": True,
                    "rateLimited": False,
                    "httpStatus": st,
                    "canonicalUsername": effective_u,
                    "modelId": str(data.get("broadcaster_uid") or ""),
                    "isOnline": is_online,
                    "isLive": is_online or room_status != "offline",
                    "isTicketShow": room_status in {"ticket", "group"},
                    "roomStatus": room_status,
                    "viewersCount": int(data.get("num_users") or 0),
                    "hlsSource": hls_source,
                    "avatarUrl": f"https://cbjpeg.stream.highwebmedia.com/stream?room={enc_u}",
                    "coverUrl": f"https://roomimg.stream.highwebmedia.com/ri/{enc_u}.jpg",
                }
        except Exception:
            pass
        return {"ok": False, "rateLimited": False, "isOnline": False}

    async def get_chaturbate_qualities(self, username: str) -> list[dict[str, Any]]:
        info = await self.fetch_chaturbate_info(username)
        playlist_url = str(info.get("hlsSource") or "")
        if not playlist_url:
            return []
        try:
            st, text = await self._http_get(playlist_url)
            if not (200 <= st < 300 and text):
                return []
            qualities: list[dict[str, Any]] = []
            lines = text.splitlines()
            for i, raw in enumerate(lines):
                line = raw.strip()
                if not line.startswith("#EXT-X-STREAM-INF"):
                    continue
                rm = re.search(r"RESOLUTION=(\d+)x(\d+)", line)
                bm = re.search(r"BANDWIDTH=(\d+)", line)
                fm = re.search(r"FRAME-RATE=([\d.]+)", line)
                s_url = lines[i + 1].strip() if i + 1 < len(lines) else ""
                if rm and s_url and not s_url.startswith("#"):
                    h = int(rm.group(2))
                    bw = int(bm.group(1)) if bm else 0
                    fr = round(float(fm.group(1))) if fm else 30
                    fps60 = fr >= 50
                    qualities.append({
                        "resolution": f"{rm.group(1)}x{rm.group(2)}",
                        "height": h,
                        "fps": fr,
                        "bandwidth": bw,
                        "label": f"{h}p 60fps" if fps60 else f"{h}p",
                        "url": s_url if s_url.startswith("http") else urljoin(playlist_url, s_url),
                    })
            qualities.sort(
                key=preferred_quality_sort_key,
                reverse=True,
            )
            if qualities:
                best = qualities[0]
                qualities.insert(0, {
                    "resolution": "auto",
                    "height": 0,
                    "bandwidth": 0,
                    "label": f"Auto ({best['label']})",
                    "url": best["url"],
                    "isAuto": True,
                })
            return qualities
        except Exception:
            return []

    async def fetch_presence(
        self,
        username: str,
        platform: str,
        *,
        known_model_id: str = "",
        force_proxy_probe: bool = False,
        fetch_offline_meta: bool = False,
    ) -> dict[str, Any]:
        plat = str(platform or "stripchat").strip().lower()
        if plat == "chaturbate":
            info = await self.fetch_chaturbate_info(username)
        else:
            info = await self.fetch_stripchat_model_info(
                username,
                known_model_id=known_model_id,
                force_proxy_probe=force_proxy_probe,
                fetch_offline_meta=fetch_offline_meta,
            )
        if not info.get("ok"):
            return {"ok": False, "rateLimited": bool(info.get("rateLimited"))}
        canonical_u = str(info.get("canonicalUsername") or username).strip() or username
        return {
            "ok": True,
            "username": canonical_u,
            "requestedUsername": username,
            "canonicalUsername": canonical_u,
            "previousUsername": str(info.get("previousUsername") or "").strip(),
            "modelId": str(info.get("modelId") or "").strip(),
            "platform": plat,
            "isOnline": bool(info.get("isOnline")),
            "isLive": bool(info.get("isLive")),
            "isTicketShow": bool(info.get("isTicketShow")),
            "roomStatus": str(info.get("roomStatus") or ("public" if info.get("isOnline") else "off")),
            "ticketRate": int(info.get("ticketRate") or 0),
            "privateRate": int(info.get("privateRate") or 0),
            "maxQuality": info.get("maxQuality"),
            "viewerCount": int(info.get("viewersCount") or 0),
            "statusChangedAt": info.get("statusChangedAt"),
            "avatarUrl": info.get("avatarUrl") or None,
            "coverUrl": info.get("coverUrl") or None,
            "geoBanned": bool(info.get("geoBanned") or info.get("isGeoBanned")),
            "confirmedOffline": bool(info.get("confirmedOffline")),
            "unblockedRegion": str(info.get("unblockedRegion") or ("Direct-CDN" if info.get("directCdnByModelId") else "")),
            "unblockedProxyId": str(info.get("unblockedProxyId") or ""),
            "unblockedProxyUrl": str(info.get("viaProxyUrl") or ""),
            "wasGeoBannedDirect": bool(info.get("wasGeoBannedDirect")),
            "checkedAt": int(time.time() * 1000),
        }

    async def resolve_stream_url(
        self,
        username: str,
        platform: str,
        quality_label: str = "Auto",
        *,
        refresh_proxies: bool = False,
    ) -> dict[str, Any]:
        plat = str(platform or "stripchat").strip().lower()
        qualities = (
            await self.get_chaturbate_qualities(username)
            if plat == "chaturbate"
            else await self.get_stripchat_qualities(username, refresh_proxies=refresh_proxies)
        )
        if not qualities:
            diag = self._last_resolve_diag.get(str(username or "").strip().lower(), {})
            return {"online": False, **diag}
        chosen = find_matching_quality(qualities, quality_label, "") or qualities[0]
        proxy_meta = self._resolved_hls_proxy.get(str(username or "").strip().lower(), {})
        return {
            "online": True,
            "qualityUrl": chosen["url"],
            "qualityLabel": chosen.get("label") or quality_label or "Auto",
            "headers": (
                {"Origin": "https://stripchat.com", "Referer": "https://stripchat.com/"}
                if plat == "stripchat"
                else {}
            ),
            "qualities": qualities,
            "proxyUrl": str(proxy_meta.get("ffmpegProxyUrl") or ""),
            "unblockedRegion": str(proxy_meta.get("unblockedRegion") or ""),
            "unblockedProxyId": str(proxy_meta.get("unblockedProxyId") or ""),
            "unblockedProxyUrl": str(proxy_meta.get("viaProxyUrl") or ""),
        }

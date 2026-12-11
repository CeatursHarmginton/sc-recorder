from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import httpx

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
    if norm_prev == "source" or re.search(r"nguồn|source", previous_label or "", re.IGNORECASE):
        by_src = next((q for q in qualities if not q.get("isAuto") and (q.get("isSource") or q.get("qualityStr") == "source")), None)
        if by_src:
            return by_src
    if norm_prev:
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
            by_h = next((q for q in qualities if not q.get("isAuto") and int(q.get("height") or 0) == target_h), None)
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


class StreamResolver:
    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=8.0, read=10.0, write=8.0, pool=10.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            follow_redirects=True,
            headers={"User-Agent": CHROME_UA},
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _http_get(self, url: str, headers: dict[str, str] | None = None, *, prefer_curl: bool = False) -> tuple[int, str]:
        req_headers = {"User-Agent": CHROME_UA, **(headers or {})}
        if prefer_curl and _CurlAsyncSession is not None:
            try:
                async with _CurlAsyncSession(impersonate="chrome", timeout=9) as sess:
                    r = await sess.get(url, headers=req_headers)
                    return int(r.status_code), str(r.text or "")
            except Exception:
                pass
        resp = await self._client.get(url, headers=req_headers)
        return int(resp.status_code), str(resp.text or "")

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

    async def fetch_stripchat_model_info(self, username: str) -> dict[str, Any]:
        encoded = quote(str(username).strip(), safe="")
        domains = ("https://stripchat.com", "https://vi.stripchat.global")
        last_status = 0

        for domain in domains:
            try:
                status, html = await self._http_get(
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
                    return {"ok": True, "rateLimited": False, "httpStatus": 404, "isOnline": False, "isLive": False, "roomStatus": "off", "streamName": None}
                if 200 <= status < 300:
                    m_mmp = re.search(r"https://mmp\.doppiocdn\.com/player/mmp/[^\"'\s]+/main\.js", html)
                    if m_mmp:
                        if _cached_pkey_at == 0.0:
                            await self._maybe_refresh_pkey(m_mmp.group(0))
                        else:
                            asyncio.create_task(self._maybe_refresh_pkey(m_mmp.group(0)))

                    state = extract_stripchat_state(html)
                    is_online = False
                    is_live = False
                    stream_name = None
                    room_status = "off"
                    avatar_url = None
                    cover_url = None
                    viewers_count = 0
                    ticket_rate = 0
                    private_rate = 0
                    broadcast_settings: dict[str, Any] = {}

                    if state and (state.get("viewCam") or state.get("viewCamBase")):
                        vc = state.get("viewCam") or {}
                        vcb = state.get("viewCamBase") or {}
                        vcb_model = vcb.get("model") or {}
                        vc_model = vc.get("model") or {}
                        bs = vcb.get("broadcastSettings") or {}

                        room_status = str(vcb_model.get("status") or vc_model.get("status") or "off")
                        is_live = bool(vcb_model.get("isLive") or vc_model.get("isLive"))
                        is_online = (vc.get("isCamAvailable") is True) or (
                            vcb_model.get("isLive") is True and room_status == "public"
                        )
                        raw_sname = vcb_model.get("streamName") or vcb_model.get("id")
                        stream_name = str(raw_sname) if raw_sname else None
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
                    max_quality = clean_presets[0] if clean_presets else (
                        f"{broadcast_settings['height']}p" if broadcast_settings.get("height") else None
                    )
                    return {
                        "ok": True,
                        "rateLimited": False,
                        "httpStatus": status,
                        "isOnline": is_online,
                        "isLive": is_live,
                        "isTicketShow": is_live and room_status in {"ticketShow", "groupShow"},
                        "roomStatus": room_status,
                        "streamName": stream_name,
                        "avatarUrl": avatar_url,
                        "coverUrl": cover_url,
                        "viewersCount": viewers_count,
                        "ticketRate": ticket_rate,
                        "privateRate": private_rate,
                        "broadcastSettings": broadcast_settings,
                        "maxQuality": max_quality,
                    }
            except Exception:
                continue

        return {"ok": False, "rateLimited": False, "httpStatus": last_status, "isOnline": False}

    async def get_stripchat_qualities(self, username: str) -> list[dict[str, Any]]:
        info = await self.fetch_stripchat_model_info(username)
        if not info.get("ok") or not info.get("isOnline") or not info.get("streamName"):
            return []

        stream_name = str(info["streamName"])
        bs = info.get("broadcastSettings") or {}
        api_fps = int(bs.get("fps") or 0)
        api_is_source = bool(bs.get("isSourcePreset"))
        api_height = int(bs.get("height") or 0)
        api_presets = list(bs.get("presets") or [])
        has_60 = api_fps >= 50
        pkey = _cached_pkey or DEFAULT_PLAYER_KEY

        master_candidates = [
            f"https://edge-hls.doppiocdn.org/hls/{stream_name}/master/{stream_name}_auto.m3u8?playlistType=standard&pkey={quote(pkey)}",
            f"https://edge-hls.sacdnssedge.com/hls/{stream_name}/master/{stream_name}_auto.m3u8?playlistType=standard&pkey={quote(pkey)}",
            f"https://edge-hls.sacdnssedge.com/hls/{stream_name}/master/{stream_name}.m3u8",
        ]

        hls_path = "b-hls-29"
        hls_domain = "media-hls.doppiocdn.org"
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

        def parse_master(text: str, base_url: str) -> list[dict[str, Any]]:
            nonlocal hls_path, hls_domain
            out: list[dict[str, Any]] = []
            pm = re.search(r"/(b-hls-\d+)/", text)
            if pm:
                hls_path = pm.group(1)
            lines = text.splitlines()
            for i, raw in enumerate(lines):
                line = raw.strip()
                if not line.startswith("#EXT-X-STREAM-INF"):
                    continue
                url_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
                if not url_line or url_line.startswith("#") or "blurred" in url_line:
                    continue
                rm = re.search(r"RESOLUTION=(\d+)x(\d+)", line)
                bm = re.search(r"BANDWIDTH=(\d+)", line)
                fm = re.search(r"FRAME-RATE=([\d.]+)", line)
                nm = re.search(r'NAME="([^"]+)"', line)
                raw_name = nm.group(1).strip() if nm else ""
                is_src = raw_name.lower() == "source" or bool(re.search(r"/(\d+)/\1\.m3u8", url_line))
                h = int(rm.group(2)) if rm else (api_height if is_src else int(re.match(r"(\d+)", raw_name).group(1)) if re.match(r"(\d+)", raw_name) else 0)
                if is_src and h <= 0:
                    h = api_height if api_height > 0 else 1080
                w = int(rm.group(1)) if rm else (int(bs.get("width") or 0) if (is_src and bs.get("width")) else round(h * 16 / 9))
                fr = round(float(fm.group(1))) if fm else (api_fps or 30)
                fps60 = fr >= 50 or "60" in raw_name
                q_str = "source" if is_src else re.sub(r"\s+", "", raw_name or f"{h}p{'60' if fps60 else ''}")
                bw = int(bm.group(1)) if bm else est_bw(h, fps60)
                resolved = url_line if url_line.startswith("http") else urljoin(base_url, url_line)
                try:
                    host = urlsplit(resolved).hostname
                    if host:
                        hls_domain = host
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
        for m_url in master_candidates:
            try:
                st, text = await self._http_get(m_url, hdrs)
                if 200 <= st < 300 and "#EXT-X-STREAM-INF" in text:
                    for item in parse_master(text, m_url):
                        if item["qualityStr"] not in seen:
                            seen.add(item["qualityStr"])
                            qualities.append(item)
                    if "doppiocdn.org" in m_url or any(q["height"] >= 720 for q in qualities):
                        break
            except Exception:
                continue

        probe_set: list[str] = []
        if api_is_source and api_height > 0 and "source" not in seen:
            probe_set.append("source")
        for p in api_presets:
            ps = str(p)
            if "blurred" not in ps and ps not in seen and ps not in probe_set:
                probe_set.append(ps)

        if probe_set:
            suffix = f"?playlistType=standard&pkey={quote(pkey)}&preferredVideoCodec=h264"

            async def _probe(q_str: str) -> dict[str, Any] | None:
                base = (
                    f"https://{hls_domain}/{hls_path}/{stream_name}/{stream_name}.m3u8"
                    if q_str == "source"
                    else f"https://{hls_domain}/{hls_path}/{stream_name}/{stream_name}_{q_str}.m3u8"
                )
                found = None
                for candidate in (base + suffix, base):
                    try:
                        st, txt = await self._http_get(candidate, hdrs)
                        if 200 <= st < 400 and "#EXTM3U" in txt:
                            found = candidate
                            break
                    except Exception:
                        pass
                if not found:
                    return None
                is_src = q_str == "source"
                m_h = re.match(r"^(\d+)p", q_str)
                h = api_height if is_src else (int(m_h.group(1)) if m_h else 0)
                if h <= 0:
                    return None
                fps60 = has_60 if is_src else ("60" in q_str)
                fr = api_fps if has_60 else (60 if fps60 else 30)
                lbl = f"{h}p{' 60fps' if fps60 else ''} (nguồn)" if is_src else (f"{h}p 60fps" if fps60 else f"{h}p")
                return {
                    "resolution": f"{round(h * 16 / 9)}x{h}",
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

        max_detected_h = max((int(q.get("height") or 0) for q in qualities), default=0)
        for q in qualities:
            if q.get("isSource") and int(q.get("height") or 0) < max_detected_h:
                q["height"] = max_detected_h

        qualities.sort(
            key=lambda q: (
                int(q.get("height") or 0),
                1 if q.get("isSource") else 0,
                int(q.get("fps") or 0),
                int(q.get("bandwidth") or 0),
            ),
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
        return qualities

    async def fetch_chaturbate_info(self, username: str) -> dict[str, Any]:
        url = f"https://chaturbate.com/api/chatvideocontext/{quote(str(username).strip(), safe='')}/"
        try:
            st, text = await self._http_get(url, {"Accept": "application/json", "Accept-Language": "en-US,en;q=0.9"})
            if st == 429:
                return {"ok": False, "rateLimited": True, "httpStatus": 429, "isOnline": False}
            if 200 <= st < 300 and text:
                data = json.loads(text)
                room_status = str(data.get("room_status") or "offline")
                hls_source = str(data.get("hls_source") or "")
                is_online = room_status == "public" or ("edge" in hls_source and ".m3u8" in hls_source)
                enc_u = quote(str(username).strip(), safe='')
                return {
                    "ok": True,
                    "rateLimited": False,
                    "httpStatus": st,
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
                key=lambda q: (int(q.get("height") or 0), int(q.get("fps") or 0), int(q.get("bandwidth") or 0)),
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

    async def fetch_presence(self, username: str, platform: str) -> dict[str, Any]:
        plat = str(platform or "stripchat").strip().lower()
        if plat == "chaturbate":
            info = await self.fetch_chaturbate_info(username)
        else:
            info = await self.fetch_stripchat_model_info(username)
        if not info.get("ok"):
            return {"ok": False, "rateLimited": bool(info.get("rateLimited"))}
        return {
            "ok": True,
            "username": username,
            "platform": plat,
            "isOnline": bool(info.get("isOnline")),
            "isLive": bool(info.get("isLive")),
            "isTicketShow": bool(info.get("isTicketShow")),
            "roomStatus": str(info.get("roomStatus") or ("public" if info.get("isOnline") else "off")),
            "ticketRate": int(info.get("ticketRate") or 0),
            "privateRate": int(info.get("privateRate") or 0),
            "maxQuality": info.get("maxQuality"),
            "viewerCount": int(info.get("viewersCount") or 0),
            "avatarUrl": info.get("avatarUrl") or None,
            "coverUrl": info.get("coverUrl") or None,
            "checkedAt": int(time.time() * 1000),
        }

    async def resolve_stream_url(self, username: str, platform: str, quality_label: str = "Auto") -> dict[str, Any]:
        plat = str(platform or "stripchat").strip().lower()
        qualities = (
            await self.get_chaturbate_qualities(username)
            if plat == "chaturbate"
            else await self.get_stripchat_qualities(username)
        )
        if not qualities:
            return {"online": False}
        chosen = find_matching_quality(qualities, quality_label, "") or qualities[0]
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
        }

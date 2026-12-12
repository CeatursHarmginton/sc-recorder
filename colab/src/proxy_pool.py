from __future__ import annotations

import asyncio
import json
import re
import socket
import struct
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable
from urllib.parse import unquote, urlparse

PUBLIC_PROXY_CACHE_TTL = 420.0
BAD_PROXY_COOLDOWN_SEC = 180.0
MAX_PUBLIC_PROXY_CANDIDATES = 64
FIRST_WINNER_RACE_COUNTRIES: tuple[str, ...] = ("NL", "DE", "SG", "JP", "GB", "CA", "FR", "AU")

REGION_FULL_NAMES_VI: dict[str, str] = {
    "NL": "Hà Lan",
    "DE": "Đức",
    "SG": "Singapore",
    "JP": "Nhật Bản",
    "GB": "Anh",
    "UK": "Anh",
    "CA": "Canada",
    "FR": "Pháp",
    "AU": "Úc",
    "KR": "Hàn Quốc",
    "TW": "Đài Loan",
    "HK": "Hồng Kông",
    "PL": "Ba Lan",
    "BR": "Brazil",
    "US": "Mỹ",
    "VN": "Việt Nam",
    "TH": "Thái Lan",
    "ID": "Indonesia",
    "MY": "Malaysia",
    "PH": "Philippines",
    "IN": "Ấn Độ",
    "CH": "Thụy Sĩ",
    "SE": "Thụy Điển",
    "NO": "Na Uy",
    "FI": "Phần Lan",
    "ES": "Tây Ban Nha",
    "IT": "Ý",
    "RO": "Romania",
    "TR": "Thổ Nhĩ Kỳ",
}


def format_region_name(region: str) -> str:
    raw = str(region or "").strip()
    if not raw:
        return ""
    up = raw.upper()
    if up in REGION_FULL_NAMES_VI:
        return REGION_FULL_NAMES_VI[up]
    return raw


def normalize_proxy_url(raw_url: str, *, protocol_hint: str = "") -> str:
    s = str(raw_url or "").strip()
    if not s:
        return ""
    if "://" not in s:
        proto = (protocol_hint or "http").strip().lower()
        if proto not in {"http", "https", "socks5", "socks5h"}:
            proto = "http"
        s = f"{proto}://{s}"
    try:
        parsed = urlparse(s)
        scheme = (parsed.scheme or "http").lower()
        if scheme not in {"http", "https", "socks5", "socks5h"}:
            return ""
        if not parsed.hostname or not parsed.port:
            return ""
        return s
    except Exception:
        return ""


def mask_proxy_url(raw_url: str) -> str:
    s = str(raw_url or "").strip()
    if not s:
        return ""
    try:
        p = urlparse(s)
        if not p.hostname:
            return ""
        port_part = f":{p.port}" if p.port else ""
        auth_part = "***@" if (p.username or p.password) else ""
        return f"{p.scheme}://{auth_part}{p.hostname}{port_part}"
    except Exception:
        return ""


@dataclass
class ProxyEntry:
    id: str
    url: str
    region: str = ""
    label: str = ""
    source: str = "custom"  # custom | public | sticky
    enabled: bool = True

    def masked_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "urlMasked": mask_proxy_url(self.url),
            "region": self.region,
            "label": self.label or self.region or mask_proxy_url(self.url),
            "source": self.source,
            "enabled": self.enabled,
        }


class GeoProxyPool:
    """
    Zero-config hybrid Geo-Bypass proxy pool:
    1) Optional user-provided custom proxies (HTTP / HTTPS / SOCKS5)
    2) Built-in live public proxy harvester (ProxyScrape + Geonode)
    3) Per-streamer sticky unblocked proxy/region cache
    """

    def __init__(self) -> None:
        self.auto_public_enabled: bool = True
        self.custom_proxies: list[ProxyEntry] = []
        self.public_proxies: list[ProxyEntry] = []
        self._last_public_fetch_at: float = 0.0
        self._public_fetch_lock = asyncio.Lock()
        self._bad_until: dict[str, float] = {}
        self._sticky_by_user: dict[str, dict[str, Any]] = {}

    def sync_from_config(self, config: dict[str, Any] | None) -> None:
        if not isinstance(config, dict):
            return
        settings = config.get("settings") or {}
        if isinstance(settings, dict):
            if "autoPublicProxyEnabled" in settings:
                self.auto_public_enabled = bool(settings.get("autoPublicProxyEnabled", True))
            raw_list = settings.get("geoProxyPool")
            if isinstance(raw_list, list):
                next_custom: list[ProxyEntry] = []
                for idx, item in enumerate(raw_list):
                    if isinstance(item, str):
                        clean_u = normalize_proxy_url(item)
                        if not clean_u:
                            continue
                        next_custom.append(
                            ProxyEntry(
                                id=f"custom_{idx + 1}",
                                url=clean_u,
                                region="",
                                label=mask_proxy_url(clean_u),
                                source="custom",
                                enabled=True,
                            )
                        )
                    elif isinstance(item, dict):
                        raw_u = str(item.get("url") or "").strip()
                        if not raw_u:
                            continue
                        clean_u = normalize_proxy_url(raw_u, protocol_hint=str(item.get("protocol") or ""))
                        if not clean_u:
                            continue
                        next_custom.append(
                            ProxyEntry(
                                id=str(item.get("id") or f"custom_{idx + 1}"),
                                url=clean_u,
                                region=str(item.get("region") or "").strip().upper(),
                                label=str(item.get("label") or "").strip() or mask_proxy_url(clean_u),
                                source="custom",
                                enabled=bool(item.get("enabled", True)),
                            )
                        )
                self.custom_proxies = next_custom

        meta_map = config.get("meta") or {}
        if isinstance(meta_map, dict):
            self.load_sticky_from_meta(meta_map)

    def load_sticky_from_meta(self, meta_map: dict[str, Any]) -> None:
        for uname, m in meta_map.items():
            if not isinstance(m, dict):
                continue
            ul = str(uname or "").strip().lower()
            if not ul:
                continue
            p_url = normalize_proxy_url(str(m.get("unblockedProxyUrl") or ""))
            p_id = str(m.get("unblockedProxyId") or "").strip()
            region = str(m.get("unblockedRegion") or "").strip().upper()
            if not p_url and p_id:
                hit = next((p for p in self.custom_proxies if p.id == p_id and p.enabled), None)
                if hit:
                    p_url = hit.url
                    region = region or hit.region
            if p_url:
                self._sticky_by_user[ul] = {
                    "proxyId": p_id,
                    "proxyUrl": p_url,
                    "region": region,
                    "verifiedAt": int(m.get("unblockedProxyVerifiedAt") or 0),
                }

    def set_sticky(self, username: str, *, proxy_id: str = "", proxy_url: str = "", region: str = "") -> dict[str, Any] | None:
        ul = str(username or "").strip().lower()
        clean_u = normalize_proxy_url(proxy_url)
        if not ul or not clean_u:
            return None
        info = {
            "proxyId": str(proxy_id or "").strip(),
            "proxyUrl": clean_u,
            "region": str(region or "").strip().upper(),
            "verifiedAt": int(time.time() * 1000),
        }
        self._sticky_by_user[ul] = info
        return info

    def get_sticky(self, username: str) -> dict[str, Any] | None:
        ul = str(username or "").strip().lower()
        info = self._sticky_by_user.get(ul)
        if not info:
            return None
        u = str(info.get("proxyUrl") or "")
        if not u or self.is_bad(u):
            return None
        return info

    def rotate_away_from_sticky(self, username: str, cooldown_sec: float = 120.0) -> bool:
        """Temporarily cool down and clear a streamer's sticky proxy so the next resolve picks a fresh proxy/region."""
        ul = str(username or "").strip().lower()
        info = self._sticky_by_user.pop(ul, None)
        if not info:
            return False
        u = str(info.get("proxyUrl") or "").strip()
        if u:
            self.mark_bad(u, cooldown_sec=cooldown_sec)
        return True

    def is_bad(self, proxy_url: str) -> bool:
        return time.monotonic() < self._bad_until.get(proxy_url, 0.0)

    def mark_bad(self, proxy_url: str, cooldown_sec: float = BAD_PROXY_COOLDOWN_SEC) -> None:
        if proxy_url:
            self._bad_until[proxy_url] = time.monotonic() + max(30.0, cooldown_sec)

    def mark_good(self, proxy_url: str) -> None:
        if proxy_url:
            self._bad_until.pop(proxy_url, None)

    async def refresh_public_proxies(
        self,
        fetch_text_fn: Callable[[str], Awaitable[tuple[int, str]]],
        *,
        force: bool = False,
    ) -> list[ProxyEntry]:
        if not self.auto_public_enabled:
            return []
        now = time.monotonic()
        alive_cached = [p for p in self.public_proxies if not self.is_bad(p.url)]
        if not force and alive_cached and (now - self._last_public_fetch_at < PUBLIC_PROXY_CACHE_TTL):
            return alive_cached

        async with self._public_fetch_lock:
            now2 = time.monotonic()
            alive_cached = [p for p in self.public_proxies if not self.is_bad(p.url)]
            if not force and alive_cached and (now2 - self._last_public_fetch_at < PUBLIC_PROXY_CACHE_TTL):
                return alive_cached

            collected: list[ProxyEntry] = []
            seen_urls: set[str] = set()

            def _add(url_str: str, region: str = "") -> None:
                clean = normalize_proxy_url(url_str)
                if not clean or clean in seen_urls or self.is_bad(clean):
                    return
                seen_urls.add(clean)
                reg = str(region or "").strip().upper()
                collected.append(
                    ProxyEntry(
                        id=f"auto_{(reg or 'pub').lower()}_{len(collected) + 1}",
                        url=clean,
                        region=reg,
                        label=f"Auto-{reg}" if reg else f"Auto-{len(collected) + 1}",
                        source="public",
                        enabled=True,
                    )
                )

            # 1. ProxyScrape (8 gold First-Winner Race countries first: NL, DE, SG, JP, GB, CA, FR, AU)
            country_batches = [*FIRST_WINNER_RACE_COUNTRIES, "KR", "TW", "PL", "BR", "US"]
            by_country: dict[str, list[ProxyEntry]] = {cc: [] for cc in country_batches}

            async def _fetch_country(cc: str) -> tuple[str, int, str]:
                api_url = (
                    "https://api.proxyscrape.com/v2/?request=displayproxies"
                    f"&protocol=http&timeout=4000&country={cc}&ssl=yes&anonymity=elite,anonymous"
                )
                st, body = await fetch_text_fn(api_url)
                return cc, st, body

            cc_results = await asyncio.gather(
                *(_fetch_country(cc) for cc in country_batches),
                return_exceptions=True,
            )
            for res in cc_results:
                if not isinstance(res, tuple) or len(res) != 3:
                    continue
                cc, st, body = res
                if 200 <= st < 300 and body:
                    bucket = by_country.setdefault(cc, [])
                    for ln in body.splitlines():
                        hp = ln.strip()
                        if re.match(r"^\d{1,3}(?:\.\d{1,3}){3}:\d{2,5}$", hp):
                            clean = normalize_proxy_url(f"http://{hp}")
                            if clean and clean not in seen_urls and not self.is_bad(clean):
                                seen_urls.add(clean)
                                bucket.append(
                                    ProxyEntry(
                                        id=f"auto_{cc.lower()}_{len(bucket) + 1}",
                                        url=clean,
                                        region=cc,
                                        label=f"Auto-{cc}",
                                        source="public",
                                        enabled=True,
                                    )
                                )
                                if len(bucket) >= 5:
                                    break

            # Round-robin interleave across countries so batch 1 immediately probes distinct regions
            max_depth = max((len(v) for v in by_country.values()), default=0)
            for depth in range(max_depth):
                for cc in country_batches:
                    bucket = by_country.get(cc) or []
                    if depth < len(bucket):
                        collected.append(bucket[depth])
                        if len(collected) >= MAX_PUBLIC_PROXY_CANDIDATES:
                            break
                if len(collected) >= MAX_PUBLIC_PROXY_CANDIDATES:
                    break

            # 2. Geonode JSON fallback (diverse http & socks5 across multiple regions)
            if len(collected) < 24:
                try:
                    geo_url = (
                        "https://proxylist.geonode.com/api/proxy-list"
                        "?limit=50&page=1&sort_by=lastChecked&sort_type=desc"
                        "&protocols=http%2Csocks5&country=NL,DE,SG,JP,GB,CA,FR,AU,KR,TW,PL,BR,US"
                    )
                    st, body = await fetch_text_fn(geo_url)
                    if 200 <= st < 300 and body:
                        data = json.loads(body)
                        for row in (data.get("data") or []):
                            ip = str(row.get("ip") or "").strip()
                            port = str(row.get("port") or "").strip()
                            cc = str(row.get("country") or "").strip().upper()
                            protos = [str(x).lower() for x in (row.get("protocols") or [])]
                            proto = "http" if "http" in protos else ("socks5" if "socks5" in protos else "")
                            if ip and port and proto:
                                _add(f"{proto}://{ip}:{port}", cc)
                            if len(collected) >= MAX_PUBLIC_PROXY_CANDIDATES:
                                break
                except Exception:
                    pass

            # 3. ProxyScrape SOCKS5 multi-country fallback if still scarce
            if len(collected) < 20:
                try:
                    s5_url = (
                        "https://api.proxyscrape.com/v2/?request=displayproxies"
                        "&protocol=socks5&timeout=4000&country=NL,DE,SG,JP,GB,CA,FR,AU"
                    )
                    st, body = await fetch_text_fn(s5_url)
                    if 200 <= st < 300 and body:
                        for ln in body.splitlines():
                            hp = ln.strip()
                            if re.match(r"^\d{1,3}(?:\.\d{1,3}){3}:\d{2,5}$", hp):
                                _add(f"socks5://{hp}", "GL")
                            if len(collected) >= MAX_PUBLIC_PROXY_CANDIDATES:
                                break
                except Exception:
                    pass

            if collected:
                self.public_proxies = collected[:MAX_PUBLIC_PROXY_CANDIDATES]
                self._last_public_fetch_at = time.monotonic()
            return self.public_proxies

    async def get_candidates(
        self,
        username: str,
        fetch_text_fn: Callable[[str], Awaitable[tuple[int, str]]] | None = None,
        *,
        include_public: bool = True,
        force_refresh: bool = False,
    ) -> list[ProxyEntry]:
        out: list[ProxyEntry] = []
        seen: set[str] = set()

        sticky = self.get_sticky(username)
        if sticky:
            u = str(sticky["proxyUrl"])
            seen.add(u)
            out.append(
                ProxyEntry(
                    id=str(sticky.get("proxyId") or "sticky"),
                    url=u,
                    region=str(sticky.get("region") or ""),
                    label=f"Sticky-{sticky.get('region') or 'saved'}",
                    source="sticky",
                    enabled=True,
                )
            )

        for entry in self.custom_proxies:
            if not entry.enabled or entry.url in seen or self.is_bad(entry.url):
                continue
            seen.add(entry.url)
            out.append(entry)

        if include_public and self.auto_public_enabled and fetch_text_fn is not None:
            pubs = await self.refresh_public_proxies(fetch_text_fn, force=force_refresh)
            for entry in pubs:
                if entry.url in seen or self.is_bad(entry.url):
                    continue
                seen.add(entry.url)
                out.append(entry)

        return out


class LocalHttpToSocksBridge:
    """
    Tiny local HTTP CONNECT -> SOCKS5 forwarder (RFC 1928 / RFC 1929) on 127.0.0.1
    so FFmpeg `-http_proxy http://127.0.0.1:<port>` works transparently with socks5:// proxies.
    """

    def __init__(self, socks_url: str) -> None:
        self.socks_url = socks_url
        parsed = urlparse(socks_url)
        self.socks_host = parsed.hostname or ""
        self.socks_port = int(parsed.port or 1080)
        self.username = unquote(parsed.username or "") if parsed.username else ""
        self.password = unquote(parsed.password or "") if parsed.password else ""
        self._server: asyncio.AbstractServer | None = None
        self.local_url: str = ""

    async def start(self) -> str:
        if self._server is not None and self.local_url:
            return self.local_url
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        port = sock.getsockname()[1]
        self.local_url = f"http://127.0.0.1:{port}"
        return self.local_url

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None
            self.local_url = ""

    async def _socks5_connect(self, target_host: str, target_port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.socks_host, self.socks_port),
            timeout=10.0,
        )
        try:
            methods = b"\x00\x02" if (self.username or self.password) else b"\x00"
            writer.write(struct.pack("!BB", 5, len(methods)) + methods)
            await writer.drain()
            ver, method = await asyncio.wait_for(reader.readexactly(2), timeout=10.0)
            if ver != 5 or method == 0xFF:
                raise RuntimeError("SOCKS5 handshake rejected")
            if method == 0x02:
                ub = self.username.encode("utf-8")
                pb = self.password.encode("utf-8")
                writer.write(struct.pack("!BB", 1, len(ub)) + ub + struct.pack("!B", len(pb)) + pb)
                await writer.drain()
                _, status = await asyncio.wait_for(reader.readexactly(2), timeout=10.0)
                if status != 0:
                    raise RuntimeError("SOCKS5 authentication failed")

            clean_host = target_host.strip("[]")
            host_bytes = clean_host.encode("utf-8")
            try:
                ip_bytes = socket.inet_aton(clean_host)
                addr_part = b"\x01" + ip_bytes
            except OSError:
                try:
                    ip6_bytes = socket.inet_pton(socket.AF_INET6, clean_host)
                    addr_part = b"\x04" + ip6_bytes
                except OSError:
                    addr_part = b"\x03" + struct.pack("!B", len(host_bytes)) + host_bytes

            req = b"\x05\x01\x00" + addr_part + struct.pack("!H", int(target_port))
            writer.write(req)
            await writer.drain()

            hdr = await asyncio.wait_for(reader.readexactly(4), timeout=10.0)
            if hdr[1] != 0:
                raise RuntimeError(f"SOCKS5 connect failed ({hdr[1]})")
            atyp = hdr[3]
            if atyp == 1:
                await reader.readexactly(4)
            elif atyp == 3:
                ln = (await reader.readexactly(1))[0]
                await reader.readexactly(ln)
            elif atyp == 4:
                await reader.readexactly(16)
            await reader.readexactly(2)
            return reader, writer
        except Exception:
            writer.close()
            raise

    @staticmethod
    async def _pipe(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
        try:
            while True:
                data = await src.read(65536)
                if not data:
                    break
                dst.write(data)
                await dst.drain()
        except Exception:
            pass
        finally:
            try:
                dst.close()
            except Exception:
                pass

    async def _handle_client(self, c_reader: asyncio.StreamReader, c_writer: asyncio.StreamWriter) -> None:
        r_writer: asyncio.StreamWriter | None = None
        try:
            raw_head = await asyncio.wait_for(c_reader.readuntil(b"\r\n\r\n"), timeout=10.0)
            lines = raw_head.decode("latin1").split("\r\n")
            first = lines[0].split()
            if len(first) < 2:
                c_writer.close()
                return
            method, target = first[0].upper(), first[1]
            if method == "CONNECT":
                host, _, port_s = target.rpartition(":")
                r_reader, r_writer = await self._socks5_connect(host.strip("[]"), int(port_s or 443))
                c_writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                await c_writer.drain()
            else:
                parsed = urlparse(target)
                host = parsed.hostname or ""
                port = parsed.port or (443 if parsed.scheme == "https" else 80)
                r_reader, r_writer = await self._socks5_connect(host, port)
                path = parsed.path or "/"
                if parsed.query:
                    path += f"?{parsed.query}"
                rest = "\r\n".join([f"{method} {path} HTTP/1.1"] + lines[1:])
                r_writer.write(rest.encode("latin1"))
                await r_writer.drain()

            await asyncio.gather(
                self._pipe(c_reader, r_writer),
                self._pipe(r_reader, c_writer),
                return_exceptions=True,
            )
        except Exception:
            try:
                c_writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
                await c_writer.drain()
            except Exception:
                pass
        finally:
            try:
                c_writer.close()
            except Exception:
                pass
            if r_writer is not None:
                try:
                    r_writer.close()
                except Exception:
                    pass

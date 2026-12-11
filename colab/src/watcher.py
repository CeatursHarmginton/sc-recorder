from __future__ import annotations

import asyncio
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from .config import BASE_DIR, SESSION_GAP_MINUTES
from .recorder.hls_recorder import RecordJobManager
from .resolver import StreamResolver

IMPORTANT_PRESENCE_KEYS = (
    "isOnline",
    "isLive",
    "isTicketShow",
    "roomStatus",
    "ticketRate",
    "privateRate",
    "maxQuality",
    "avatarUrl",
    "coverUrl",
)

HOT_CHECK_INTERVAL = 25.0
COLD_CHECK_INTERVAL = 75.0
VIEWER_BATCH_INTERVAL = 45.0
AUTO_START_COOLDOWN = 45.0


class CloudPresenceWatcher:
    """
    Chạy ngầm trên Colab:
    - Tự check trạng thái online/offline danh sách streamer (Hot: 25s, Cold: 75s).
    - Chỉ gửi presence_diff lên Cloudflare Relay khi có thay đổi (tiết kiệm tối đa request).
    - Tự động kích hoạt ghi hình trên Colab (Auto-Record) mà không cần PC Backend bật.
    """

    def __init__(
        self,
        manager: RecordJobManager,
        resolver: StreamResolver | None = None,
        *,
        config_file: Path | None = None,
    ) -> None:
        self.manager = manager
        self.resolver = resolver or StreamResolver()
        self.config_file = Path(config_file or (BASE_DIR / "cloud_config.json"))
        self.last_qualities_file = BASE_DIR / "last_qualities.json"
        self.config: dict[str, Any] = {
            "streamers": [],
            "settings": {},
            "meta": {},
            "updatedAt": 0,
        }
        self.last_presence: dict[str, dict[str, Any]] = {}
        self._last_checked_at: dict[str, float] = {}
        self._last_viewer_sent_at: dict[str, float] = {}
        self._last_auto_attempt_at: dict[str, float] = {}
        self._last_qualities: dict[str, str] = {}
        self._sem = asyncio.Semaphore(6)
        self._wake_event = asyncio.Event()
        self.emit_cb: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None
        self.draining: bool = False
        self.assigned_streamers: set[str] | None = None
        self.globally_recording_streamers: set[str] = set()
        self._last_capacity_alert_at: float = 0.0
        self._load_local()

    def _load_local(self) -> None:
        if self.config_file.is_file():
            try:
                data = json.loads(self.config_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.config = {
                        "streamers": list(data.get("streamers") or []),
                        "settings": dict(data.get("settings") or {}),
                        "meta": dict(data.get("meta") or {}),
                        "updatedAt": int(data.get("updatedAt") or 0),
                    }
            except Exception:
                pass
        if self.last_qualities_file.is_file():
            try:
                qdata = json.loads(self.last_qualities_file.read_text(encoding="utf-8"))
                if isinstance(qdata, dict):
                    self._last_qualities = {str(k): str(v) for k, v in qdata.items()}
            except Exception:
                pass

    def _save_local(self) -> None:
        try:
            self.config_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.config_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.config_file)
        except Exception:
            pass

    def _save_last_quality(self, username: str, quality_label: str) -> None:
        if not username or not quality_label or quality_label == "Auto":
            return
        self._last_qualities[username] = quality_label
        try:
            tmp = self.last_qualities_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._last_qualities, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.last_qualities_file)
        except Exception:
            pass

    def update_config(self, incoming: dict[str, Any]) -> None:
        if not isinstance(incoming, dict):
            return
        if "assignedStreamers" in incoming:
            raw_assigned = incoming.get("assignedStreamers")
            if isinstance(raw_assigned, list):
                self.assigned_streamers = {str(u).strip().lower() for u in raw_assigned if str(u).strip()}
            elif raw_assigned is None:
                self.assigned_streamers = None
        if "globallyRecordingStreamers" in incoming:
            raw_global = incoming.get("globallyRecordingStreamers")
            if isinstance(raw_global, list):
                self.globally_recording_streamers = {str(u).strip().lower() for u in raw_global if str(u).strip()}
        if "draining" in incoming and incoming.get("draining") is not None:
            self.draining = bool(incoming.get("draining"))

        if any(k in incoming for k in ("streamers", "settings", "meta")):
            self.config = {
                "streamers": list(incoming.get("streamers") if "streamers" in incoming else (self.config.get("streamers") or [])),
                "settings": dict(incoming.get("settings") if "settings" in incoming else (self.config.get("settings") or {})),
                "meta": dict(incoming.get("meta") if "meta" in incoming else (self.config.get("meta") or {})),
                "updatedAt": int(incoming.get("updatedAt") or time.time() * 1000),
            }
            self._save_local()
        self._wake_event.set()

    def set_draining(self, draining: bool = True) -> None:
        self.draining = bool(draining)
        self._wake_event.set()

    def assigned_count(self) -> int:
        all_streamers = []
        for raw_s in (self.config.get("streamers") or []):
            if not isinstance(raw_s, dict) or not raw_s.get("username"):
                continue
            raw_u = str(raw_s.get("username") or "").strip()
            raw_p = str(raw_s.get("platform") or "stripchat").strip().lower()
            m_full = re.match(r"^(stripchat|chaturbate)\s+(\S+)(?:\s+loved)?$", raw_u, re.IGNORECASE)
            if m_full:
                all_streamers.append({**raw_s, "platform": m_full.group(1).lower(), "username": m_full.group(2)})
            else:
                m_loved = re.match(r"^(\S+)\s+loved$", raw_u, re.IGNORECASE)
                clean_u = m_loved.group(1) if m_loved else raw_u
                all_streamers.append({**raw_s, "platform": raw_p, "username": clean_u})
        if self.assigned_streamers is None:
            return len(all_streamers)
        return sum(1 for s in all_streamers if str(s["username"]).strip().lower() in self.assigned_streamers)

    def online_assigned_count(self) -> int:
        count = 0
        for uname, pres in self.last_presence.items():
            if self.assigned_streamers is not None and uname.lower() not in self.assigned_streamers:
                continue
            if isinstance(pres, dict) and pres.get("isOnline"):
                count += 1
        return count

    def _is_recording(self, username: str) -> bool:
        ul = username.lower()
        return any(
            j.username.lower() == ul
            and j.status in {"queued", "recording", "merging", "uploading", "waiting_target_account"}
            for j in self.manager.jobs.values()
        )

    def _is_hot(self, streamer: dict[str, Any], auto_set: set[str]) -> bool:
        uname = str(streamer.get("username") or "")
        prev = self.last_presence.get(uname) or {}
        return (
            self._is_recording(uname)
            or bool(prev.get("isOnline"))
            or bool(prev.get("isLive"))
            or bool(streamer.get("loved"))
            or (uname in auto_set)
        )

    def _compute_diff(self, fresh_map: dict[str, dict[str, Any]], active_usernames: set[str]) -> dict[str, Any]:
        now = time.monotonic()
        changes: dict[str, Any] = {}
        has_viewers = bool(self.manager.has_active_viewers)

        # Removed streamers
        for old_u in list(self.last_presence.keys()):
            if old_u not in active_usernames:
                self.last_presence.pop(old_u, None)
                changes[old_u] = None

        for uname, item in fresh_map.items():
            prev = self.last_presence.get(uname)
            if prev:
                if not item.get("avatarUrl") and prev.get("avatarUrl"):
                    item["avatarUrl"] = prev["avatarUrl"]
                if not item.get("coverUrl") and prev.get("coverUrl"):
                    item["coverUrl"] = prev["coverUrl"]
            if not prev:
                self.last_presence[uname] = item
                changes[uname] = item
                self._last_viewer_sent_at[uname] = now
                continue

            important_changed = any(prev.get(k) != item.get(k) for k in IMPORTANT_PRESENCE_KEYS)
            if important_changed:
                self.last_presence[uname] = item
                changes[uname] = item
                self._last_viewer_sent_at[uname] = now
                continue

            # Non-important viewerCount updates: only send when web viewers are open & batched
            if has_viewers and prev.get("viewerCount") != item.get("viewerCount"):
                last_v = self._last_viewer_sent_at.get(uname, 0.0)
                if now - last_v >= VIEWER_BATCH_INTERVAL:
                    self.last_presence[uname] = item
                    changes[uname] = {
                        "viewerCount": item.get("viewerCount", 0),
                        "checkedAt": item.get("checkedAt"),
                    }
                    self._last_viewer_sent_at[uname] = now
                else:
                    # Update local cache silently
                    self.last_presence[uname] = item
            else:
                self.last_presence[uname] = item

        return changes

    async def _check_one(self, streamer: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        raw_uname = str(streamer.get("username") or "").strip()
        plat = str(streamer.get("platform") or "stripchat").strip().lower()
        m_full = re.match(r"^(stripchat|chaturbate)\s+(\S+)(?:\s+loved)?$", raw_uname, re.IGNORECASE)
        if m_full:
            plat = m_full.group(1).lower()
            uname = m_full.group(2)
        else:
            m_loved = re.match(r"^(\S+)\s+loved$", raw_uname, re.IGNORECASE)
            uname = m_loved.group(1) if m_loved else raw_uname
        if not uname:
            return "", None
        async with self._sem:
            await asyncio.sleep(random.uniform(0.02, 0.18))
            res = await self.resolver.fetch_presence(uname, plat)
            if not res.get("ok"):
                return uname, None
            return uname, res

    async def _maybe_auto_record(self, streamer: dict[str, Any], presence: dict[str, Any]) -> None:
        if self.draining or getattr(self.manager, "draining", False):
            return
        settings = self.config.get("settings") or {}
        if not settings.get("autoDownloadEnabled"):
            return
        if not presence.get("isOnline"):
            return
        uname = str(streamer.get("username") or "").strip()
        ul = uname.lower()
        if self.assigned_streamers is not None and ul not in self.assigned_streamers:
            return
        if ul in self.globally_recording_streamers:
            return
        plat = str(streamer.get("platform") or "stripchat").strip().lower()
        auto_list = {str(x).strip().lower() for x in (settings.get("autoDownloadStreamers") or []) if str(x).strip()}
        if ul not in auto_list:
            return
        if self._is_recording(uname):
            return
        if not self.manager.drive_pool.accounts:
            return

        max_per_srv = int(settings.get("maxRecordingsPerServer") or 0)
        if max_per_srv > 0 and self.manager.active_job_count() >= max_per_srv:
            now_cap = time.monotonic()
            if self.emit_cb and (now_cap - self._last_capacity_alert_at >= 20.0):
                self._last_capacity_alert_at = now_cap
                await self.emit_cb("server_capacity_reached", {
                    "pendingUsername": uname,
                    "platform": plat,
                    "activeJobs": self.manager.active_job_count(),
                    "maxRecordingsPerServer": max_per_srv,
                })
            return

        targets = settings.get("streamerTargets") or {}
        targets_lower = {str(k).strip().lower(): str(v).strip().lower() for k, v in targets.items() if k}
        explicit_streamer_target = targets_lower.get(ul, "")
        if explicit_streamer_target == "local":
            return

        now = time.monotonic()
        if now - self._last_auto_attempt_at.get(ul, 0.0) < AUTO_START_COOLDOWN:
            return

        # Always select BEST quality (Source / highest resolution + FPS + bitrate) on Colab auto-record
        desired_label = "best"
        resolved = await self.resolver.resolve_stream_url(uname, plat, desired_label)
        if not resolved.get("online") or not resolved.get("qualityUrl"):
            # Short retry cooldown (10s) if stream playlist is still warming up on CDN
            self._last_auto_attempt_at[ul] = now - (AUTO_START_COOLDOWN - 10.0)
            return

        self._last_auto_attempt_at[ul] = now
        chosen_label = str(resolved.get("qualityLabel") or "Source")
        self._save_last_quality(uname, chosen_label)

        job = self.manager.start_record({
            "username": uname,
            "platform": plat,
            "qualityUrl": resolved["qualityUrl"],
            "qualityLabel": chosen_label,
            "headers": resolved.get("headers") or {},
            "options": {
                "splitMode": settings.get("splitMode") or "time",
                "splitTime": int(settings.get("cloudSplitMinutes") or 6),
                "splitSize": int(settings.get("splitSize") or 2048),
                "sessionGapMinutes": int(settings.get("sessionGapMinutes") or SESSION_GAP_MINUTES),
                "mergeMode": settings.get("cloudMergeMode") or "coalesce_and_full",
                "minPartSeconds": int(settings.get("minPartSeconds") or 120),
                "alwaysBestQuality": True,
            },
        })
        job.log(f"[Auto-Cloud] Tự động phát hiện {uname} online -> ghi chất lượng tốt nhất ({chosen_label})")
        if self.emit_cb:
            sess = self.manager.session_manager.get(job.session_id)
            await self.emit_cb("snapshot", {"jobId": job.job_id, "job": job.view(sess)})

    async def tick_once(self, *, force_all: bool = False) -> dict[str, Any]:
        if self.draining or getattr(self.manager, "draining", False):
            return {}
        all_streamers = []
        for raw_s in (self.config.get("streamers") or []):
            if not isinstance(raw_s, dict) or not raw_s.get("username"):
                continue
            raw_u = str(raw_s.get("username") or "").strip()
            raw_p = str(raw_s.get("platform") or "stripchat").strip().lower()
            m_full = re.match(r"^(stripchat|chaturbate)\s+(\S+)(?:\s+loved)?$", raw_u, re.IGNORECASE)
            if m_full:
                all_streamers.append({**raw_s, "platform": m_full.group(1).lower(), "username": m_full.group(2)})
            else:
                m_loved = re.match(r"^(\S+)\s+loved$", raw_u, re.IGNORECASE)
                clean_u = m_loved.group(1) if m_loved else raw_u
                all_streamers.append({**raw_s, "platform": raw_p, "username": clean_u})
        if self.assigned_streamers is not None:
            streamers = [
                s for s in all_streamers
                if str(s["username"]).strip().lower() in self.assigned_streamers
                or self._is_recording(str(s["username"]))
            ]
        else:
            streamers = all_streamers
        active_usernames = {str(s["username"]) for s in streamers}
        if not streamers:
            if self.last_presence:
                diff = self._compute_diff({}, set())
                if diff and self.emit_cb:
                    await self.emit_cb("presence_diff", {"changes": diff})
            return {}

        settings = self.config.get("settings") or {}
        auto_set = set(settings.get("autoDownloadStreamers") or [])
        now = time.monotonic()

        due: list[dict[str, Any]] = []
        for s in streamers:
            uname = str(s["username"])
            interval = HOT_CHECK_INTERVAL if self._is_hot(s, auto_set) else COLD_CHECK_INTERVAL
            last_t = self._last_checked_at.get(uname, 0.0)
            if force_all or (now - last_t >= interval):
                due.append(s)
                self._last_checked_at[uname] = now

        if not due:
            return {}

        results = await asyncio.gather(*(self._check_one(s) for s in due), return_exceptions=True)
        fresh_map: dict[str, dict[str, Any]] = {}
        streamer_by_name = {str(s["username"]): s for s in due}
        for res in results:
            if not isinstance(res, tuple):
                continue
            uname, presence = res
            if uname and presence:
                fresh_map[uname] = presence

        changes = self._compute_diff(fresh_map, active_usernames)
        if changes and self.emit_cb:
            await self.emit_cb("presence_diff", {"changes": changes})

        for uname, presence in fresh_map.items():
            s_obj = streamer_by_name.get(uname)
            if s_obj:
                await self._maybe_auto_record(s_obj, presence)

        return changes

    async def run_forever(self) -> None:
        while True:
            try:
                await self.tick_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            self._wake_event.clear()
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=8.0)
            except asyncio.TimeoutError:
                pass

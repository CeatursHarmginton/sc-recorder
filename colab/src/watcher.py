from __future__ import annotations

import asyncio
import inspect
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
    "statusChangedAt",
    "avatarUrl",
    "coverUrl",
    "geoBanned",
    "unblockedRegion",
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
        self._offline_prepin_cooldown: dict[str, float] = {}
        self._offline_meta_probed_at: dict[str, float] = {}
        self._last_qualities: dict[str, str] = {}
        self._sem = asyncio.Semaphore(6)
        self._wake_event = asyncio.Event()
        self.emit_cb: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None
        self.draining: bool = False
        self.assigned_streamers: set[str] | None = None
        self.globally_recording_streamers: set[str] = set()
        self.manually_stopped_streamers: set[str] = set()
        self._last_capacity_alert_at: float = 0.0
        self._load_local()
        self.resolver.proxy_pool.sync_from_config(self.config)

    def _load_local(self) -> None:
        if self.config_file.is_file():
            try:
                data = json.loads(self.config_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.config = {
                        "streamers": self._sanitize_streamer_list(data.get("streamers") or []),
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
        prev_draining = self.draining
        prev_assigned = set(self.assigned_streamers) if self.assigned_streamers is not None else None
        prev_global_rec = set(self.globally_recording_streamers)
        prev_settings = dict(self.config.get("settings") or {})
        prev_auto_en = bool(prev_settings.get("autoDownloadEnabled"))
        prev_auto_set = {str(x).strip().lower() for x in (prev_settings.get("autoDownloadStreamers") or []) if str(x).strip()}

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
        if "manuallyStoppedStreamers" in incoming:
            raw_stopped = incoming.get("manuallyStoppedStreamers")
            if isinstance(raw_stopped, list):
                self.manually_stopped_streamers = {str(u).strip().lower() for u in raw_stopped if str(u).strip()}
        if "draining" in incoming and incoming.get("draining") is not None:
            self.draining = bool(incoming.get("draining"))

        if any(k in incoming for k in ("streamers", "settings", "meta")):
            raw_streamers = incoming.get("streamers") if "streamers" in incoming else (self.config.get("streamers") or [])
            next_settings = dict(incoming.get("settings") if "settings" in incoming else (self.config.get("settings") or {}))
            self.config = {
                "streamers": self._sanitize_streamer_list(raw_streamers),
                "settings": next_settings,
                "meta": dict(incoming.get("meta") if "meta" in incoming else (self.config.get("meta") or {})),
                "updatedAt": int(incoming.get("updatedAt") or time.time() * 1000),
            }
            self.resolver.proxy_pool.sync_from_config(self.config)
            new_merge_mode = str(next_settings.get("cloudMergeMode") or "").strip()
            if new_merge_mode:
                for active_job in self.manager.jobs.values():
                    if active_job.status in {"queued", "recording", "waiting_target_account"} and not active_job.job_id.startswith(("merge_", "conv_")):
                        active_job.options["mergeMode"] = new_merge_mode
            self._save_local()

        # Reset check & auto-record cooldowns immediately for streamers that just became eligible to auto-record
        cur_settings = self.config.get("settings") or {}
        cur_auto_en = bool(cur_settings.get("autoDownloadEnabled"))
        cur_auto_set = {str(x).strip().lower() for x in (cur_settings.get("autoDownloadStreamers") or []) if str(x).strip()}
        unlocked_all = (prev_draining and not self.draining) or (not prev_auto_en and cur_auto_en)
        unlocked_users = (cur_auto_set - prev_auto_set) | (prev_global_rec - self.globally_recording_streamers)
        if prev_assigned is not None:
            if self.assigned_streamers is None:
                unlocked_all = True
            else:
                unlocked_users |= (self.assigned_streamers - prev_assigned)

        if unlocked_all:
            self._last_checked_at.clear()
            self._last_auto_attempt_at.clear()
        elif unlocked_users:
            for k in list(self._last_checked_at.keys()):
                if k.strip().lower() in unlocked_users:
                    self._last_checked_at.pop(k, None)
            for ul in unlocked_users:
                self._last_auto_attempt_at.pop(ul, None)

        self._wake_event.set()

    def set_draining(self, draining: bool = True) -> None:
        self.draining = bool(draining)
        self._wake_event.set()

    def mark_manual_stop(self, username: str) -> None:
        ul = str(username or "").strip().lower()
        if ul:
            self.manually_stopped_streamers.add(ul)

    def clear_manual_stop(self, username: str) -> None:
        ul = str(username or "").strip().lower()
        if ul:
            self.manually_stopped_streamers.discard(ul)
            self._last_auto_attempt_at.pop(ul, None)

    @staticmethod
    def _clean_valid_streamer(raw_s: Any) -> dict[str, Any] | None:
        if not isinstance(raw_s, dict) or not raw_s.get("username"):
            return None
        raw_u = str(raw_s.get("username") or "").strip()
        raw_p = str(raw_s.get("platform") or "stripchat").strip().lower()
        if not raw_u or raw_u.startswith("#") or raw_p.startswith("#"):
            return None
        loved = bool(raw_s.get("loved"))
        m_full = re.match(r"^(stripchat|chaturbate)\s+(\S+)(?:\s+(loved))?$", raw_u, re.IGNORECASE)
        if m_full:
            plat = m_full.group(1).lower()
            clean_u = m_full.group(2)
            loved = loved or bool(m_full.group(3))
        else:
            m_loved = re.match(r"^(\S+)\s+loved$", raw_u, re.IGNORECASE)
            clean_u = m_loved.group(1) if m_loved else raw_u
            loved = loved or bool(m_loved)
            plat = raw_p
        if plat in {"sc", "st", "stc"}:
            plat = "stripchat"
        elif plat in {"cb", "ctb"}:
            plat = "chaturbate"
        if plat not in {"stripchat", "chaturbate"}:
            return None
        if not re.match(r"^[A-Za-z0-9_.-]{2,64}$", clean_u):
            return None
        if clean_u.lower() in {"platform", "username"}:
            return None
        return {**raw_s, "platform": plat, "username": clean_u, "loved": loved}

    @classmethod
    def _sanitize_streamer_list(cls, raw_list: Any) -> list[dict[str, Any]]:
        if not isinstance(raw_list, list):
            return []
        result: list[dict[str, Any]] = []
        seen_idx: dict[str, int] = {}
        for item in raw_list:
            cleaned = cls._clean_valid_streamer(item)
            if not cleaned:
                continue
            key = f"{cleaned['platform']}:{str(cleaned['username']).lower()}"
            if key in seen_idx:
                idx = seen_idx[key]
                result[idx]["loved"] = bool(result[idx].get("loved")) or bool(cleaned.get("loved"))
            else:
                seen_idx[key] = len(result)
                result.append({"platform": cleaned["platform"], "username": cleaned["username"], "loved": bool(cleaned.get("loved"))})
        return result

    @staticmethod
    def _merge_prev_names_into_note(raw_note: str, prev_names: list[str]) -> str:
        clean_names = [str(n).strip() for n in (prev_names or []) if str(n).strip()]
        base_note = re.sub(r"\[Tên cũ:\s*[^\]]*\]\s*", "", str(raw_note or ""), flags=re.IGNORECASE).strip()
        if not clean_names:
            return base_note[:1000]
        prefix = f"[Tên cũ: {', '.join(clean_names)}]"
        return (f"{prefix} {base_note}" if base_note else prefix)[:1000]

    def assigned_count(self) -> int:
        all_streamers = [c for c in (self._clean_valid_streamer(s) for s in (self.config.get("streamers") or [])) if c]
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

    def _compute_diff(
        self,
        fresh_map: dict[str, dict[str, Any]],
        active_usernames: set[str],
        force_emit_users: set[str] | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic()
        changes: dict[str, Any] = {}
        has_viewers = bool(self.manager.has_active_viewers)
        force_emit_set = {str(u).strip().lower() for u in (force_emit_users or set()) if str(u).strip()}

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
                if item.get("statusChangedAt") is None and not item.get("isOnline"):
                    if prev.get("isOnline"):
                        item["statusChangedAt"] = int(time.time() * 1000)
                    elif prev.get("statusChangedAt"):
                        item["statusChangedAt"] = prev["statusChangedAt"]
                    else:
                        meta_sc = self._find_meta_ci(uname).get("statusChangedAt")
                        if meta_sc:
                            item["statusChangedAt"] = meta_sc
            elif item.get("statusChangedAt") is None and not item.get("isOnline"):
                meta_sc = self._find_meta_ci(uname).get("statusChangedAt")
                if meta_sc:
                    item["statusChangedAt"] = meta_sc
            if not prev:
                self.last_presence[uname] = item
                changes[uname] = item
                self._last_viewer_sent_at[uname] = now
                continue

            force_emit = uname.lower() in force_emit_set
            important_changed = force_emit or any(prev.get(k) != item.get(k) for k in IMPORTANT_PRESENCE_KEYS)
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

    def _find_meta_ci(self, username: str) -> dict[str, Any]:
        meta_map = self.config.get("meta") or {}
        if username in meta_map and isinstance(meta_map[username], dict):
            return meta_map[username]
        ul = username.lower()
        for k, v in meta_map.items():
            if str(k).lower() == ul and isinstance(v, dict):
                return v
        return {}

    def _apply_local_rename_and_dedupe(
        self,
        platform: str,
        old_username: str,
        new_username: str,
        *,
        model_id: str = "",
    ) -> bool:
        old_u = str(old_username or "").strip()
        new_u = str(new_username or "").strip()
        plat = str(platform or "stripchat").strip().lower()
        if not old_u or not new_u or old_u.lower() == new_u.lower():
            return False

        old_lower = old_u.lower()
        new_lower = new_u.lower()
        changed = False

        # 1. Deduplicate & rename in config.streamers
        next_streamers: list[dict[str, Any]] = []
        merged_loved = False
        old_found = False
        new_idx: int | None = None

        for raw_s in (self.config.get("streamers") or []):
            cleaned_s = self._clean_valid_streamer(raw_s)
            if not cleaned_s:
                continue
            s_plat = cleaned_s["platform"]
            clean_u = cleaned_s["username"]
            s_loved = bool(cleaned_s["loved"])

            cl = clean_u.lower()
            if s_plat == plat and cl in {old_lower, new_lower}:
                if cl == old_lower:
                    old_found = True
                    changed = True
                merged_loved = merged_loved or s_loved
                if new_idx is None:
                    new_idx = len(next_streamers)
                    next_streamers.append({"platform": plat, "username": new_u, "loved": merged_loved})
                else:
                    next_streamers[new_idx]["username"] = new_u
                    next_streamers[new_idx]["loved"] = merged_loved
                    changed = True
            else:
                next_streamers.append({"platform": s_plat, "username": clean_u, "loved": s_loved})

        if not old_found:
            return False
        self.config["streamers"] = next_streamers

        # 2. Migrate settings: autoDownloadStreamers, streamerTargets, autoDownloadQualitySettings
        settings = dict(self.config.get("settings") or {})
        raw_auto = list(settings.get("autoDownloadStreamers") or [])
        next_auto: list[str] = []
        seen_auto: set[str] = set()
        for item in raw_auto:
            s_item = str(item or "").strip()
            if not s_item:
                continue
            mapped = new_u if s_item.lower() == old_lower else (new_u if s_item.lower() == new_lower else s_item)
            ml = mapped.lower()
            if ml not in seen_auto:
                seen_auto.add(ml)
                next_auto.append(mapped)
        settings["autoDownloadStreamers"] = next_auto

        for dict_key in ("streamerTargets", "autoDownloadQualitySettings"):
            d_obj = dict(settings.get(dict_key) or {})
            migrated_val = None
            for k in list(d_obj.keys()):
                if str(k).lower() == old_lower:
                    migrated_val = d_obj.pop(k)
            if migrated_val is not None and not any(str(k).lower() == new_lower for k in d_obj.keys()):
                d_obj[new_u] = migrated_val
            settings[dict_key] = d_obj
        self.config["settings"] = settings

        # 3. Merge metadata (rating, note, aliases, modelId, thumbnails)
        meta_map = dict(self.config.get("meta") or {})
        old_meta: dict[str, Any] = {}
        new_meta: dict[str, Any] = {}
        for k in list(meta_map.keys()):
            kl = str(k).lower()
            if kl == old_lower:
                if isinstance(meta_map[k], dict):
                    old_meta = dict(meta_map[k])
                meta_map.pop(k, None)
            elif kl == new_lower:
                if isinstance(meta_map[k], dict):
                    new_meta = dict(meta_map[k])
                if k != new_u:
                    meta_map.pop(k, None)

        prev_names: list[str] = []
        for candidate in [*(old_meta.get("previousUsernames") or []), *(new_meta.get("previousUsernames") or []), old_meta.get("renamedFrom"), old_u]:
            cs = str(candidate or "").strip()
            if cs and cs.lower() != new_lower and not any(p.lower() == cs.lower() for p in prev_names):
                prev_names.append(cs)

        old_note = re.sub(r"\[Tên cũ:\s*[^\]]*\]\s*", "", str(old_meta.get("note") or ""), flags=re.IGNORECASE).strip()
        new_note = re.sub(r"\[Tên cũ:\s*[^\]]*\]\s*", "", str(new_meta.get("note") or ""), flags=re.IGNORECASE).strip()
        raw_combined = new_note if (not old_note or old_note == new_note) else (f"{new_note} | {old_note}" if new_note else old_note)
        final_prev = prev_names[-10:]
        combined_note = self._merge_prev_names_into_note(raw_combined, final_prev)

        meta_map[new_u] = {
            **old_meta,
            **new_meta,
            "rating": max(int(old_meta.get("rating") or 0), int(new_meta.get("rating") or 0)),
            "note": combined_note,
            "renamedFrom": old_u,
            "renamedAt": int(time.time() * 1000),
            "previousUsernames": final_prev,
            **(
                {"modelId": str(model_id or new_meta.get("modelId") or old_meta.get("modelId"))}
                if (model_id or new_meta.get("modelId") or old_meta.get("modelId"))
                else {}
            ),
        }
        self.config["meta"] = meta_map
        self.config["updatedAt"] = int(time.time() * 1000)
        self._save_local()

        # 4. Update in-memory watcher state so same-tick Auto-Record works seamlessly
        if self.assigned_streamers is not None and old_lower in self.assigned_streamers:
            self.assigned_streamers.discard(old_lower)
            self.assigned_streamers.add(new_lower)
        if old_u in self._last_checked_at:
            self._last_checked_at[new_u] = self._last_checked_at.pop(old_u)
        if old_u in self._last_viewer_sent_at:
            self._last_viewer_sent_at[new_u] = self._last_viewer_sent_at.pop(old_u)
        if old_u in self._last_qualities:
            q_val = self._last_qualities.pop(old_u)
            if new_u not in self._last_qualities:
                self._save_last_quality(new_u, q_val)

        return changed

    async def _check_one(
        self,
        streamer: dict[str, Any],
        on_start: Callable[[str], Awaitable[None]] | None = None,
        *,
        force_proxy_probe: bool = False,
    ) -> tuple[str, dict[str, Any] | None]:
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
        known_mid = str(self._find_meta_ci(uname).get("modelId") or "").strip()
        ul_check = uname.lower()
        prev_pres = self.last_presence.get(uname) or {}
        proxy_pool = getattr(self.resolver, "proxy_pool", None)
        has_sticky = bool(proxy_pool and hasattr(proxy_pool, "get_sticky") and proxy_pool.get_sticky(uname))
        last_meta_probe = self._offline_meta_probed_at.get(ul_check, 0.0)
        need_offline_meta = force_proxy_probe or (
            plat == "stripchat"
            and has_sticky
            and not prev_pres.get("isOnline")
            and not prev_pres.get("statusChangedAt")
            and (time.monotonic() - last_meta_probe >= 300.0)
        )
        if need_offline_meta or force_proxy_probe:
            self._offline_meta_probed_at[ul_check] = time.monotonic()

        async with self._sem:
            if on_start is not None:
                try:
                    await on_start(uname)
                except Exception:
                    pass
            await asyncio.sleep(random.uniform(0.02, 0.18))
            fetch_kwargs: dict[str, Any] = {"known_model_id": known_mid}
            try:
                sig_params = inspect.signature(self.resolver.fetch_presence).parameters
                accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
                if force_proxy_probe and (accepts_var_kw or "force_proxy_probe" in sig_params):
                    fetch_kwargs["force_proxy_probe"] = True
                if need_offline_meta and (accepts_var_kw or "fetch_offline_meta" in sig_params):
                    fetch_kwargs["fetch_offline_meta"] = True
            except Exception:
                pass
            res = await self.resolver.fetch_presence(uname, plat, **fetch_kwargs)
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
        if ul in self.manually_stopped_streamers:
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

        unblocked_proxy_url = str(resolved.get("unblockedProxyUrl") or "").strip()
        unblocked_region = str(resolved.get("unblockedRegion") or "").strip()
        unblocked_proxy_id = str(resolved.get("unblockedProxyId") or "").strip()
        if unblocked_proxy_url and unblocked_region:
            meta_map = self.config.setdefault("meta", {})
            cur_m = dict(meta_map.get(uname) if isinstance(meta_map.get(uname), dict) else {})
            if cur_m.get("unblockedProxyUrl") != unblocked_proxy_url or cur_m.get("unblockedRegion") != unblocked_region:
                cur_m["unblockedProxyUrl"] = unblocked_proxy_url
                cur_m["unblockedProxyId"] = unblocked_proxy_id
                cur_m["unblockedRegion"] = unblocked_region
                cur_m["unblockedProxyVerifiedAt"] = int(time.time() * 1000)
                meta_map[uname] = cur_m
                self._save_local()
                if self.emit_cb:
                    try:
                        await self.emit_cb("streamer_unblocked_region", {
                            "platform": plat,
                            "username": uname,
                            "unblockedProxyId": unblocked_proxy_id,
                            "unblockedProxyUrl": unblocked_proxy_url,
                            "unblockedRegion": unblocked_region,
                            "verifiedAt": cur_m["unblockedProxyVerifiedAt"],
                        })
                    except Exception:
                        pass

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
                "mergeMode": settings.get("cloudMergeMode") or "parts_only",
                "minPartSeconds": int(settings.get("minPartSeconds") or 120),
                "alwaysBestQuality": True,
                **({"proxyUrl": resolved["proxyUrl"]} if resolved.get("proxyUrl") else {}),
                **({"unblockedProxyUrl": resolved["unblockedProxyUrl"]} if resolved.get("unblockedProxyUrl") else {}),
                **({"unblockedRegion": resolved["unblockedRegion"]} if resolved.get("unblockedRegion") else {}),
            },
        })
        job.log(f"[Auto-Cloud] Tự động phát hiện {uname} online -> ghi chất lượng tốt nhất ({chosen_label})")
        if self.emit_cb:
            sess = self.manager.session_manager.get(job.session_id)
            job._emitted_log_count = len(job.logs)
            await self.emit_cb("snapshot", {"jobId": job.job_id, "job": job.view(sess)})

    async def tick_once(
        self,
        *,
        force_all: bool = False,
        target_usernames: set[str] | None = None,
        emit_unchanged: bool = False,
    ) -> dict[str, Any]:
        if self.draining or getattr(self.manager, "draining", False):
            return {}
        all_streamers = [c for c in (self._clean_valid_streamer(s) for s in (self.config.get("streamers") or [])) if c]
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
        target_set = {str(u).strip().lower() for u in (target_usernames or set()) if str(u).strip()}
        force_emit_users = set(target_set)

        due: list[dict[str, Any]] = []
        for s in streamers:
            uname = str(s["username"])
            if target_set and uname.strip().lower() not in target_set:
                continue
            interval = HOT_CHECK_INTERVAL if self._is_hot(s, auto_set) else COLD_CHECK_INTERVAL
            last_t = self._last_checked_at.get(uname, 0.0)
            if target_set or force_all or (now - last_t >= interval):
                if target_set and hasattr(self.resolver, "clear_geo_cooldown"):
                    self.resolver.clear_geo_cooldown(uname)
                    self._offline_prepin_cooldown.pop(uname.strip().lower(), None)
                due.append(s)
                self._last_checked_at[uname] = now

        if not due:
            if force_all and self.emit_cb:
                try:
                    await self.emit_cb("presence_refresh_progress", {
                        "active": False,
                        "total": 0,
                        "done": 0,
                        "currentUser": "",
                        "checkingUsers": [],
                        "finished": True,
                    })
                except Exception:
                    pass
            return {}

        if force_all and self.emit_cb:
            total_due = len(due)
            done_count = 0
            checking_set: set[str] = set()
            try:
                await self.emit_cb("presence_refresh_progress", {
                    "active": True,
                    "total": total_due,
                    "done": 0,
                    "currentUser": str(due[0].get("username") or ""),
                    "checkingUsers": [str(s.get("username") or "") for s in due[:6] if s.get("username")],
                })
            except Exception:
                pass

            async def _on_start_check(u_start: str) -> None:
                checking_set.add(u_start)
                if self.emit_cb:
                    try:
                        await self.emit_cb("presence_refresh_progress", {
                            "active": True,
                            "total": total_due,
                            "done": done_count,
                            "currentUser": u_start,
                            "checkingUsers": sorted(checking_set),
                        })
                    except Exception:
                        pass

            tasks = [
                asyncio.create_task(
                    self._check_one(
                        s,
                        on_start=_on_start_check,
                        force_proxy_probe=(str(s.get("username") or "").strip().lower() in target_set),
                    )
                )
                for s in due
            ]
            results = []
            for fut in asyncio.as_completed(tasks):
                try:
                    res_item = await fut
                except Exception as exc:
                    res_item = exc
                results.append(res_item)
                done_count += 1
                fin_uname = ""
                safe_pres = None
                if isinstance(res_item, tuple):
                    fin_uname, raw_pres = res_item
                    if fin_uname:
                        checking_set.discard(fin_uname)
                    if isinstance(raw_pres, dict):
                        safe_pres = {k: v for k, v in raw_pres.items() if k != "unblockedProxyUrl"}
                next_cur = next(iter(sorted(checking_set)), fin_uname)
                if self.emit_cb:
                    try:
                        await self.emit_cb("presence_refresh_progress", {
                            "active": done_count < total_due,
                            "total": total_due,
                            "done": done_count,
                            "currentUser": next_cur,
                            "finishedUser": fin_uname,
                            "checkingUsers": sorted(checking_set),
                            **({"presence": safe_pres} if safe_pres else {}),
                        })
                    except Exception:
                        pass
        else:
            results = await asyncio.gather(
                *(
                    self._check_one(
                        s,
                        force_proxy_probe=(str(s.get("username") or "").strip().lower() in target_set),
                    )
                    for s in due
                ),
                return_exceptions=True,
            )

        fresh_map: dict[str, dict[str, Any]] = {}
        streamer_by_name = {str(s["username"]): s for s in due}
        rename_events: list[dict[str, str]] = []
        meta_dirty = False

        for res in results:
            if not isinstance(res, tuple):
                continue
            uname, presence = res
            if not uname or not presence:
                continue
            s_obj = streamer_by_name.get(uname) or {"username": uname, "platform": presence.get("platform") or "stripchat"}
            plat = str(s_obj.get("platform") or presence.get("platform") or "stripchat").strip().lower()
            canonical_u = str(presence.get("canonicalUsername") or uname).strip() or uname
            model_id = str(presence.get("modelId") or "").strip()
            prev_u = str(presence.get("previousUsername") or "").strip()

            # 1. Direct rename detected on checked streamer (e.g. HaLa_Madrid20 -> Hala_ferrari)
            if canonical_u.lower() != uname.lower():
                if self._apply_local_rename_and_dedupe(plat, uname, canonical_u, model_id=model_id):
                    rename_events.append({
                        "platform": plat,
                        "oldUsername": uname,
                        "newUsername": canonical_u,
                        "modelId": model_id,
                    })
                active_usernames.discard(uname)
                active_usernames.add(canonical_u)
                updated_s = {**s_obj, "username": canonical_u}
                streamer_by_name[canonical_u] = updated_s
                uname = canonical_u

            # 2. Deduplicate any stale old entry still in config.streamers matching previousUsername or same modelId
            if prev_u or model_id:
                stale_candidates: list[str] = []
                for existing_s in list(self.config.get("streamers") or []):
                    if not isinstance(existing_s, dict) or not existing_s.get("username"):
                        continue
                    ex_plat = str(existing_s.get("platform") or "stripchat").strip().lower()
                    ex_u = str(existing_s.get("username") or "").strip()
                    if ex_plat != plat or not ex_u or ex_u.lower() == canonical_u.lower():
                        continue
                    ex_mid = str(self._find_meta_ci(ex_u).get("modelId") or "").strip()
                    if (prev_u and ex_u.lower() == prev_u.lower()) or (model_id and ex_mid and ex_mid == model_id):
                        stale_candidates.append(ex_u)
                for stale_u in stale_candidates:
                    if self._apply_local_rename_and_dedupe(plat, stale_u, canonical_u, model_id=model_id):
                        active_usernames.discard(stale_u)
                        active_usernames.add(canonical_u)
                        rename_events.append({
                            "platform": plat,
                            "oldUsername": stale_u,
                            "newUsername": canonical_u,
                            "modelId": model_id,
                        })

            # 3. Persist permanent modelId, previousUsername & sticky unblocked proxy/region in meta
            unblocked_proxy_url = str(presence.pop("unblockedProxyUrl", "") or "").strip()
            unblocked_proxy_id = str(presence.get("unblockedProxyId") or "").strip()
            unblocked_region = str(presence.get("unblockedRegion") or "").strip()
            unblocked_events: list[dict[str, Any]] = []
            if model_id or (prev_u and prev_u.lower() != uname.lower()) or unblocked_proxy_url:
                meta_map = self.config.setdefault("meta", {})
                cur_m = dict(meta_map.get(uname) if isinstance(meta_map.get(uname), dict) else {})
                item_changed = False
                if model_id and str(cur_m.get("modelId") or "") != model_id:
                    cur_m["modelId"] = model_id
                    item_changed = True
                if prev_u and prev_u.lower() != uname.lower():
                    cur_prev = [str(p).strip() for p in (cur_m.get("previousUsernames") or []) if str(p).strip()]
                    if not any(p.lower() == prev_u.lower() for p in cur_prev):
                        cur_prev.append(prev_u)
                        cur_m["previousUsernames"] = cur_prev[-10:]
                        if not cur_m.get("renamedFrom"):
                            cur_m["renamedFrom"] = prev_u
                        cur_m["note"] = self._merge_prev_names_into_note(str(cur_m.get("note") or ""), cur_m["previousUsernames"])
                        item_changed = True
                if unblocked_proxy_url and (
                    str(cur_m.get("unblockedProxyUrl") or "") != unblocked_proxy_url
                    or str(cur_m.get("unblockedRegion") or "") != unblocked_region
                ):
                    cur_m["unblockedProxyUrl"] = unblocked_proxy_url
                    cur_m["unblockedProxyId"] = unblocked_proxy_id
                    cur_m["unblockedRegion"] = unblocked_region
                    cur_m["unblockedProxyVerifiedAt"] = int(time.time() * 1000)
                    item_changed = True
                    unblocked_events.append({
                        "platform": plat,
                        "username": uname,
                        "unblockedProxyId": unblocked_proxy_id,
                        "unblockedProxyUrl": unblocked_proxy_url,
                        "unblockedRegion": unblocked_region,
                        "verifiedAt": cur_m["unblockedProxyVerifiedAt"],
                    })
                if item_changed:
                    meta_map[uname] = cur_m
                    meta_dirty = True
            for uev in unblocked_events:
                if self.emit_cb:
                    try:
                        await self.emit_cb("streamer_unblocked_region", uev)
                    except Exception:
                        pass

            presence["username"] = uname
            fresh_map[uname] = presence
            if target_set or emit_unchanged:
                force_emit_users.add(uname.lower())

        if meta_dirty and not rename_events:
            self._save_local()

        for ev in rename_events:
            mid_suffix = f" (ID {ev['modelId']})" if ev.get("modelId") else ""
            print(
                f"[Smart-Rename] {ev['platform']}: {ev['oldUsername']} -> {ev['newUsername']}{mid_suffix}",
                flush=True,
            )
            if self.emit_cb:
                try:
                    await self.emit_cb("streamer_renamed", ev)
                except Exception:
                    pass

        changes = self._compute_diff(fresh_map, active_usernames, force_emit_users=force_emit_users)
        sc_meta_dirty = False
        meta_map_sc = self.config.setdefault("meta", {})
        for uname, item in fresh_map.items():
            sc_val = item.get("statusChangedAt")
            if sc_val and not item.get("isOnline"):
                cur_m_sc = dict(meta_map_sc.get(uname) if isinstance(meta_map_sc.get(uname), dict) else {})
                if cur_m_sc.get("statusChangedAt") != sc_val:
                    cur_m_sc["statusChangedAt"] = sc_val
                    meta_map_sc[uname] = cur_m_sc
                    sc_meta_dirty = True
        if sc_meta_dirty and not rename_events:
            self._save_local()
        if changes and self.emit_cb:
            await self.emit_cb("presence_diff", {"changes": changes})
        if force_all and self.emit_cb:
            try:
                await self.emit_cb("presence_refresh_progress", {
                    "active": False,
                    "total": len(due),
                    "done": len(due),
                    "currentUser": "",
                    "checkingUsers": [],
                    "finished": True,
                })
            except Exception:
                pass

        non_public_show_statuses = {
            "p2p",
            "private",
            "ticketshow",
            "ticket",
            "groupshow",
            "group",
            "hidden",
            "password",
            "away",
        }
        for uname, presence in fresh_map.items():
            if not presence.get("isOnline") and not presence.get("isLive"):
                self.manually_stopped_streamers.discard(uname.strip().lower())
            r_stat = str(presence.get("roomStatus") or "").strip().lower()
            if not presence.get("isOnline") and r_stat in non_public_show_statuses and self._is_recording(uname):
                # Streamer switched from public stream to P2P / Private / Ticket / Group -> stop public recording immediately
                # without setting manual_stop so Auto-Record resumes cleanly if she returns to public later.
                self.manager.stop_record(uname, finalize=False)
            s_obj = streamer_by_name.get(uname)
            if s_obj:
                await self._maybe_auto_record(s_obj, presence)
                plat_s = str(s_obj.get("platform") or presence.get("platform") or "stripchat").strip().lower()
                ul_s = uname.strip().lower()
                # Pre-discover & pin unbanned region in background even while Offline so Online launch takes 0ms!
                if (
                    plat_s == "stripchat"
                    and presence.get("geoBanned")
                    and not self.resolver.proxy_pool.get_sticky(uname)
                    and hasattr(self.resolver, "schedule_background_region_pin")
                    and (ul_s in target_set or now >= self._offline_prepin_cooldown.get(ul_s, 0.0))
                ):
                    self._offline_prepin_cooldown[ul_s] = now + 240.0

                    async def _on_pinned(unlocked: dict[str, Any], _u: str = uname, _p: str = plat_s) -> None:
                        await self._apply_background_pinned_region(_u, _p, unlocked)

                    self.resolver.schedule_background_region_pin(uname, on_pinned=_on_pinned)

        return changes

    async def _apply_background_pinned_region(
        self,
        uname: str,
        plat: str,
        unlocked: dict[str, Any],
    ) -> None:
        p_url = str(unlocked.get("viaProxyUrl") or "").strip()
        p_id = str(unlocked.get("unblockedProxyId") or "").strip()
        reg = str(unlocked.get("unblockedRegion") or "").strip()
        mid = str(unlocked.get("modelId") or "").strip()
        if not p_url or not reg:
            return

        verified_ms = int(time.time() * 1000)
        meta_map = self.config.setdefault("meta", {})
        cur_m = dict(meta_map.get(uname) if isinstance(meta_map.get(uname), dict) else {})
        changed_meta = (
            str(cur_m.get("unblockedProxyUrl") or "") != p_url
            or str(cur_m.get("unblockedRegion") or "") != reg
            or (bool(mid) and str(cur_m.get("modelId") or "") != mid)
        )
        cur_m["unblockedProxyUrl"] = p_url
        cur_m["unblockedProxyId"] = p_id
        cur_m["unblockedRegion"] = reg
        cur_m["unblockedProxyVerifiedAt"] = verified_ms
        if mid and not cur_m.get("modelId"):
            cur_m["modelId"] = mid
        if unlocked.get("statusChangedAt") and not unlocked.get("isOnline") and cur_m.get("statusChangedAt") != unlocked["statusChangedAt"]:
            cur_m["statusChangedAt"] = unlocked["statusChangedAt"]
            changed_meta = True
        meta_map[uname] = cur_m
        if changed_meta:
            self._save_local()

        cur_pres = dict(self.last_presence.get(uname) or {})
        if cur_pres:
            cur_pres["unblockedRegion"] = reg
            cur_pres["unblockedProxyId"] = p_id
            if not cur_pres.get("coverUrl") and unlocked.get("coverUrl"):
                cur_pres["coverUrl"] = unlocked["coverUrl"]
            if not cur_pres.get("avatarUrl") and unlocked.get("avatarUrl"):
                cur_pres["avatarUrl"] = unlocked["avatarUrl"]
            if not cur_pres.get("statusChangedAt") and unlocked.get("statusChangedAt"):
                cur_pres["statusChangedAt"] = unlocked["statusChangedAt"]
            self.last_presence[uname] = cur_pres

        if self.emit_cb:
            try:
                await self.emit_cb("streamer_unblocked_region", {
                    "platform": plat,
                    "username": uname,
                    "unblockedProxyId": p_id,
                    "unblockedProxyUrl": p_url,
                    "unblockedRegion": reg,
                    "verifiedAt": verified_ms,
                })
            except Exception:
                pass
            if cur_pres:
                try:
                    await self.emit_cb("presence_diff", {"changes": {uname: cur_pres}})
                except Exception:
                    pass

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

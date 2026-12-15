from __future__ import annotations

import json
import re
import secrets
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .config import DRIVE_ROOT_FOLDER, SESSION_GAP_MINUTES, SESSIONS_DIR, SESSIONS_INDEX_FILE

VN_TZ = timezone(timedelta(hours=7))


def safe_name(value: str) -> str:
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(value or "").strip())
    clean = re.sub(r"\s+", "_", clean).strip("._")
    return clean or "item"


def sanitize_quality_for_filename(label: str, quality_url: str = "") -> str:
    clean = str(label or "").strip()
    m = re.match(r"^Auto\s*\((.*)\)$", clean, flags=re.IGNORECASE)
    if m:
        clean = m.group(1).strip()
    if not clean or clean.lower() == "auto":
        if quality_url:
            res_m = re.search(r"_(\d+p\d*)\.m3u8", quality_url, flags=re.IGNORECASE)
            if res_m:
                clean = res_m.group(1)
            elif re.search(r"/([^/?#]+)/\1\.m3u8", quality_url):
                clean = "source"
    if not clean or clean.lower() == "auto":
        return ""
    clean = re.sub(r"\(nguồn\)|\(source\)", "_source", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s*60\s*fps", "60", clean, flags=re.IGNORECASE)
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", clean)
    clean = re.sub(r"_+", "_", clean).strip("_")
    return clean


def platform_folder_name(platform: str) -> str:
    p = str(platform or "").strip().lower()
    if p in {"cb", "ctb", "chaturbate"}:
        return "Chaturbate"
    if p in {"sc", "st", "stc", "stripchat"}:
        return "Stripchat"
    return safe_name(platform or "Stream").title()


@dataclass
class StreamSession:
    session_id: str
    platform: str
    username: str
    folder_name: str
    drive_relative_dir: str
    local_dir: str
    status: str = "active"  # active | grace_period | handed_off | finalizing | completed | failed
    started_at: float = 0.0
    last_activity_at: float = 0.0
    ended_at: float | None = None
    stream_id: str = ""
    quality_label: str = "Auto"
    reconnect_count: int = 0
    next_part_index: int = 1
    parts: list[dict[str, Any]] = field(default_factory=list)
    uploaded_parts: list[dict[str, Any]] = field(default_factory=list)
    merged_full_file: dict[str, Any] | None = None
    drive_folders_by_account: dict[str, str] = field(default_factory=dict)
    active_drive_account_id: str = ""
    active_drive_email: str = ""
    error: str = ""

    def manifest_path(self) -> Path:
        return Path(self.local_dir) / "_session_manifest.json"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "sessionId": self.session_id,
            "platform": self.platform,
            "username": self.username,
            "folderName": self.folder_name,
            "driveRelativeDir": self.drive_relative_dir,
            "status": self.status,
            "startedAt": self.started_at,
            "lastActivityAt": self.last_activity_at,
            "endedAt": self.ended_at,
            "streamId": self.stream_id,
            "qualityLabel": self.quality_label,
            "reconnectCount": self.reconnect_count,
            "nextPartIndex": self.next_part_index,
            "parts": self.parts,
            "uploadedParts": self.uploaded_parts,
            "mergedFullFile": self.merged_full_file,
            "activeDriveAccountId": self.active_drive_account_id,
            "activeDriveEmail": self.active_drive_email,
            "driveFoldersByAccount": self.drive_folders_by_account,
            "error": self.error,
        }


class SmartSessionManager:
    """
    Nhận diện các lần ghi bị ngắt/reconnect gần nhau (<= gap_minutes, mặc định 20 phút)
    là CÙNG 1 buổi stream để đưa vào chung 1 folder và đánh số part nối tiếp.
    """

    def __init__(self, base_sessions_dir: Path | None = None, index_file: Path | None = None, root_folder: str = DRIVE_ROOT_FOLDER) -> None:
        self.sessions_dir = Path(base_sessions_dir or SESSIONS_DIR)
        self.index_file = Path(index_file or (self.sessions_dir.parent / SESSIONS_INDEX_FILE.name))
        self.root_folder = root_folder
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.sessions: dict[str, StreamSession] = {}
        self._last_touch_persisted: dict[str, float] = {}
        self._load()

    def _load(self) -> None:
        if not self.index_file.is_file():
            return
        try:
            raw = json.loads(self.index_file.read_text(encoding="utf-8"))
            for sid, data in (raw.get("sessions") or {}).items():
                if isinstance(data, dict):
                    self.sessions[sid] = StreamSession(**data)
        except Exception:
            pass

    def _save(self) -> None:
        payload = {"sessions": {sid: s.to_dict() for sid, s in self.sessions.items()}}
        tmp = self.index_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.index_file)

    def save_session(self, session: StreamSession) -> None:
        self.sessions[session.session_id] = session
        local_dir = Path(session.local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        session.manifest_path().write_text(
            json.dumps(session.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._save()

    def resolve_or_create_session(
        self,
        platform: str,
        username: str,
        *,
        stream_id: str = "",
        quality_label: str = "Auto",
        gap_minutes: int | None = None,
        now: float | None = None,
    ) -> tuple[StreamSession, bool]:
        """
        Returns (session, is_resumed).
        If a previous session for (platform, username) has last_activity_at within `gap_minutes`
        (default 20 minutes) and is not explicitly finalized/completed, resumes into the same folder.
        """
        ts = float(now if now is not None else time.time())
        gap_sec = max(1, int(gap_minutes if gap_minutes is not None else SESSION_GAP_MINUTES)) * 60
        norm_plat = str(platform or "stripchat").strip().lower()
        norm_user = safe_name(username)

        candidates = [
            s for s in self.sessions.values()
            if s.platform == norm_plat
            and s.username.lower() == norm_user.lower()
            and s.status not in {"completed", "finalizing", "handed_off"}
        ]
        candidates.sort(key=lambda s: s.last_activity_at, reverse=True)

        for cand in candidates:
            elapsed = ts - float(cand.last_activity_at or cand.started_at or 0.0)
            same_stream = bool(stream_id and cand.stream_id and str(stream_id) == str(cand.stream_id))
            if elapsed <= gap_sec or (same_stream and elapsed <= gap_sec * 1.5):
                cand.status = "active"
                cand.last_activity_at = ts
                cand.reconnect_count += 1
                if stream_id:
                    cand.stream_id = str(stream_id)
                if quality_label and quality_label != "Auto":
                    cand.quality_label = quality_label
                self.save_session(cand)
                return cand, True

        dt_str = datetime.fromtimestamp(ts, tz=VN_TZ).strftime("%Y-%m-%d_%H-%M")
        short_id = secrets.token_hex(3)
        session_id = f"{norm_user}_{dt_str}_{short_id}"
        plat_dir = platform_folder_name(norm_plat)
        folder_name = f"{dt_str}_{plat_dir}_{short_id}"
        drive_rel = f"{self.root_folder}/{norm_user}/{folder_name}"
        local_dir = self.sessions_dir / norm_user / folder_name
        (local_dir / "raw").mkdir(parents=True, exist_ok=True)
        (local_dir / "parts").mkdir(parents=True, exist_ok=True)

        session = StreamSession(
            session_id=session_id,
            platform=norm_plat,
            username=norm_user,
            folder_name=folder_name,
            drive_relative_dir=drive_rel,
            local_dir=str(local_dir),
            status="active",
            started_at=ts,
            last_activity_at=ts,
            stream_id=str(stream_id or ""),
            quality_label=quality_label or "Auto",
        )
        self.save_session(session)
        return session, False

    def import_or_resume_session(
        self,
        session_data: dict[str, Any],
        *,
        now: float | None = None,
    ) -> StreamSession:
        """
        Hydrate or merge a StreamSession handed off from another Colab server
        so recording continues seamlessly on next_part_index in the exact same Drive folder.
        """
        ts = float(now if now is not None else time.time())
        sid = str(session_data.get("session_id") or session_data.get("sessionId") or "").strip()
        norm_plat = str(session_data.get("platform") or "stripchat").strip().lower()
        norm_user = safe_name(str(session_data.get("username") or "streamer"))
        if not sid:
            sess, _ = self.resolve_or_create_session(norm_plat, norm_user, now=ts)
            return sess

        folder_name = str(session_data.get("folder_name") or session_data.get("folderName") or "").strip()
        if not folder_name:
            dt_str = datetime.fromtimestamp(ts, tz=VN_TZ).strftime("%Y-%m-%d_%H-%M")
            folder_name = f"{dt_str}_{platform_folder_name(norm_plat)}_{sid[-6:]}"

        drive_rel = str(
            session_data.get("drive_relative_dir")
            or session_data.get("driveRelativeDir")
            or f"{self.root_folder}/{norm_user}/{folder_name}"
        ).strip()

        local_dir = self.sessions_dir / norm_user / folder_name
        (local_dir / "raw").mkdir(parents=True, exist_ok=True)
        (local_dir / "parts").mkdir(parents=True, exist_ok=True)

        incoming_parts = list(session_data.get("parts") or [])
        incoming_uploaded = list(session_data.get("uploaded_parts") or session_data.get("uploadedParts") or [])
        max_existing_idx = max(
            [int(p.get("index") or 0) for p in incoming_parts + incoming_uploaded] or [0]
        )
        raw_next_idx = int(
            session_data.get("next_part_index")
            or session_data.get("nextPartIndex")
            or (max_existing_idx + 1)
        )
        next_idx = max(raw_next_idx, max_existing_idx + 1, 1)

        existing = self.sessions.get(sid)
        if existing:
            next_idx = max(next_idx, existing.next_part_index)
            seen_part_names = {p.get("fileName") for p in incoming_parts if isinstance(p, dict)}
            for ep in existing.parts:
                if ep.get("fileName") not in seen_part_names:
                    incoming_parts.append(ep)
            seen_up_names = {u.get("fileName") for u in incoming_uploaded if isinstance(u, dict)}
            for eu in existing.uploaded_parts:
                if eu.get("fileName") not in seen_up_names:
                    incoming_uploaded.append(eu)

        folders_map = dict(
            session_data.get("drive_folders_by_account")
            or session_data.get("driveFoldersByAccount")
            or (existing.drive_folders_by_account if existing else {})
        )
        started_at = float(
            session_data.get("started_at")
            or session_data.get("startedAt")
            or (existing.started_at if existing else ts)
            or ts
        )

        session = StreamSession(
            session_id=sid,
            platform=norm_plat,
            username=norm_user,
            folder_name=folder_name,
            drive_relative_dir=drive_rel,
            local_dir=str(local_dir),
            status="active",
            started_at=started_at,
            last_activity_at=ts,
            stream_id=str(session_data.get("stream_id") or session_data.get("streamId") or (existing.stream_id if existing else "")),
            quality_label=str(session_data.get("quality_label") or session_data.get("qualityLabel") or "Auto"),
            reconnect_count=int(session_data.get("reconnect_count") or session_data.get("reconnectCount") or 0),
            next_part_index=next_idx,
            parts=incoming_parts,
            uploaded_parts=incoming_uploaded,
            merged_full_file=session_data.get("merged_full_file") or session_data.get("mergedFullFile") or (existing.merged_full_file if existing else None),
            drive_folders_by_account={str(k): str(v) for k, v in folders_map.items() if k and v},
            active_drive_account_id=str(
                session_data.get("active_drive_account_id")
                or session_data.get("activeDriveAccountId")
                or (existing.active_drive_account_id if existing else "")
            ),
            active_drive_email=str(
                session_data.get("active_drive_email")
                or session_data.get("activeDriveEmail")
                or (existing.active_drive_email if existing else "")
            ),
        )
        self.save_session(session)
        return session

    def touch_activity(self, session_id: str, now: float | None = None) -> StreamSession | None:
        s = self.sessions.get(session_id)
        if not s:
            return None
        ts = float(now if now is not None else time.time())
        s.last_activity_at = ts
        last_saved = self._last_touch_persisted.get(session_id, 0.0)
        if ts - last_saved >= 15.0:
            self._last_touch_persisted[session_id] = ts
            self.save_session(s)
        return s

    def allocate_part_name(
        self,
        session_id: str,
        quality_label: str = "",
        ext: str = ".mkv",
        quality_url: str = "",
    ) -> tuple[int, str, Path]:
        s = self.sessions[session_id]
        idx = s.next_part_index
        s.next_part_index += 1
        q_clean = sanitize_quality_for_filename(quality_label or s.quality_label or "", quality_url)
        suffix = f"_{q_clean}" if q_clean else ""
        ts_str = datetime.fromtimestamp(s.started_at or time.time(), tz=VN_TZ).strftime("%Y%m%d%H%M%S")
        filename = f"{s.username}{suffix}_{ts_str}_part{idx:03d}{ext}"
        part_path = Path(s.local_dir) / "parts" / filename
        part_path.parent.mkdir(parents=True, exist_ok=True)
        self.save_session(s)
        return idx, filename, part_path

    def record_part_created(self, session_id: str, part_meta: dict[str, Any]) -> None:
        s = self.sessions[session_id]
        s.parts.append(part_meta)
        s.last_activity_at = time.time()
        self.save_session(s)

    def record_part_uploaded(self, session_id: str, upload_meta: dict[str, Any]) -> None:
        s = self.sessions[session_id]
        # Avoid duplicates
        s.uploaded_parts = [u for u in s.uploaded_parts if u.get("fileName") != upload_meta.get("fileName")]
        s.uploaded_parts.append(upload_meta)
        if upload_meta.get("driveAccountId"):
            s.active_drive_account_id = str(upload_meta["driveAccountId"])
        if upload_meta.get("driveAccountEmail"):
            s.active_drive_email = str(upload_meta["driveAccountEmail"])
        if upload_meta.get("driveFolderId") and upload_meta.get("driveAccountId"):
            s.drive_folders_by_account[str(upload_meta["driveAccountId"])] = str(upload_meta["driveFolderId"])
        s.last_activity_at = time.time()
        self.save_session(s)

    def get(self, session_id: str) -> StreamSession | None:
        return self.sessions.get(session_id)

    def list_sessions(self) -> list[dict[str, Any]]:
        return [
            s.to_public_dict()
            for s in sorted(self.sessions.values(), key=lambda x: x.last_activity_at, reverse=True)
        ]

    def find_expired_grace_sessions(self, *, gap_minutes: int | None = None, now: float | None = None) -> list[StreamSession]:
        ts = float(now if now is not None else time.time())
        gap_sec = max(1, int(gap_minutes if gap_minutes is not None else SESSION_GAP_MINUTES)) * 60
        expired = []
        for s in self.sessions.values():
            if s.status == "grace_period" and (ts - float(s.last_activity_at or 0)) > gap_sec:
                expired.append(s)
        return expired

from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

NO_AUTH = os.environ.get("COLAB_NO_AUTH", "").lower() in {"1", "true", "yes"}
IS_GITHUB_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"

_explicit_env = os.environ.get("CTBCAP_ENV", "").strip().lower()
if _explicit_env == "kaggle":
    IS_KAGGLE, IS_COLAB = True, False
elif _explicit_env in {"colab", "google_colab"}:
    IS_KAGGLE, IS_COLAB = False, True
else:
    _colab_markers = bool(
        "google.colab" in sys.modules
        or os.environ.get("COLAB_RELEASE_TAG") is not None
        or os.environ.get("COLAB_BACKEND_VERSION") is not None
        or (os.name != "nt" and Path("/content").is_dir() and not Path("/kaggle/working").is_dir())
    )
    _kaggle_markers = bool(
        os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is not None
        or os.environ.get("KAGGLE_URL_BASE") is not None
        or (os.name != "nt" and Path("/kaggle/working").is_dir() and not Path("/content").is_dir())
    )
    IS_COLAB = not IS_GITHUB_ACTIONS and _colab_markers and not _kaggle_markers
    IS_KAGGLE = not IS_GITHUB_ACTIONS and _kaggle_markers and not _colab_markers

IS_LOCAL = os.environ.get("COLAB_LOCAL") == "1" or NO_AUTH or (not IS_KAGGLE and not IS_COLAB and not IS_GITHUB_ACTIONS)
ENV_NAME = "Kaggle" if IS_KAGGLE else ("Colab" if IS_COLAB else "Local")

if os.name == "nt":
    _default_base = str(Path(__file__).resolve().parents[1] / "tmp_work")
elif IS_KAGGLE:
    _default_base = "/kaggle/working/ctbcap_tmp"
elif IS_COLAB:
    _default_base = "/content/ctbcap_tmp"
else:
    _default_base = "/tmp/ctbcap_tmp"

BASE_DIR = Path(os.environ.get("CTBCAP_COLAB_TMP", _default_base))
SESSIONS_DIR = BASE_DIR / "sessions"
SESSIONS_INDEX_FILE = BASE_DIR / "sessions_index.json"

SERVER_TOKEN = "" if NO_AUTH else (os.environ.get("COLAB_SERVER_TOKEN") or secrets.token_urlsafe(32))
PUBLIC_URL = os.environ.get("COLAB_PUBLIC_URL", "")
HOST = os.environ.get("COLAB_HOST", "127.0.0.1" if (NO_AUTH or os.environ.get("COLAB_LOCAL") == "1") else "0.0.0.0")
PORT = int(os.environ.get("COLAB_PORT", "8000"))

COLAB_RELAY_URL = os.environ.get("CTBCAP_RELAY_URL", "") or os.environ.get("COLAB_RELAY_URL", "")
COLAB_RELAY_ROOM_ID = os.environ.get("CTBCAP_RELAY_ROOM_ID", "") or os.environ.get("COLAB_RELAY_ROOM_ID", "")
COLAB_RELAY_TOKEN = os.environ.get("CTBCAP_RELAY_TOKEN", "") or os.environ.get("COLAB_RELAY_TOKEN", "")

SESSION_GAP_MINUTES = int(os.environ.get("CTBCAP_SESSION_GAP_MINUTES", "20"))
MIN_PART_SECONDS = int(os.environ.get("CTBCAP_MIN_PART_SECONDS", "120"))
DEFAULT_SPLIT_MINUTES = int(os.environ.get("CTBCAP_DEFAULT_SPLIT_MINUTES", "30"))
RESERVE_DRIVE_BYTES = int(os.environ.get("CTBCAP_RESERVE_DRIVE_BYTES", str(300 * 1024 * 1024)))
SAFETY_DISK_FREE_BYTES = int(os.environ.get("CTBCAP_SAFETY_DISK_FREE_BYTES", str(2 * 1024 * 1024 * 1024)))
DRIVE_ROOT_FOLDER = os.environ.get("CTBCAP_DRIVE_ROOT_FOLDER", "CtbCap_Recordings")

KAGGLE_AUTO_STOP_MINUTES = int(os.environ.get("KAGGLE_AUTO_STOP_MINUTES", "10"))
AUTO_STOP_ENABLED = (IS_KAGGLE and KAGGLE_AUTO_STOP_MINUTES > 0) or (os.environ.get("COLAB_AUTO_STOP", "").lower() in {"1", "true", "yes"})
AUTO_STOP_IDLE_MINUTES = KAGGLE_AUTO_STOP_MINUTES if IS_KAGGLE else int(os.environ.get("AUTO_STOP_IDLE_MINUTES", "10"))

SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

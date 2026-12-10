from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ENV_NAME, HOST, IS_COLAB, IS_KAGGLE, NO_AUTH, PORT  # noqa: E402

if os.name != "nt" and (IS_COLAB or IS_KAGGLE) and (ROOT / ".git").exists():
    try:
        subprocess.run(["git", "pull", "--ff-only"], cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
    except Exception:
        pass

if __name__ == "__main__":
    print("=" * 66, flush=True)
    print(f"      CtbCap Colab Cloud Recorder ({ENV_NAME} Environment)     ", flush=True)
    print(f"      Host: {HOST}:{PORT} | Auth: {'DISABLED' if NO_AUTH else 'ENABLED'}", flush=True)
    print("=" * 66, flush=True)
    uvicorn.run("src.server:app", host=HOST, port=PORT, log_level="warning")

from __future__ import annotations

import math
import os
import pathlib
import shutil
import subprocess
import sys
import time


def ensure_dependencies() -> None:
    if shutil.which("ffmpeg") is None and os.name != "nt":
        print("[Bootstrap] Installing ffmpeg & aria2...", flush=True)
        sudo = [] if (hasattr(os, "geteuid") and os.geteuid() == 0) else ["sudo"]
        subprocess.run([*sudo, "apt-get", "update", "-qq"], check=False)
        subprocess.run(
            [*sudo, "apt-get", "install", "-y", "-qq", "git", "curl", "wget", "ffmpeg", "aria2"],
            check=False,
        )


def prepare_workspace() -> pathlib.Path:
    here = pathlib.Path(__file__).resolve()
    if (here.parents[1] / "src" / "server.py").is_file():
        return here.parents[1]

    repo = os.environ.get("CTBCAP_PUBLIC_REPO", "https://github.com/CeatursHarmginton/sc-recorder.git").strip()
    root = pathlib.Path("/content/ctbcap-colab-public")
    if root.exists() and (root / ".git").exists():
        subprocess.run(["git", "-C", str(root), "pull", "--ff-only"], check=False)
    else:
        if root.exists():
            shutil.rmtree(root, ignore_errors=True)
        subprocess.check_call(["git", "clone", "--depth", "1", repo, str(root)])
    colab_dir = root / "colab" if (root / "colab").is_dir() else root
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(colab_dir / "requirements.txt")])
    return colab_dir


def run_supervised(colab_dir: pathlib.Path) -> int:
    os.chdir(colab_dir)
    os.environ.setdefault("CTBCAP_ENV", "colab")
    os.environ.setdefault("CTBCAP_FLEET_MANAGED", "1")
    os.environ.setdefault("CTBCAP_EXIT_ON_DRAIN", "1")

    start_time = time.time()
    last_pulse = start_time
    crash_times: list[float] = []

    while True:
        proc = subprocess.Popen(
            [sys.executable, "scripts/start_colab_server.py"],
            cwd=str(colab_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        while proc.poll() is None:
            line = proc.stdout.readline() if proc.stdout else ""
            if line:
                print(line.rstrip(), flush=True)
            now = time.time()
            if now - last_pulse >= 60:
                last_pulse = now
                _ = sum(math.sin(i) for i in range(1200))
                print(f"[Fleet-KeepAlive] Uptime: {int((now - start_time) / 60)}m | PID: {proc.pid}", flush=True)
            time.sleep(0.25)

        rc = proc.returncode or 0
        if rc == 0:
            print("[Fleet-Supervisor] Colab worker exited cleanly (code=0).", flush=True)
            return 0

        now_c = time.time()
        crash_times = [t for t in crash_times if now_c - t < 180.0]
        crash_times.append(now_c)
        if len(crash_times) >= 6:
            print("[Fleet-Supervisor] Too many crashes within 3 minutes; aborting so Orchestrator can heal.", flush=True)
            return rc

        print(f"[Fleet-Supervisor] Worker exited (code={rc}). Restarting in 3s...", flush=True)
        time.sleep(3.0)


if __name__ == "__main__":
    ensure_dependencies()
    workspace = prepare_workspace()
    raise SystemExit(run_supervised(workspace))

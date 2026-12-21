#!/usr/bin/env python3
"""Create a local venv, install deps, ensure scenario clips exist, launch Streamlit."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
SCENARIOS_DIR = ROOT / "data" / "scenarios"
GENERATE_SCRIPT = ROOT / "scripts" / "generate_scenarios.py"
APP = ROOT / "app.py"
MIN_PYTHON = (3, 10)


def venv_python() -> Path:
    if sys.platform == "win32":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def in_project_venv() -> bool:
    try:
        return Path(sys.executable).resolve() == venv_python().resolve()
    except OSError:
        return False


def run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    print(f"\n> {' '.join(cmd)}\n")
    return subprocess.run(cmd, cwd=ROOT, check=check)


def ensure_python_version() -> None:
    if sys.version_info < MIN_PYTHON:
        need = ".".join(map(str, MIN_PYTHON))
        have = ".".join(map(str, sys.version_info[:3]))
        sys.exit(f"Python {need}+ required (found {have}). Install from https://www.python.org/downloads/")


def ensure_venv() -> None:
    if VENV_DIR.is_dir() and not venv_python().is_file():
        print("Removing incomplete .venv …")
        import shutil

        shutil.rmtree(VENV_DIR)

    if not VENV_DIR.is_dir():
        print("Creating virtual environment in .venv …")
        run([sys.executable, "-m", "venv", str(VENV_DIR)])

    if not in_project_venv():
        print("Re-launching with project virtual environment …")
        result = subprocess.run(
            [str(venv_python()), str(ROOT / "run_dashboard.py"), *sys.argv[1:]],
            cwd=ROOT,
        )
        raise SystemExit(result.returncode)


def ensure_dependencies() -> None:
    run([str(venv_python()), "-m", "pip", "install", "--upgrade", "pip"])
    run([str(venv_python()), "-m", "pip", "install", "-r", str(REQUIREMENTS)])


def ensure_scenarios() -> None:
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)
    clips = list(SCENARIOS_DIR.glob("scenario_*.mp4"))
    if len(clips) >= 6:
        print(f"Found {len(clips)} scenario clip(s); skipping generation.")
        return
    print("Generating synthetic scenario clips (first run) …")
    run([str(venv_python()), str(GENERATE_SCRIPT)])


def streamlit_healthy(port: int) -> bool:
    url = f"http://127.0.0.1:{port}/_stcore/health"
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            body = response.read().decode().strip().lower()
            return response.status == 200 and body == "ok"
    except (OSError, urllib.error.URLError, ValueError):
        return False


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def resolve_streamlit_port(preferred: int) -> int:
    if not port_in_use(preferred):
        return preferred
    if streamlit_healthy(preferred):
        print(f"\nDashboard is already running at http://localhost:{preferred}")
        print("Open that URL in your browser, or stop the other terminal (Ctrl+C) and run again.\n")
        raise SystemExit(0)
    for candidate in range(preferred + 1, preferred + 10):
        if not port_in_use(candidate):
            print(f"\nPort {preferred} is taken by another app; using http://localhost:{candidate} instead.\n")
            return candidate
    sys.exit(
        f"Ports {preferred}–{preferred + 9} are all in use. "
        "Close the other program or set TRACKER_STREAMLIT_PORT to a free port."
    )


def launch_dashboard(extra: list[str]) -> None:
    preferred = int(os.environ.get("TRACKER_STREAMLIT_PORT", "8501"))
    port = str(resolve_streamlit_port(preferred))
    cmd = [
        str(venv_python()),
        "-m",
        "streamlit",
        "run",
        str(APP),
        "--server.headless",
        "true",
        "--server.port",
        port,
        *extra,
    ]
    print(f"\nDashboard: http://localhost:{port}\n(Press Ctrl+C to stop.)\n")
    run(cmd)


def main() -> None:
    ensure_python_version()
    ensure_venv()
    ensure_dependencies()
    ensure_scenarios()
    launch_dashboard(sys.argv[1:])


if __name__ == "__main__":
    main()
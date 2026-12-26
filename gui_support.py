#!/usr/bin/env python3
"""Small helpers shared by the DroneDEM GUI tabs."""

from __future__ import annotations

import ctypes
import re
import subprocess
import sys
from pathlib import Path


def run_slug(name: str) -> str:
    """Folder-safe name for a reconstruction run."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip()).strip("._-")
    return slug or "survey"


class KeepAwake:
    """Stop the computer sleeping during a long reconstruction."""

    def __init__(self):
        self._process = None
        self._windows = False

    def start(self):
        self.stop()
        if sys.platform == "darwin":
            self._process = subprocess.Popen(
                ["caffeinate", "-dims"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
            self._windows = True

    def stop(self):
        if self._process is not None:
            self._process.terminate()
            self._process = None
        if self._windows:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            self._windows = False


def existing_run(runs_dir: Path, preferred: str | None = None) -> Path | None:
    """Pick a finished run folder: the preferred name, then 'full', then the newest."""
    runs_dir = Path(runs_dir).expanduser()
    if not runs_dir.is_dir():
        return None
    candidates = []
    if preferred:
        candidates.append(runs_dir / preferred)
    candidates.append(runs_dir / "full")
    for path in candidates:
        if (path / "results").is_dir() or (path / "check.json").exists():
            return path
    finished = [p for p in runs_dir.iterdir()
                if p.is_dir() and ((p / "results").is_dir() or (p / "check.json").exists())]
    if not finished:
        return None
    return max(finished, key=lambda p: p.stat().st_mtime)

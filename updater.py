#!/usr/bin/env python3
"""Check GitHub for a newer DroneDEM release and prepare the installer.

    python updater.py
    python updater.py --download
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from version import GITHUB_LATEST_API, GITHUB_RELEASES, VERSION

HERE = Path(__file__).resolve().parent
USER_AGENT = f"DroneDEM/{VERSION}"


class UpdateError(RuntimeError):
    """The update check or download could not finish."""


def parse_version(text: str) -> tuple[int, ...]:
    """Turn 1.2.0 or v1.2.0 into a comparable tuple."""
    cleaned = str(text or "").strip().lstrip("vV")
    parts = []
    for piece in cleaned.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:4])


def is_newer(latest: str, current: str = VERSION) -> bool:
    return parse_version(latest) > parse_version(current)


def cache_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "DroneDEM" / "updates"
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "DroneDEM" / "Cache" / "updates"
    return Path.home() / ".cache" / "DroneDEM" / "updates"


def install_kind(app_dir: Path | None = None) -> str:
    """Return standalone for an installed copy, otherwise developer."""
    root = Path(app_dir) if app_dir else HERE
    if root.name == "app" and root.parent.name == "Resources":
        return "standalone"
    if root.name == "app" and (root.parent / "venv").exists():
        return "standalone"
    return "developer"


def package_suffix() -> str | None:
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine in {"arm64", "aarch64"}:
        return "-macOS-arm64.zip"
    if os.name == "nt":
        return "-windows-x64.zip"
    return None


def choose_asset(assets: list[dict], suffix: str | None = None) -> dict | None:
    wanted = suffix if suffix is not None else package_suffix()
    if not wanted:
        return None
    for asset in assets:
        name = str(asset.get("name") or "")
        if name.endswith(wanted):
            return asset
    return None


def _request(url: str, timeout: int = 30):
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json",
        },
    )
    return urllib.request.urlopen(request, timeout=timeout)


def fetch_latest_release(opener=None) -> dict:
    """Read the latest GitHub release and pick the package for this computer."""
    open_url = opener or _request
    try:
        with open_url(GITHUB_LATEST_API) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise UpdateError(f"GitHub returned {error.code} while checking for updates.") from error
    except urllib.error.URLError as error:
        raise UpdateError("Could not reach GitHub to check for updates.") from error
    except (TimeoutError, json.JSONDecodeError, OSError) as error:
        raise UpdateError("The update check did not finish.") from error

    tag = str(payload.get("tag_name") or payload.get("name") or "")
    version = tag.lstrip("vV") or VERSION
    assets = list(payload.get("assets") or [])
    asset = choose_asset(assets)
    return {
        "version": version,
        "tag": tag,
        "name": payload.get("name") or f"DroneDEM {version}",
        "notes": (payload.get("body") or "").strip(),
        "page": payload.get("html_url") or GITHUB_RELEASES,
        "asset_name": None if asset is None else asset.get("name"),
        "asset_url": None if asset is None else asset.get("browser_download_url"),
        "asset_size": None if asset is None else asset.get("size"),
        "newer": is_newer(version),
        "current": VERSION,
        "kind": install_kind(),
        "package_suffix": package_suffix(),
    }


def download_file(url: str, dest: Path, progress=None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with _request(url, timeout=120) as response:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            with tmp.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        if tmp.exists():
            tmp.unlink()
        raise UpdateError("The update package did not download.") from error
    tmp.replace(dest)
    return dest


def extract_package(archive: Path, dest: Path) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(dest)
    if sys.platform == "darwin":
        subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(dest)], check=False)
        for path in dest.rglob("*"):
            if path.suffix in {".command", ".sh"} or path.name.endswith(".command"):
                path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return dest


def find_installer(extracted: Path) -> Path:
    names = ("Install DroneDEM.command", "Install DroneDEM.bat")
    for name in names:
        matches = sorted(extracted.rglob(name))
        if matches:
            installer = matches[0]
            if installer.suffix == ".command":
                installer.chmod(installer.stat().st_mode | stat.S_IEXEC)
            return installer
    raise UpdateError("The downloaded package did not contain the installer.")


def download_update(release: dict, progress=None) -> Path:
    url = release.get("asset_url")
    name = release.get("asset_name")
    if not url or not name:
        raise UpdateError("This computer has no matching DroneDEM package in the latest release.")
    folder = cache_dir() / str(release["version"])
    archive = download_file(url, folder / name, progress=progress)
    extracted = extract_package(archive, folder / "package")
    return find_installer(extracted)


def launch_installer_after_exit(installer: Path, pid: int | None = None) -> None:
    """Start the installer after this DroneDEM process has quit."""
    pid = os.getpid() if pid is None else pid
    installer = Path(installer)
    if sys.platform == "darwin":
        script = cache_dir() / "run_update.command"
        script.write_text(
            "#!/bin/zsh\n"
            f"while kill -0 {pid} 2>/dev/null; do sleep 0.4; done\n"
            f'open "{installer}"\n',
            encoding="utf-8",
        )
        script.chmod(0o755)
        subprocess.Popen(["/bin/zsh", str(script)], start_new_session=True)
        return
    if os.name == "nt":
        script = cache_dir() / "run_update.bat"
        script.write_text(
            "@echo off\r\n"
            ":wait\r\n"
            f'tasklist /FI "PID eq {pid}" | find "{pid}" >nul\r\n'
            "if not errorlevel 1 (\r\n"
            "  timeout /t 1 /nobreak >nul\r\n"
            "  goto wait\r\n"
            ")\r\n"
            f'start "" "{installer}"\r\n',
            encoding="utf-8",
        )
        subprocess.Popen(
            ["cmd", "/c", str(script)],
            start_new_session=True,
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )
        return
    raise UpdateError("The updater can install a new release on Mac and Windows.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true",
                        help="Download the matching installer when a newer release exists")
    args = parser.parse_args(argv)
    release = fetch_latest_release()
    print(f"Installed: {release['current']}")
    print(f"Latest:    {release['version']}")
    if not release["newer"]:
        print("DroneDEM is up to date.")
        return 0
    print(f"A newer release is available: {release['page']}")
    if args.download:
        installer = download_update(release)
        print(f"Installer: {installer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

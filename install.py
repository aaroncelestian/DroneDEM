#!/usr/bin/env python3
"""Install DroneDEM and its reconstruction engines.

Developer use, from a source checkout:
    python3 install.py
    python3 install.py --skip-openmvs

Standalone use, after the bootstrap has downloaded a private Python:
    python3 install.py --standalone --payload /path/to/payload
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from version import VERSION
VENV = HERE / ".venv"
OPENMVS = HERE / ".openmvs"
PYTHON_RELEASE = "20261215"
PYTHON_VERSION = "3.12.16"
OPENMVS_VERSION = "v2.4.0"
APP_SOURCES = (
    "dem_gui_main.py",
    "dng_metadata_extractor.py",
    "flight_path_plotter.py",
    "reconstruction_runner.py",
    "detail_rebuild.py",
    "detail_subset.py",
    "map_export.py",
    "import_lidar.py",
    "colmap_worker.py",
    "surface_products.py",
    "channel_relief.py",
    "reference_terrain.py",
    "photo_files.py",
    "gui_support.py",
    "matplotlib_config.py",
    "topo_transects.py",
    "pit_map.py",
    "topo_map.py",
    "flythrough.py",
    "flythrough_gl.py",
    "landscape.py",
    "ortho_clean.py",
    "camera_detect.py",
    "install.py",
    "check_install.py",
    "updater.py",
    "version.py",
    "requirements.txt",
    "README.md",
    "LICENSE",
    "gui_tabs",
    "gui_dialogs",
    "assets",
)


def python_in_venv(venv: Path | None = None) -> Path:
    root = venv or VENV
    return root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(command, **kwargs):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.check_call(command, **kwargs)


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using cached {dest.name}")
        return dest
    print(f"Downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def cache_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "DroneDEM"
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "DroneDEM" / "Cache"
    return Path.home() / ".cache" / "DroneDEM"


def python_standalone_url() -> str:
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine in {"arm64", "aarch64"}:
        triple = "aarch64-apple-darwin"
    elif sys.platform == "darwin":
        triple = "x86_64-apple-darwin"
    elif os.name == "nt":
        triple = "x86_64-pc-windows-msvc"
    elif machine in {"arm64", "aarch64"}:
        triple = "aarch64-unknown-linux-gnu"
    else:
        triple = "x86_64-unknown-linux-gnu"
    name = (f"cpython-{PYTHON_VERSION}+{PYTHON_RELEASE}-{triple}"
            "-install_only_stripped.tar.gz")
    return ("https://github.com/astral-sh/python-build-standalone/releases/download/"
            f"{PYTHON_RELEASE}/{name}")


def openmvs_archive() -> tuple[str, str]:
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine in {"arm64", "aarch64"}:
        name = "OpenMVS_macOS_arm64.zip"
    elif os.name == "nt":
        name = "OpenMVS_Windows_x64.zip"
    elif sys.platform.startswith("linux"):
        name = "OpenMVS_Ubuntu_x64.zip"
    else:
        raise SystemExit(
            "No official OpenMVS build is published for this computer. "
            "Apple Silicon, Windows x64 and Ubuntu x64 are supported.")
    url = ("https://github.com/cdcseacave/openMVS/releases/download/"
           f"{OPENMVS_VERSION}/{name}")
    return url, name


def find_openmvs_programs(root: Path) -> Path | None:
    names = ["DensifyPointCloud.exe", "DensifyPointCloud"]
    for folder, _, files in os.walk(root):
        if any(name in files for name in names):
            return Path(folder)
    return None


def install_openmvs(target: Path) -> Path:
    densify = target / "bin" / ("DensifyPointCloud.exe" if os.name == "nt" else "DensifyPointCloud")
    interface = target / "bin" / ("InterfaceCOLMAP.exe" if os.name == "nt" else "InterfaceCOLMAP")
    if densify.exists() and interface.exists():
        print(f"OpenMVS already installed in {target}")
        return target / "bin"
    url, name = openmvs_archive()
    archive = download(url, cache_dir() / name)
    with tempfile.TemporaryDirectory() as tmp:
        extract = Path(tmp) / "openmvs"
        extract.mkdir()
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as zipped:
                zipped.extractall(extract)
        else:
            with tarfile.open(archive) as tar:
                tar.extractall(extract)
        found = find_openmvs_programs(extract)
        if found is None:
            raise SystemExit(f"OpenMVS archive {name} did not contain DensifyPointCloud.")
        bin_dir = target / "bin"
        if bin_dir.exists():
            shutil.rmtree(bin_dir)
        shutil.copytree(found, bin_dir)
    if os.name != "nt":
        for program in (target / "bin").iterdir():
            if program.is_file():
                program.chmod(program.stat().st_mode | stat.S_IEXEC)
    if not densify.exists():
        raise SystemExit(f"OpenMVS installed, but {densify} is missing.")
    print(f"OpenMVS ready in {target / 'bin'}")
    return target / "bin"


def copy_sources(payload: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in APP_SOURCES:
        source = payload / name
        target = dest / name
        if not source.exists():
            continue
        if source.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target, ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", ".DS_Store"))
        else:
            shutil.copy2(source, target)


def codesign_identity() -> str:
    """Prefer a Developer ID certificate, then Apple Development, then ad-hoc."""
    if sys.platform != "darwin":
        return "-"
    try:
        text = subprocess.check_output(
            ["security", "find-identity", "-v", "-p", "codesigning"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return "-"
    developer = development = None
    for line in text.splitlines():
        if '"' not in line:
            continue
        name = line.split('"')[1]
        if name.startswith("Developer ID Application:") and developer is None:
            developer = name
        elif name.startswith("Apple Development:") and development is None:
            development = name
    return developer or development or "-"


def sign_macos(path: Path) -> None:
    identity = codesign_identity()
    command = ["codesign", "--force", "--deep", "--sign", identity, str(path)]
    if identity != "-":
        stamped = subprocess.run(command + ["--timestamp"], check=False)
        if stamped.returncode == 0:
            return
    subprocess.run(command, check=False)


def write_macos_app(app: Path, resources: Path) -> None:
    macos = app / "Contents" / "MacOS"
    macos.mkdir(parents=True, exist_ok=True)
    (app / "Contents" / "Resources").mkdir(parents=True, exist_ok=True)
    launcher = macos / "DroneDEM"
    launcher.write_text(
        "#!/bin/zsh\n"
        'ROOT="$(cd "$(dirname "$0")/.." && pwd)"\n'
        'RESOURCES="$ROOT/Resources"\n'
        'export DRONEDEM_OPENMVS="$RESOURCES/openmvs/bin"\n'
        'cd "$RESOURCES/app"\n'
        'exec "$RESOURCES/venv/bin/python" "$RESOURCES/app/dem_gui_main.py"\n',
        encoding="utf-8")
    launcher.chmod(0o755)
    icon = resources / "app" / "assets" / "drone_icon.icns"
    if icon.exists():
        shutil.copy2(icon, app / "Contents" / "Resources" / "DroneDEM.icns")
    (app / "Contents" / "Info.plist").write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>DroneDEM</string>
  <key>CFBundleDisplayName</key><string>DroneDEM</string>
  <key>CFBundleIdentifier</key><string>com.dronedem.app</string>
  <key>CFBundleVersion</key><string>{VERSION}</string>
  <key>CFBundleShortVersionString</key><string>{VERSION}</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>DroneDEM</string>
  <key>CFBundleIconFile</key><string>DroneDEM</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
""",
        encoding="utf-8")
    sign_macos(app)
    subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(app)], check=False)


def write_windows_launcher(prefix: Path) -> Path:
    launcher = prefix / "DroneDEM.bat"
    launcher.write_text(
        "@echo off\r\n"
        f'set "DRONEDEM_OPENMVS={prefix / "openmvs" / "bin"}"\r\n'
        f'cd /d "{prefix / "app"}"\r\n'
        f'"{python_in_venv(prefix / "venv")}" "{prefix / "app" / "dem_gui_main.py"}" %*\r\n',
        encoding="utf-8")
    desktop = Path.home() / "Desktop" / "DroneDEM.bat"
    try:
        shutil.copy2(launcher, desktop)
    except OSError:
        pass
    return launcher


def install_python_packages(python: Path, requirements: Path, venv: Path) -> None:
    if not python_in_venv(venv).exists():
        run([str(python), "-m", "venv", str(venv)])
    pip = [str(python_in_venv(venv)), "-m", "pip"]
    run(pip + ["install", "--upgrade", "pip"])
    run(pip + ["install", "-r", str(requirements)])
    check = subprocess.run(
        [str(python_in_venv(venv)), "-c",
         "import PySide6, pycolmap, rasterio, rawpy; print('Python packages ready')"],
        check=False)
    if check.returncode != 0:
        raise SystemExit("Python packages did not import. See the messages above.")


def install_developer(skip_openmvs: bool) -> int:
    if not python_in_venv().exists():
        run([sys.executable, "-m", "venv", str(VENV)])
    install_python_packages(Path(sys.executable), HERE / "requirements.txt", VENV)
    if not skip_openmvs:
        install_openmvs(OPENMVS)
    if os.name == "nt":
        (HERE / "DroneDEM.bat").write_text(
            f'@echo off\r\n"{python_in_venv()}" "{HERE / "dem_gui_main.py"}" %*\r\n',
            encoding="utf-8")
        print("Start DroneDEM with DroneDEM.bat")
    else:
        launcher = HERE / "DroneDEM.command"
        launcher.write_text(
            "#!/bin/zsh\n"
            f'cd "{HERE}"\n'
            f'exec "{python_in_venv()}" "{HERE / "dem_gui_main.py"}"\n',
            encoding="utf-8")
        launcher.chmod(0o755)
        print("Start DroneDEM with ./DroneDEM.command")
    print("DroneDEM is installed.")
    return 0


def standalone_prefix() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Applications" / "DroneDEM.app"
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "DroneDEM"
    return Path.home() / ".local" / "share" / "DroneDEM"


def install_standalone(payload: Path, prefix: Path | None, skip_openmvs: bool) -> int:
    prefix = Path(prefix) if prefix else standalone_prefix()
    if sys.platform == "darwin":
        app = prefix if prefix.suffix == ".app" else prefix / "DroneDEM.app"
        resources = app / "Contents" / "Resources"
        app_dir = resources / "app"
        venv = resources / "venv"
        openmvs = resources / "openmvs"
    else:
        app = prefix
        resources = prefix
        app_dir = prefix / "app"
        venv = prefix / "venv"
        openmvs = prefix / "openmvs"

    print(f"Installing DroneDEM into {app}")
    copy_sources(payload, app_dir)
    install_python_packages(Path(sys.executable), app_dir / "requirements.txt", venv)
    if not skip_openmvs:
        install_openmvs(openmvs)
    if sys.platform == "darwin":
        write_macos_app(app, resources)
        print(f"Open {app} to start DroneDEM.")
    elif os.name == "nt":
        launcher = write_windows_launcher(prefix)
        print(f"Start DroneDEM with {launcher}")
    else:
        launcher = prefix / "dronedem"
        launcher.write_text(
            "#!/bin/sh\n"
            f'export DRONEDEM_OPENMVS="{openmvs / "bin"}"\n'
            f'cd "{app_dir}"\n'
            f'exec "{python_in_venv(venv)}" "{app_dir / "dem_gui_main.py"}"\n',
            encoding="utf-8")
        launcher.chmod(0o755)
        print(f"Start DroneDEM with {launcher}")
    print("DroneDEM is installed.")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-openmvs", action="store_true",
                        help="Install Python packages only")
    parser.add_argument("--standalone", action="store_true",
                        help="Install a private copy that does not need conda")
    parser.add_argument("--payload", type=Path, default=HERE,
                        help="Folder with the DroneDEM source files")
    parser.add_argument("--prefix", type=Path,
                        help="Install location for a standalone copy")
    args = parser.parse_args(argv)

    if sys.version_info < (3, 10):
        raise SystemExit("DroneDEM needs Python 3.10 or newer.")

    if args.standalone:
        return install_standalone(args.payload.resolve(), args.prefix, args.skip_openmvs)
    return install_developer(args.skip_openmvs)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build a standalone DroneDEM installer.

macOS:
    python3 packaging/build_installer.py
    open dist/DroneDEM-1.1.0-macOS-arm64.dmg
"""

from __future__ import print_function

import os
import platform
import shutil
import stat
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = ROOT / "dist"
VERSION = "1.1.0"
PAYLOAD_NAMES = (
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
    "camera_detect.py",
    "install.py",
    "requirements.txt",
    "README.md",
    "LICENSE",
    "gui_tabs",
    "gui_dialogs",
    "assets",
)


def codesign_identity():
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


def sign_macos(path):
    identity = codesign_identity()
    command = ["codesign", "--force", "--deep", "--sign", identity, str(path)]
    if identity != "-":
        stamped = subprocess.run(command + ["--timestamp"])
        if stamped.returncode == 0:
            print("Signed", path, "with", identity)
            return identity
    subprocess.check_call(command)
    print("Signed", path, "with", identity)
    return identity


def copy_payload(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name in PAYLOAD_NAMES:
        source = ROOT / name
        target = dest / name
        if not source.exists():
            continue
        if source.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(str(source), str(target),
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
        else:
            shutil.copy2(str(source), str(target))


def build_macos():
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64"
    stage = DIST / ("macos-" + arch)
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    copy_payload(stage / "payload")

    command = stage / "Install DroneDEM.command"
    shutil.copy2(str(HERE / "bootstrap_macos.sh"), str(command))
    command.chmod(command.stat().st_mode | stat.S_IEXEC)

    readme = stage / "Read Me.txt"
    readme.write_text(
        "DroneDEM standalone installer\n\n"
        "Double-click Install DroneDEM.command.\n"
        "The installer downloads a private Python and OpenMVS.\n"
        "You do not need to install Python or conda first.\n\n"
        "When it finishes, open DroneDEM from your Applications folder.\n",
        encoding="utf-8")

    app = stage / "Install DroneDEM.app"
    subprocess.check_call([
        "osacompile", "-o", str(app), str(HERE / "Install_DroneDEM.applescript")
    ])
    icon = ROOT / "assets" / "drone_icon.icns"
    if icon.exists():
        shutil.copy2(str(icon), str(app / "Contents" / "Resources" / "applet.icns"))
    identity = sign_macos(app)

    dmg = DIST / ("DroneDEM-%s-macOS-%s.dmg" % (VERSION, arch))
    if dmg.exists():
        dmg.unlink()
    subprocess.check_call([
        "hdiutil", "create", "-volname", "DroneDEM", "-srcfolder", str(stage),
        "-ov", "-format", "UDZO", str(dmg)
    ])
    sign_macos(dmg)
    print("Built", dmg)
    if identity.startswith("Apple Development:"):
        print("This Mac can open the signed installer. Other Macs still need a "
              "Developer ID certificate and Apple notarization.")
    return dmg


def build_windows():
    stage = DIST / "windows-x64"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    copy_payload(stage / "payload")
    shutil.copy2(str(HERE / "bootstrap_windows.bat"), str(stage / "Install DroneDEM.bat"))
    print("Built", stage)
    return stage


def main():
    DIST.mkdir(exist_ok=True)
    if sys.platform == "darwin":
        build_macos()
    elif os.name == "nt":
        build_windows()
    else:
        raise SystemExit("Build the standalone installer on macOS or Windows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

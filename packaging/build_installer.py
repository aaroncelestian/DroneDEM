#!/usr/bin/env python3
"""Build standalone DroneDEM zip packages.

    python3 packaging/build_installer.py
    open dist/DroneDEM-1.2.0-macOS-arm64.zip
"""

from __future__ import print_function

import os
import platform
import shutil
import stat
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = ROOT / "dist"
sys.path.insert(0, str(ROOT))
from version import VERSION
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


def write_guide(dest, platform_name):
    source = HERE / "install_guide.html"
    text = source.read_text(encoding="utf-8").replace("{{PLATFORM}}", platform_name)
    dest.write_text(text, encoding="utf-8")


def add_to_zip(archive, path, arcname, executable=False):
    info = zipfile.ZipInfo.from_file(path, arcname)
    if path.is_dir():
        archive.writestr(info, "")
        return
    if executable:
        info.external_attr = (0o755 << 16)
    with path.open("rb") as handle:
        archive.writestr(info, handle.read(), compress_type=zipfile.ZIP_DEFLATED)


def zip_stage(stage, zip_path):
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w") as archive:
        for path in sorted(stage.rglob("*")):
            arcname = str(Path(stage.name) / path.relative_to(stage))
            executable = path.suffix in {".command", ".sh"} or path.name == "Install DroneDEM.command"
            add_to_zip(archive, path, arcname, executable=executable and path.is_file())
    print("Built", zip_path)
    return zip_path


def macos_arch():
    machine = platform.machine().lower()
    return "arm64" if machine in ("arm64", "aarch64") else "x86_64"


def build_macos():
    arch = macos_arch()
    folder = "DroneDEM-%s-macOS-%s" % (VERSION, arch)
    stage = DIST / folder
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    copy_payload(stage / "payload")

    command = stage / "Install DroneDEM.command"
    shutil.copy2(str(HERE / "bootstrap_macos.sh"), str(command))
    command.chmod(command.stat().st_mode | stat.S_IEXEC)
    write_guide(stage / "Install.html", "mac")
    (stage / "Read Me.txt").write_text(
        "DroneDEM standalone installer\n\n"
        "Open Install.html for the illustrated steps.\n"
        "Then double-click Install DroneDEM.command.\n"
        "If macOS blocks the file, right-click it and choose Open.\n\n"
        "The installer downloads a private Python and OpenMVS.\n"
        "You do not need to install Python or conda first.\n"
        "Keep the Terminal window open until the install check finishes.\n\n"
        "When it finishes, open DroneDEM from your Applications folder.\n",
        encoding="utf-8")
    return zip_stage(stage, DIST / (folder + ".zip"))


def build_windows():
    folder = "DroneDEM-%s-windows-x64" % VERSION
    stage = DIST / folder
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    copy_payload(stage / "payload")
    shutil.copy2(str(HERE / "bootstrap_windows.bat"), str(stage / "Install DroneDEM.bat"))
    write_guide(stage / "Install.html", "windows")
    (stage / "Read Me.txt").write_text(
        "DroneDEM standalone installer\r\n\r\n"
        "Open Install.html for the illustrated steps.\r\n"
        "Then double-click Install DroneDEM.bat.\r\n"
        "If Windows warns about the file, choose More info, then Run anyway.\r\n\r\n"
        "The installer downloads a private Python and OpenMVS.\r\n"
        "You do not need to install Python or conda first.\r\n"
        "Keep the Command Prompt window open until the install check finishes.\r\n\r\n"
        "When it finishes, start DroneDEM from the Desktop shortcut or from\r\n"
        "%LOCALAPPDATA%\\DroneDEM\\DroneDEM.bat.\r\n",
        encoding="utf-8")
    return zip_stage(stage, DIST / (folder + ".zip"))


def main():
    DIST.mkdir(exist_ok=True)
    built = []
    if sys.platform == "darwin":
        built.append(build_macos())
        built.append(build_windows())
    elif os.name == "nt":
        built.append(build_windows())
    else:
        raise SystemExit("Build the standalone installer on macOS or Windows.")
    print("Packages:")
    for path in built:
        print(" ", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

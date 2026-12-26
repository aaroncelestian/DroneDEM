#!/usr/bin/env python3
"""Install DroneDEM and its reconstruction engines.

Usage:
    python3 install.py
    python3 install.py --skip-openmvs
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
OPENMVS = HERE / ".openmvs"


def python_in_venv() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(command, **kwargs):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.check_call(command, **kwargs)


def find_conda() -> str | None:
    for name in ("conda", "mamba", "micromamba"):
        path = shutil.which(name)
        if path:
            return path
    for candidate in (
        Path.home() / "anaconda3" / "bin" / "conda",
        Path.home() / "miniconda3" / "bin" / "conda",
        Path("/opt/anaconda3/bin/conda"),
        Path("/opt/miniconda3/bin/conda"),
        Path.home() / "AppData" / "Local" / "anaconda3" / "Scripts" / "conda.exe",
    ):
        if candidate.exists():
            return str(candidate)
    return None


def write_launchers():
    if os.name == "nt":
        (HERE / "DroneDEM.bat").write_text(
            f'@echo off\r\n"{python_in_venv()}" "{HERE / "dem_gui_main.py"}" %*\r\n',
            encoding="utf-8")
        return
    launcher = HERE / "DroneDEM.command"
    launcher.write_text(
        "#!/bin/zsh\n"
        f'cd "{HERE}"\n'
        f'exec "{python_in_venv()}" "{HERE / "dem_gui_main.py"}"\n',
        encoding="utf-8")
    launcher.chmod(0o755)


def install_openmvs():
    densify = OPENMVS / "bin" / ("DensifyPointCloud.exe" if os.name == "nt" else "DensifyPointCloud")
    if densify.exists():
        print(f"OpenMVS already installed in {OPENMVS}")
        return
    conda = find_conda()
    if not conda:
        raise SystemExit(
            "OpenMVS needs conda. Install Miniconda from https://docs.conda.io/en/latest/miniconda.html "
            "and run python3 install.py again.")
    run([conda, "create", "-y", "-p", str(OPENMVS), "-c", "conda-forge", "openmvs"])
    if not densify.exists():
        raise SystemExit(f"OpenMVS installed, but {densify} is missing.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-openmvs", action="store_true",
                        help="Install Python packages only")
    args = parser.parse_args(argv)

    if sys.version_info < (3, 10):
        raise SystemExit("DroneDEM needs Python 3.10 or newer.")

    if not python_in_venv().exists():
        run([sys.executable, "-m", "venv", str(VENV)])
    pip = [str(python_in_venv()), "-m", "pip"]
    run(pip + ["install", "--upgrade", "pip"])
    run(pip + ["install", "-r", str(HERE / "requirements.txt")])
    if not args.skip_openmvs:
        install_openmvs()
    write_launchers()

    check = subprocess.run(
        [str(python_in_venv()), "-c",
         "import PySide6, pycolmap, rasterio, rawpy; print('Python packages ready')"],
        check=False)
    if check.returncode != 0:
        raise SystemExit("Python packages did not import. See the messages above.")
    print("\nDroneDEM is installed.")
    if os.name == "nt":
        print("Start it with DroneDEM.bat")
    else:
        print("Start it with ./DroneDEM.command")
        print("or: .venv/bin/python dem_gui_main.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

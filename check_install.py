#!/usr/bin/env python3
"""Check that DroneDEM and its reconstruction engines are installed.

    python3 check_install.py
    python3 check_install.py --prefix ~/Applications/DroneDEM.app --open
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
# pandas and pycolmap each load gflags, so they cannot share one process.
PACKAGE_GROUPS = (
    ("PySide6", "rasterio", "rawpy", "numpy", "pandas"),
    ("pycolmap",),
)


def python_in_venv(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def openmvs_name(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" else name


def standalone_default() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Applications" / "DroneDEM.app"
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "DroneDEM"
    return Path.home() / ".local" / "share" / "DroneDEM"


def locate_install(prefix: Path | None) -> dict:
    """Find a standalone install first, then a developer checkout."""
    candidates = []
    if prefix is not None:
        candidates.append(Path(prefix).expanduser())
    candidates.append(standalone_default())
    candidates.append(HERE)

    for root in candidates:
        if sys.platform == "darwin" and (root / "Contents" / "Resources" / "app").is_dir():
            resources = root / "Contents" / "Resources"
            return {
                "kind": "standalone",
                "root": root,
                "app": resources / "app",
                "python": python_in_venv(resources / "venv"),
                "openmvs": resources / "openmvs" / "bin",
                "launcher": root / "Contents" / "MacOS" / "DroneDEM",
            }
        if (root / "app" / "dem_gui_main.py").is_file() and (root / "venv").exists():
            return {
                "kind": "standalone",
                "root": root,
                "app": root / "app",
                "python": python_in_venv(root / "venv"),
                "openmvs": root / "openmvs" / "bin",
                "launcher": root / ("DroneDEM.bat" if os.name == "nt" else "dronedem"),
            }
        if (root / "dem_gui_main.py").is_file() and (root / ".venv").exists():
            launcher = root / ("DroneDEM.bat" if os.name == "nt" else "DroneDEM.command")
            return {
                "kind": "developer",
                "root": root,
                "app": root,
                "python": python_in_venv(root / ".venv"),
                "openmvs": root / ".openmvs" / "bin",
                "launcher": launcher,
            }
    root = Path(prefix).expanduser() if prefix is not None else standalone_default()
    return {
        "kind": "missing",
        "root": root,
        "app": root,
        "python": root / "missing-python",
        "openmvs": root / "missing-openmvs",
        "launcher": root / "missing-launcher",
    }


def add(results, name, ok, detail):
    results.append({"name": name, "ok": bool(ok), "detail": detail})


def check_packages(python: Path) -> tuple[bool, str]:
    if not python.exists():
        return False, f"Python was not found at {python}"
    for group in PACKAGE_GROUPS:
        command = [str(python), "-c",
                   "import " + ", ".join(group) + "; print('ok')"]
        ran = subprocess.run(command, capture_output=True, text=True)
        if ran.returncode != 0:
            message = (ran.stderr or ran.stdout or "Package import failed.").strip().splitlines()
            failed = ", ".join(group)
            detail = message[-1] if message else "Package import failed."
            return False, f"{failed}: {detail}"
    return True, "PySide6, pycolmap, rasterio, pandas and the other packages imported."


def run_checks(install: dict) -> list[dict]:
    results = []
    add(results, "Install folder", install["root"].exists(), str(install["root"]))
    main = install["app"] / "dem_gui_main.py"
    add(results, "Program files", main.is_file(), str(main))
    add(results, "Private Python", install["python"].exists(), str(install["python"]))
    ok, detail = check_packages(install["python"])
    add(results, "Python packages", ok, detail)
    densify = install["openmvs"] / openmvs_name("DensifyPointCloud")
    interface = install["openmvs"] / openmvs_name("InterfaceCOLMAP")
    add(results, "OpenMVS", densify.exists() and interface.exists(),
        str(install["openmvs"]))
    add(results, "Launcher", install["launcher"].exists(), str(install["launcher"]))
    return results


def report_path(install: dict) -> Path:
    if install["kind"] == "standalone" and sys.platform == "darwin":
        return install["root"] / "Contents" / "Resources" / "install_report.html"
    return install["root"] / "install_report.html"


def write_report(install: dict, results: list[dict], path: Path) -> Path:
    passed = all(item["ok"] for item in results)
    rows = []
    for item in results:
        mark = "Pass" if item["ok"] else "Fail"
        color = "#1f7a4d" if item["ok"] else "#a33b32"
        rows.append(
            "<tr>"
            f"<td>{item['name']}</td>"
            f"<td style='color:{color};font-weight:700'>{mark}</td>"
            f"<td>{item['detail']}</td>"
            "</tr>"
        )
    summary = ("DroneDEM is installed and ready to open."
               if passed else
               "One or more checks failed. Run the installer again, then repeat this check.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>DroneDEM install check</title>
  <style>
    body {{ font-family: Georgia, "Times New Roman", serif; background: #f4efe6; color: #243028; margin: 0; }}
    main {{ max-width: 820px; margin: 40px auto; background: #fffdf8; padding: 32px 36px; border: 1px solid #d7cbb8; }}
    h1 {{ margin-top: 0; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ text-align: left; padding: 10px 8px; border-bottom: 1px solid #e4d8c6; vertical-align: top; }}
    .ok {{ color: #1f7a4d; }}
    .bad {{ color: #a33b32; }}
  </style>
</head>
<body>
  <main>
    <h1>DroneDEM install check</h1>
    <p class="{'ok' if passed else 'bad'}"><strong>{summary}</strong></p>
    <p>Install type: {install['kind']}<br>Location: {install['root']}</p>
    <table>
      <thead><tr><th>Check</th><th>Result</th><th>Detail</th></tr></thead>
      <tbody>
        {''.join(rows)}
      </tbody>
    </table>
  </main>
</body>
</html>
""",
        encoding="utf-8")
    return path


def print_results(results: list[dict]) -> None:
    print("DroneDEM install check")
    for item in results:
        mark = "PASS" if item["ok"] else "FAIL"
        print(f"  [{mark}] {item['name']}: {item['detail']}")
    if all(item["ok"] for item in results):
        print("All checks passed.")
    else:
        print("One or more checks failed.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, help="Install location to check")
    parser.add_argument("--open", action="store_true", help="Open the HTML report")
    parser.add_argument("--report", type=Path, help="Where to write the HTML report")
    args = parser.parse_args(argv)

    install = locate_install(args.prefix)
    results = run_checks(install)
    print_results(results)
    path = write_report(install, results, args.report or report_path(install))
    print(f"Report: {path}")
    if args.open:
        webbrowser.open(path.resolve().as_uri())
    return 0 if all(item["ok"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

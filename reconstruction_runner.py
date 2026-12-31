#!/usr/bin/env python3
"""
Survey photos -> camera positions (COLMAP) -> point cloud (OpenMVS) -> DSM, DTM, orthomosaic.

Typical use:
    python reconstruction_runner.py prepare pilot
    python reconstruction_runner.py run pilot
    python reconstruction_runner.py check pilot
    python reconstruction_runner.py products pilot
    python reconstruction_runner.py export full --out ~/Desktop/full_maps
    python reconstruction_runner.py lidar full --file usgs_dem.tif
    python reconstruction_runner.py flythrough full
    python reconstruction_runner.py clean full

Presets: pilot (94-photo test block), flight_offset (flights 1 and 4), full.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd

from photo_files import RAW_SUFFIXES, unique_names
from reference_terrain import TerrainError, fetch_terrain as download_terrain
from reference_terrain import sample_height

HERE = Path(__file__).resolve().parent
RUNS_DIR = Path.home() / "DroneDEM_runs"
DEFAULT_METADATA = HERE / "image_metadata_with_xmp_corrected.csv"


def app_support_dir() -> Path:
    """Writable folder for saved cameras and other user settings."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "DroneDEM"
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", Path.home())) / "DroneDEM"
    return Path.home() / ".dronedem"


def openmvs_tool_name(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" else name


def find_openmvs_bin() -> Path:
    """Locate the OpenMVS programs from the install layout or PATH."""
    candidates = []
    env = os.environ.get("DRONEDEM_OPENMVS")
    if env:
        candidates.append(Path(env))
    candidates.extend([
        HERE / ".openmvs" / "bin",
        HERE / "openmvs" / "bin",
        HERE.parent / "openmvs" / "bin",
        HERE.parent / ".openmvs" / "bin",
        app_support_dir() / "openmvs" / "bin",
    ])
    which = shutil.which(openmvs_tool_name("DensifyPointCloud"))
    if which:
        candidates.append(Path(which).parent)
    for folder in candidates:
        if (folder / openmvs_tool_name("DensifyPointCloud")).exists():
            return folder
    return HERE / ".openmvs" / "bin"


OPENMVS_BIN = find_openmvs_bin()

DEFAULT_OPTIONS = {"quality": "high", "dem_cm": 10, "ortho_cm": 5}
# How many times OpenMVS halves the photos before matching them densely
QUALITY_LEVELS = {"low": 3, "medium": 2, "high": 1, "ultra": 0}
# Suggested map cells follow the matching scale of each point-cloud kind.
QUALITY_INFO = {
    "low": {
        "label": "Low: images reduced 8×",
        "detail": "Fast overview cloud. OpenMVS scales the images down three times before matching.",
        "dem_cm": 40,
        "ortho_cm": 20,
    },
    "medium": {
        "label": "Medium: images reduced 4×",
        "detail": "OpenMVS scales the images down twice before matching.",
        "dem_cm": 20,
        "ortho_cm": 10,
    },
    "high": {
        "label": "High: images reduced 2×",
        "detail": "Default cloud. OpenMVS matches the images at half resolution.",
        "dem_cm": 10,
        "ortho_cm": 5,
    },
    "ultra": {
        "label": "Ultra: full image resolution",
        "detail": "Finest cloud. OpenMVS matches the images at full resolution.",
        "dem_cm": 3,
        "ortho_cm": 3,
    },
}


def quality_label(quality: str) -> str:
    """Human-readable name for a point-cloud kind."""
    return QUALITY_INFO.get(quality, {}).get("label", quality)


def suggested_resolution(quality: str) -> dict:
    """DEM and orthomosaic cell sizes that suit a point-cloud kind."""
    info = QUALITY_INFO.get(quality, QUALITY_INFO[DEFAULT_OPTIONS["quality"]])
    return {"dem_cm": info["dem_cm"], "ortho_cm": info["ortho_cm"]}

# Lens of the DJI FC8482 (Mini 4 Pro) at 4032 x 2268: fx, fy, cx, cy, k1, k2, p1, p2.
# Focal length follows from the published 82.1 degree field of view and puts the ground at
# the USGS height. k2 minimises the pixel error; k1 is the value that leaves no dome against
# USGS terrain in the pilot block. The photos cannot settle these by themselves.
KNOWN_LENSES = {("FC8482", 4032, 2268): [2894.0, 2894.0, 2016.0, 1134.0, 0.0936, -0.095, 0.0, 0.0]}
USER_CAMERAS = app_support_dir() / "user_cameras.json"
LEGACY_USER_CAMERAS = HERE / "user_cameras.json"
CAMERA_PRESETS = {
    "Estimate from images": {"mode": "estimate"},
    "DJI Mini 4 Pro": {
        "mode": "fixed", "sensor_width_mm": 9.7, "focal_length_mm": 6.72,
        "k1": 0.0936, "k2": -0.095, "p1": 0.0, "p2": 0.0,
        "image_width": 4032, "image_height": 2268,
        "lens": KNOWN_LENSES[("FC8482", 4032, 2268)],
    },
}

USGS_URL = ("https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/"
            "ImageServer/exportImage")

Log = Callable[[str], None]


class ReconstructionError(RuntimeError):
    """A problem the user needs to know about; the message says what to do."""


@dataclass
class Selection:
    """Which photos to use. Distances are meters in the CSV's UTM zone."""
    center: Optional[tuple] = None
    half_size: float = 155.0
    flights: Optional[tuple] = None
    min_height: float = 5.0
    nadir_tolerance: float = 10.0
    nadir_only: bool = True


PRESETS = {
    "pilot": Selection(center=(434385.1, 5175832.3)),
    "flight_offset": Selection(center=(434304.2, 5175218.7), flights=(1, 4)),
    "full": Selection(),
}

# Maps the GUI can show after a run. Missing files are skipped.
PRODUCT_MAPS = (
    ("Surface hillshade", "products/dsm_filled_hillshade.png"),
    ("Bare-ground hillshade", "products/dtm_filled_hillshade.png"),
    ("Surface picture", "products/dsm_filled_picture.png"),
    ("Bare-ground picture", "products/dtm_filled_picture.png"),
    ("Ortho", "products/orthomosaic.png"),
    ("Cleaned ortho", "products/orthomosaic_clean.png"),
    ("Coverage", "products/coverage.png"),
    ("Lidar hillshade", "products/lidar_hillshade.png"),
    ("DTM minus reference terrain", "products/dtm_minus_terrain.png"),
    ("Image placement", "products/photo_placement.png"),
    ("Relief overview", "products/fullres/channel_relief_overview.png"),
    ("Bare-ground relief", "products/bare_ground/channel_relief_overview.png"),
    ("Topographic map", "products/topo_map.png"),
    ("Elevation profiles", "products/topo_transects.png"),
    ("Feature map", "products/dem_pits_latlong.png"),
    ("Feature close-up", "products/dem_pits_closeup.png"),
)


def survey_selection(survey: pd.DataFrame, mode: str = "all", half_size: float = 155.0) -> Selection:
    """Photo selection for a new survey. 'test' keeps a block around the survey centre."""
    if mode == "all":
        return Selection()
    if mode != "test":
        raise ReconstructionError(f"Unknown image selection: {mode}")
    photos = select_photos(survey, Selection())
    if photos.empty:
        raise ReconstructionError("No usable nadir images were found in this survey.")
    return Selection(center=(float(photos["utm_x"].median()), float(photos["utm_y"].median())),
                     half_size=float(half_size))


def product_maps(project: Path) -> list:
    """Existing preview maps in a run folder, as (label, path) pairs."""
    project = Path(project)
    found = []
    for label, relative in PRODUCT_MAPS:
        path = project / relative
        if path.exists():
            found.append((label, path))
    overview = project / "products" / "detail_regions.png"
    if overview.exists():
        found.append(("High-resolution areas", overview))
    for path in sorted((project / "products").glob("detail_*_hillshade.png")):
        name = path.name[len("detail_"):-len("_hillshade.png")]
        found.append((f"{name} high-resolution surface", path))
    for path in sorted((project / "products").glob("detail_*_orthomosaic.png")):
        name = path.name[len("detail_"):-len("_orthomosaic.png")]
        found.append((f"{name} high-resolution ortho", path))
    if not any(label == "Surface hillshade" for label, _ in found):
        fallback = project / "products" / "dsm_hillshade.png"
        if fallback.exists():
            found.insert(0, ("Surface hillshade", fallback))
    if not any(label == "DTM minus reference terrain" for label, _ in found):
        fallback = project / "products" / "dtm_minus_usgs.png"
        if fallback.exists():
            found.append(("DTM minus reference terrain", fallback))
    return found


PRODUCT_TABLES = (
    ("Prepared images", "cameras_in.json"),
    ("Build steps", "steps.json"),
    ("Check results", "check.json"),
    ("Elevation profiles", "products/topo_transects.csv"),
    ("Features", "products/pits_latlong.csv"),
    ("Run log", "log.txt"),
)


PRODUCT_VIDEOS = (
    ("Ortho fly-through", "products/flythrough_orthomosaic.mp4"),
    ("DEM fly-through", "products/flythrough_dem.mp4"),
)


def product_videos(project: Path) -> list:
    """Existing fly-through videos in a run folder, as (label, path) pairs."""
    project = Path(project)
    return [(label, project / relative) for label, relative in PRODUCT_VIDEOS
            if (project / relative).exists()]


def product_tables(project: Path) -> list:
    """Existing tables and logs in a run folder, as (label, path) pairs."""
    project = Path(project)
    found = []
    for label, relative in PRODUCT_TABLES:
        path = project / relative
        if path.exists():
            found.append((label, path))
    for path in sorted((project / "results" / "detail").glob("*/check.json")):
        found.append((f"{path.parent.name} high-resolution check", path))
    return found


def check_summary(result: dict) -> str:
    """Short plain-language report of the numeric checks."""
    lines = [
        f"{'Passed' if result['passes_numeric_checks'] else 'Did not pass'} the numeric checks.",
        f"Placed {result['placed_in_largest_model']} of {result['photos']} images "
        f"({result['placed_fraction']:.1%}), error {result['reprojection_error_px']} px.",
        f"Horizontal residual median: {result['horizontal_residual_median_m']} m.",
    ]
    lines.extend(_camera_summary(result))
    dsm = result.get("dsm")
    if dsm:
        lines.append(f"DSM {dsm['resolution_m']} m cells, "
                     f"{dsm['elevation_p1_m']} to {dsm['elevation_p99_m']} m, "
                     f"interior holes {dsm['interior_hole_fraction']:.1%}.")
    lines.extend(_terrain_summary(result.get("against_usgs")))
    for detail in (result.get("detail") or {}).values():
        lines.append("")
        lines.append(detail_summary(detail))
    lines.append("Look over the maps for steps, holes and seams.")
    return "\n".join(lines)


def _camera_summary(result: dict) -> list:
    lines = []
    rmse = result.get("camera_rmse_m")
    if rmse:
        lines.append(f"Camera position RMSE: X {rmse['x']} m, Y {rmse['y']} m, Z {rmse['z']} m.")
    ranges = result.get("camera_rmse_range_m")
    if ranges:
        lines.append("Best to worst flight: " + ", ".join(
            f"{axis.upper()} {r['best']['rmse_m']} to {r['worst']['rmse_m']} m"
            for axis, r in ranges.items()) + ".")
    distances = result.get("distance_error_m")
    if distances:
        lines.append("Distance error RMSE: " + ", ".join(
            f"{d['from_m']}{'-' + str(d['to_m']) if d['to_m'] else '+'} m {d['rmse_m']} m"
            for d in distances) + ".")
    return lines


def _terrain_summary(terrain: Optional[dict]) -> list:
    if not terrain:
        return []
    terrain_rmse = f"RMSE {terrain['rmse_m']} m, " if "rmse_m" in terrain else ""
    lines = [f"Against reference terrain: median {terrain['median_m']} m, "
             f"spread {terrain['spread_m']} m, {terrain_rmse}"
             f"bend and tilt {terrain['bend_and_tilt_m']} m."]
    tiles = terrain.get("tile_rmse_m")
    if tiles:
        lines.append(f"{tiles['tile_size_m']} m tiles: best RMSE {tiles['best']['rmse_m']} m, "
                     f"worst {tiles['worst']['rmse_m']} m, "
                     f"middle 80% {tiles['p10_m']} to {tiles['p90_m']} m.")
    heights = terrain.get("height_difference_error_m")
    if heights:
        lines.append("Height difference error RMSE: " + ", ".join(
            f"{h['separation_m']} m apart {h['rmse_m']} m" for h in heights) + ".")
    return lines


def detail_summary(detail: dict) -> str:
    """Plain-language report of the errors for one high-resolution area."""
    lines = [f"High-resolution area {detail['name']}: {detail['resolution_m']} m cells, "
             f"seen by {detail['photos']} images."]
    lines.extend(_camera_summary(detail))
    lines.extend(_terrain_summary(detail.get("against_usgs")))
    scatter = detail.get("local_scatter")
    if scatter:
        lines.append(f"Local DSM scatter: {scatter['spread_m'] * 100:.1f} cm "
                     f"over {scatter['window_m']} m.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Photo selection and project setup
# --------------------------------------------------------------------------

def lens_from_camera(camera: dict, width: int, height: int) -> Optional[list]:
    """Turn user camera settings into COLMAP OPENCV parameters."""
    if not camera or camera.get("mode") == "estimate":
        return None
    if camera.get("lens") and camera.get("image_width") == width and camera.get("image_height") == height:
        return list(camera["lens"])
    focal_mm = float(camera["focal_length_mm"])
    sensor_width = float(camera["sensor_width_mm"])
    if focal_mm <= 0 or sensor_width <= 0:
        raise ReconstructionError("Camera focal length and sensor width must be greater than zero.")
    fx = focal_mm / sensor_width * width
    cx = width / 2 + float(camera.get("cx_offset", 0.0))
    cy = height / 2 + float(camera.get("cy_offset", 0.0))
    return [fx, fx, cx, cy, float(camera.get("k1", 0.0)), float(camera.get("k2", 0.0)),
            float(camera.get("p1", 0.0)), float(camera.get("p2", 0.0))]


def _user_camera_file() -> Path:
    if USER_CAMERAS.exists():
        return USER_CAMERAS
    if LEGACY_USER_CAMERAS.exists():
        return LEGACY_USER_CAMERAS
    return USER_CAMERAS


def load_user_cameras() -> dict:
    cameras = dict(CAMERA_PRESETS)
    path = _user_camera_file()
    if path.exists():
        cameras.update(json.loads(path.read_text()))
    return cameras


def save_user_camera(name: str, camera: dict) -> None:
    name = name.strip()
    if not name or name in CAMERA_PRESETS:
        raise ReconstructionError("Choose a new name for this camera.")
    cameras = {}
    path = _user_camera_file()
    if path.exists():
        cameras = json.loads(path.read_text())
    cameras[name] = camera
    USER_CAMERAS.parent.mkdir(parents=True, exist_ok=True)
    USER_CAMERAS.write_text(json.dumps(cameras, indent=1))


def survey_crs(latitude: float, longitude: float) -> str:
    """Projected CRS for a survey anywhere on Earth."""
    if latitude >= 84:
        return "EPSG:3413"
    if latitude <= -80:
        return "EPSG:3031"
    zone = int((longitude + 180) // 6) + 1
    zone = min(max(zone, 1), 60)
    return f"EPSG:{(32600 if latitude >= 0 else 32700) + zone}"


def _project_xy(latitude, longitude, crs: str):
    from pyproj import Transformer

    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = transformer.transform(np.asarray(longitude, float), np.asarray(latitude, float))
    return np.asarray(x, float), np.asarray(y, float)


def load_metadata(csv_path) -> pd.DataFrame:
    """Read the metadata CSV and number the flights (a gap over 30 s starts a new one)."""
    df = pd.read_csv(csv_path)
    needed = ["filename", "filepath", "latitude", "longitude"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ReconstructionError(f"{csv_path} is missing columns: {', '.join(missing)}. "
                       "Extract the metadata again.")
    if "datetime" in df.columns:
        times = pd.to_datetime(df["datetime"], format="%Y:%m:%d %H:%M:%S", errors="coerce")
        if times.isna().all():
            times = pd.to_datetime(df["datetime"], errors="coerce")
    elif "date_time" in df.columns:
        times = pd.to_datetime(df["date_time"], errors="coerce")
    else:
        times = pd.Series(pd.NaT, index=df.index)
    if times.isna().all():
        times = pd.Series(pd.date_range("2000-01-01", periods=len(df), freq="s"), index=df.index)
    df = df.assign(time=times).sort_values("time", kind="stable").reset_index(drop=True)
    df["flight"] = (df["time"].diff().dt.total_seconds().fillna(0) > 30).cumsum() + 1
    if "altitude" not in df.columns:
        df["altitude"] = np.nan
    if "relative_altitude" not in df.columns or df["relative_altitude"].isna().all():
        if "altitude_agl" in df.columns and df["altitude_agl"].notna().any():
            df["relative_altitude"] = df["altitude_agl"]
        elif df["altitude"].notna().any():
            df["relative_altitude"] = df["altitude"] - df["altitude"].min()
        else:
            df["relative_altitude"] = np.nan
    if "gimbal_pitch_degree" not in df.columns:
        df["gimbal_pitch_degree"] = np.nan
    located = df["latitude"].notna() & df["longitude"].notna()
    if located.any():
        crs = survey_crs(float(df.loc[located, "latitude"].median()),
                         float(df.loc[located, "longitude"].median()))
        x, y = _project_xy(df["latitude"], df["longitude"], crs)
        df["utm_x"], df["utm_y"] = x, y
        df["crs"] = crs
    return df


def select_photos(df: pd.DataFrame, sel: Selection) -> pd.DataFrame:
    keep = df[["latitude", "longitude"]].notna().all(axis=1)
    pitch = df["gimbal_pitch_degree"]
    if sel.nadir_only and pitch.notna().any():
        keep &= pitch.isna() | ((pitch + 90).abs() < sel.nadir_tolerance)
    height = df["relative_altitude"]
    if sel.min_height > 0 and height.notna().any():
        keep &= height.isna() | (height > sel.min_height)
    if sel.center is not None:
        keep &= (df["utm_x"] - sel.center[0]).abs() < sel.half_size
        keep &= (df["utm_y"] - sel.center[1]).abs() < sel.half_size
    if sel.flights is not None:
        keep &= df["flight"].isin(sel.flights)
    return df[keep].copy()


def develop_photo(src: Path, dst: Path) -> None:
    """Develop a RAW photo to a full-size JPG, keeping the EXIF, GPS and XMP data.

    COLMAP and OpenMVS need ordinary image files.
    """
    import rawpy
    from PIL import Image

    data = src.read_bytes()
    start, end = data.find(b"<x:xmpmeta"), data.find(b"</x:xmpmeta>")
    xmp = data[start:end + len(b"</x:xmpmeta>")] if start != -1 and end != -1 else None

    with rawpy.imread(str(src)) as raw:
        rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=False, output_bps=8)
    height, width = rgb.shape[:2]

    with Image.open(src) as thumbnail:
        source = thumbnail.getexif()
        exif = Image.Exif()
        for tag in (0x010F, 0x0110, 0x0131, 0x0132):  # make, model, software, date
            if tag in source:
                exif[tag] = source[tag]
        exif[0x0112] = 1  # pixels are already upright
        details = exif.get_ifd(0x8769)
        for tag, value in source.get_ifd(0x8769).items():
            if tag != 0x927C:  # maker note offsets do not survive a copy
                details[tag] = value
        details[0xA002], details[0xA003] = width, height
        exif.get_ifd(0x8825).update(source.get_ifd(0x8825))

    partial = dst.with_suffix(".part")
    extra = {"xmp": xmp} if xmp else {}
    Image.fromarray(rgb).save(partial, format="JPEG", quality=95, subsampling=0,
                              exif=exif, **extra)
    partial.replace(dst)


def fetch_terrain(bounds, crs: str, path: Path, pixel: float = 1.0) -> Path:
    """Download reference elevation for this survey, in the survey CRS."""
    try:
        return download_terrain(bounds, crs, path, pixel)
    except (OSError, TerrainError) as error:
        raise ReconstructionError(f"No reference elevation for this area ({error}).") from error


def sample_raster(path: Path, x, y) -> np.ndarray:
    """Bilinear heights at map coordinates; NaN outside the raster or where it is empty."""
    return sample_height(path, x, y)


def launch_elevation(survey: pd.DataFrame, crs: str, folder: Path) -> float:
    """Ground height under the lowest photo, which is taken just after takeoff."""
    height_col = "relative_altitude" if survey["relative_altitude"].notna().any() else "altitude"
    lowest = survey.loc[survey[height_col].idxmin()] if survey[height_col].notna().any() else survey.iloc[0]
    x, y = lowest["utm_x"], lowest["utm_y"]
    path = fetch_terrain((x - 20, y - 20, x + 20, y + 20), crs, folder / "launch_terrain.tif")
    height = float(sample_raster(path, [x], [y])[0])
    if not np.isfinite(height):
        raise ReconstructionError("No reference elevation at the launch point.")
    return height


def write_gps(path: Path, latitude: float, longitude: float, altitude: float) -> None:
    """Put GPS into a prepared JPG so COLMAP can attach a position prior."""
    from PIL import Image

    def dms(value):
        value = abs(float(value))
        degrees = int(value)
        minutes = int((value - degrees) * 60)
        seconds = (value - degrees - minutes / 60) * 3600
        return (degrees, minutes, seconds)

    image = Image.open(path)
    try:
        gps = image.getexif().get_ifd(0x8825)
        if 2 in gps and 4 in gps:
            return
        exif = image.getexif()
        gps = exif.get_ifd(0x8825)
        gps[1] = "N" if latitude >= 0 else "S"
        gps[2] = dms(latitude)
        gps[3] = "E" if longitude >= 0 else "W"
        gps[4] = dms(longitude)
        if np.isfinite(altitude):
            gps[5] = 0 if altitude >= 0 else 1
            gps[6] = abs(float(altitude))
        exif[0x8825] = gps
        partial = path.with_suffix(".gps.jpg")
        image.save(partial, format="JPEG", exif=exif, quality=95, subsampling=0)
    finally:
        image.close()
    partial.replace(path)


def prepare_project(photos: pd.DataFrame, project: Path, survey: Optional[pd.DataFrame] = None,
                    log: Log = print, should_stop: Callable[[], bool] = lambda: False,
                    progress: Callable[[int, int], None] = lambda done, total: None,
                    camera: Optional[dict] = None) -> Path:
    """Develop the photos into <project>/images and write <project>/cameras_in.json.

    Camera heights come from the drone's height above takeoff plus the reference ground
    height at the launch point. If that is missing, GPS altitude is used.
    """
    if photos.empty:
        raise ReconstructionError("No images match this selection.")
    missing = [p for p in photos["filepath"] if not Path(p).is_file()]
    if missing:
        raise ReconstructionError(f"{len(missing)} selected images are missing, e.g. {missing[0]}")

    project = Path(project)
    images = project / "images"
    images.mkdir(parents=True, exist_ok=True)
    names = unique_names(photos["filepath"])
    jobs = list(zip(map(Path, photos["filepath"]), names))
    wanted = {name for _, name in jobs}
    for stale in images.iterdir():
        if stale.name not in wanted:
            stale.unlink()

    def work(job):
        src, name = job
        dst = images / name
        if should_stop() or (dst.exists() and dst.stat().st_size > 0):
            return
        if src.suffix.lower() in RAW_SUFFIXES:
            develop_photo(src, dst)
        elif src.suffix.lower() in {".jpg", ".jpeg"}:
            partial = dst.with_suffix(".part")
            shutil.copy2(src, partial)
            partial.replace(dst)
        else:
            from PIL import Image
            partial = dst.with_suffix(".part")
            with Image.open(src) as image:
                image.convert("RGB").save(partial, format="JPEG", quality=95, subsampling=0)
            partial.replace(dst)

    log(f"Preparing {len(jobs)} images in {images}")
    with ThreadPoolExecutor(max_workers=6) as pool:
        for done, _ in enumerate(pool.map(work, jobs), 1):
            progress(done, len(jobs))
            if done % 100 == 0:
                log(f"  {done}/{len(jobs)} images ready")
    if should_stop():
        raise ReconstructionError("Stopped while preparing images.")

    crs = survey_crs(float(photos["latitude"].median()), float(photos["longitude"].median()))
    x, y = _project_xy(photos["latitude"], photos["longitude"], crs)
    photos = photos.assign(utm_x=x, utm_y=y)
    try:
        base = launch_elevation(photos if survey is None else survey, crs, project)
        if photos["relative_altitude"].notna().any():
            heights = base + photos["relative_altitude"].fillna(photos["relative_altitude"].median())
            source = f"height above takeoff + reference launch elevation {base:.1f} m"
        else:
            heights = photos["altitude"]
            source = "GPS altitude"
        sigma = [2.0, 2.0, 2.0]
    except (OSError, ReconstructionError) as error:
        heights = photos["altitude"] if photos["altitude"].notna().any() else photos["relative_altitude"]
        sigma = [2.0, 2.0, 5.0]
        source = "GPS altitude"
        log(f"WARNING: no reference launch elevation ({error}). Using GPS altitude instead.")
    if pd.isna(heights).any():
        raise ReconstructionError("Some selected images have no height. Extract the metadata again.")
    log(f"Camera heights: {source}")

    for name, lat, lon, alt in zip(names, photos["latitude"], photos["longitude"], heights):
        write_gps(images / name, float(lat), float(lon), float(alt) if pd.notna(alt) else float("nan"))

    from PIL import Image
    with Image.open(images / jobs[0][1]) as first:
        size, model = first.size, str(first.getexif().get(0x0110, "")).strip("\0 ")
    lens = lens_from_camera(camera, *size) if camera else None
    if lens is None:
        lens = KNOWN_LENSES.get((model, *size))
    if camera and camera.get("mode") == "estimate":
        lens = None
        log("Camera settings: estimate focal length and distortion from the images.")
    elif lens is None:
        log(f"WARNING: no calibrated lens for {model} at {size[0]} x {size[1]}. "
            "COLMAP will estimate the camera; the surface may be domed.")
    else:
        source_name = (camera or {}).get("name", model)
        log(f"Camera settings: {source_name}, fx={lens[0]:.1f} px, k1={lens[4]:.4f}, k2={lens[5]:.4f}")
    hold_camera = bool(camera and camera.get("mode") == "fixed" and lens is not None)

    offset = [float(np.floor(v)) for v in (photos["utm_x"].mean(), photos["utm_y"].mean(),
                                           heights.mean())]
    terrain = "reference_terrain.tif"
    try:
        x, y = photos["utm_x"], photos["utm_y"]
        fetch_terrain((x.min() - 150, y.min() - 150, x.max() + 150, y.max() + 150), crs,
                      project / terrain)
        # Keep the old filename so earlier map scripts still find the reference.
        shutil.copy2(project / terrain, project / "usgs_terrain.tif")
        results = project / "results"
        results.mkdir(exist_ok=True)
        shutil.copy2(project / terrain, results / "reference_terrain.tif")
        shutil.copy2(project / terrain, results / "usgs_terrain.tif")
    except (OSError, ReconstructionError) as error:
        terrain = None
        log(f"WARNING: no reference terrain ({error}). Broad tilts and bends will not be corrected.")
    models = photos["camera_model"].nunique(dropna=True) if "camera_model" in photos.columns else 1
    record = {"offset": offset, "crs": crs, "lens": lens, "terrain": terrain, "height_source": source,
              "refine_camera": not hold_camera if camera else lens is None,
              "camera_mode": "auto" if models > 1 else "single",
              "feature_image_size": 3200, "max_features": 8192,
              "match_distance": 120, "match_neighbors": 40,
              "photos": [{"name": name, "flight": int(row.flight), "sigma": sigma,
                          "position": [row.utm_x - offset[0], row.utm_y - offset[1],
                                       float(z) - offset[2]]}
                         for (_, name), row, z in zip(jobs, photos.itertuples(), heights)]}
    (project / "cameras_in.json").write_text(json.dumps(record, indent=1))
    return project


# --------------------------------------------------------------------------
# Running COLMAP and OpenMVS
# --------------------------------------------------------------------------

def engine_status() -> dict:
    """Check that COLMAP and OpenMVS are installed, or raise ReconstructionError."""
    from importlib.util import find_spec

    if find_spec("pycolmap") is None:
        raise ReconstructionError("COLMAP is not installed in this Python. Run: "
                                  "pip install -r requirements.txt")
    openmvs = find_openmvs_bin()
    for tool in ("InterfaceCOLMAP", "DensifyPointCloud"):
        path = openmvs / openmvs_tool_name(tool)
        if not path.exists():
            raise ReconstructionError(f"OpenMVS is not installed ({path} is "
                                      "missing). See Installation in README.md.")
    return {"openmvs": str(openmvs), "cpus": os.cpu_count()}


def _stream(command, log_path: Path, on_line, should_stop) -> None:
    """Run a command, append its output to the log, and stop it if asked."""
    tail = deque(maxlen=20)
    process = subprocess.Popen([str(c) for c in command], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
    finished = threading.Event()

    def watch():
        while not finished.wait(1):
            if should_stop():
                process.kill()
                return

    threading.Thread(target=watch, daemon=True).start()
    with open(log_path, "a") as log_file:
        log_file.write("$ " + " ".join(map(str, command)) + "\n")
        for line in process.stdout:
            line = line.rstrip()
            if not line:
                continue
            log_file.write(line + "\n")
            log_file.flush()
            tail.append(line)
            on_line(line)
        code = process.wait()
    finished.set()
    if should_stop():
        raise ReconstructionError("Stopped. Run it again to continue from the last finished step.")
    if code != 0:
        raise ReconstructionError(f"{Path(str(command[0])).name} failed with exit code {code}. "
                                  f"Full log: {log_path}\nLast lines:\n" + "\n".join(tail))


def run_reconstruction(project: Path, options: Optional[dict] = None, log: Log = print,
                       progress: Callable[[int, str], None] = lambda value, stage: None,
                       should_stop: Callable[[], bool] = lambda: False,
                       on_step: Optional[Callable[[str], None]] = None) -> dict:
    """Run every step that is not already up to date. Returns minutes spent per step."""
    import surface_products

    engine_status()
    project = Path(project).resolve()
    source = project / "cameras_in.json"
    if not source.exists():
        raise ReconstructionError(f"{project} has not been prepared yet.")
    options = {**DEFAULT_OPTIONS, **(options or {})}
    settings = json.loads(source.read_text())
    total = len(settings["photos"])
    log_path = project / "log.txt"
    outputs = output_paths(project)
    outputs["dsm"].parent.mkdir(exist_ok=True)
    dense = project / "dense"
    state_path = project / "steps.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}

    def do(name, recipe, files, action):
        """Skip a step whose inputs have not changed since it last finished."""
        if state.get(name, {}).get("recipe") == recipe and all(f.exists() for f in files):
            label = "Ortho" if name == "Orthomosaic" else name  # keep the saved step name
            log(f"{label}: already done")
            if on_step:
                on_step(name)
            return
        state.pop(name, None)
        started = time.time()
        log(f"{label}: started")
        action()
        if should_stop():
            raise ReconstructionError("Stopped. Run it again to continue from the last "
                                      "finished step.")
        missing = [str(f) for f in files if not f.exists()]
        if missing:
            raise ReconstructionError(f"{label} finished but did not write {', '.join(missing)}. "
                                      f"See {log_path}")
        minutes = round((time.time() - started) / 60, 1)
        state[name] = {"recipe": recipe, "minutes": minutes}
        state_path.write_text(json.dumps(state, indent=1))
        log(f"{label}: finished in {minutes} min")
        if on_step:
            on_step(name)

    def cameras():
        def line(text):
            placed = re.match(r"\[PLACED\] (\d+)", text)
            if placed:
                count = min(int(placed[1]), total)  # COLMAP may retry a photo
                progress(10 + int(35 * min(count / total, 1)), f"Placing images {count}/{total}")
                if count % 100 == 0 and count < total:
                    log(f"  {count}/{total} images placed")
            elif text.startswith("[STEP]"):
                stage = text.split()[-1]
                log(f"  {stage}")
                progress({"features": 1, "matching": 5, "mapping": 10, "refine": 45,
                          "terrain": 46, "undistort": 49}.get(stage, 0), f"COLMAP: {stage}")
            elif not re.match(r"[IW]\d{8}", text):
                log("  " + text)
        _stream([sys.executable, "-u", HERE / "colmap_worker.py", project], log_path, line,
                should_stop)

    def point_cloud():
        shutil.rmtree(dense, ignore_errors=True)
        dense.mkdir()
        openmvs = find_openmvs_bin()
        _stream([openmvs / openmvs_tool_name("InterfaceCOLMAP"), "-w", dense, "-i", project / "undistorted",
                 "-o", dense / "scene.mvs", "--image-folder",
                 project / "undistorted" / "images"], log_path, lambda t: None, should_stop)

        def line(text):
            done = re.search(r"(Estimated|Filtered|Fused) depth-maps.*?([\d.]+)%", text)
            if done:
                low, high = {"Estimated": (50, 72), "Filtered": (72, 74),
                             "Fused": (74, 80)}[done[1]]
                progress(low + int((high - low) * float(done[2]) / 100),
                         f"OpenMVS: {done[1].lower()} depth maps {done[2]}%")
        _stream([openmvs / openmvs_tool_name("DensifyPointCloud"), "-w", dense, "-i", dense / "scene.mvs",
                 "-o", dense / "scene_dense.mvs", "--resolution-level",
                 QUALITY_LEVELS[options["quality"]]], log_path, line, should_stop)
        for depth_map in dense.glob("*.dmap"):
            depth_map.unlink()  # large, and rebuilt whenever this step runs

    def solved():
        return json.loads((project / "cameras.json").read_text())

    def elevation():
        progress(80, "Building DSM and DTM")
        model = solved()
        surface_products.make_dems(
            dense / "scene_dense.ply", model["cameras"], model["offset"], model["crs"],
            model["ground_z"], outputs["dsm"], outputs["dtm"], options["dem_cm"] / 100, log=log)

    def fill():
        progress(85, "Filling gaps")
        terrain = project / settings["terrain"] if settings.get("terrain") else None
        surface_products.fill_dem(outputs["dsm"], outputs["dsm_filled"],
                                  outputs["filled_cells"], terrain, log=log)
        surface_products.fill_dem(outputs["dtm"], outputs["dtm_filled"], None, terrain, log=log)

    def orthomosaic():
        model = solved()
        surface_products.make_orthomosaic(
            project / "undistorted" / "images", model["cameras"], model["offset"],
            outputs["dsm"], outputs["orthophoto"], options["ortho_cm"] / 100, log=log,
            progress=lambda n, of: progress(86 + int(13 * n / of), f"Ortho {n}/{of} tiles"),
            should_stop=should_stop)

    recipe = {"cameras": settings}
    do("Camera positions", dict(recipe), [project / "cameras.json"], cameras)
    recipe["quality"] = options["quality"]
    do("Point cloud", dict(recipe), [dense / "scene_dense.ply"], point_cloud)
    recipe["dem_cm"] = options["dem_cm"]
    do("Elevation models", dict(recipe), [outputs["dsm"], outputs["dtm"]], elevation)
    do("Gap filling", dict(recipe),
       [outputs["dsm_filled"], outputs["dtm_filled"], outputs["filled_cells"]], fill)
    recipe["ortho_cm"] = options["ortho_cm"]
    do("Orthomosaic", dict(recipe), [outputs["orthophoto"]], orthomosaic)
    progress(100, "Finished")
    return {name: step["minutes"] for name, step in state.items()}


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------

def output_paths(project: Path) -> dict:
    folder = Path(project) / "results"
    return {"dsm": folder / "dsm.tif", "dtm": folder / "dtm.tif",
            "orthophoto": folder / "orthomosaic.tif",
            "dsm_filled": folder / "dsm_filled.tif", "dtm_filled": folder / "dtm_filled.tif",
            "filled_cells": folder / "dsm_filled_cells.tif"}


def terrain_reference(project: Path) -> Optional[Path]:
    """Reference terrain over the DTM's extent, or None if it cannot be downloaded."""
    import rasterio

    with rasterio.open(output_paths(project)["dtm"]) as src:
        bounds, crs = tuple(src.bounds), str(src.crs)
    for name in ("reference_terrain.tif", "usgs_terrain.tif"):
        path = Path(project) / "results" / name
        if not path.exists():
            path = Path(project) / name
        if path.exists():
            with rasterio.open(path) as src:
                if np.allclose(src.bounds, bounds, atol=50) or name == "usgs_terrain.tif":
                    return path
    path = Path(project) / "results" / "reference_terrain.tif"
    try:
        return fetch_terrain(bounds, crs, path)
    except (OSError, ReconstructionError):
        return None


DISTANCE_BINS = (10, 30, 70, 150, 300, 600, 1000, 2000, 4000, 8000)
HEIGHT_SEPARATIONS = (5, 10, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400)
TILE_SIZES = (5, 10, 20, 25, 50, 100)


def _rmse(values) -> float:
    return round(float(np.sqrt(np.mean(np.square(values)))), 2)


def _spread(values) -> float:
    return round(float(1.4826 * np.median(np.abs(values - np.median(values)))), 2)


def _pair_errors(values) -> dict:
    return {"pairs": int(values.size), "rmse_m": _rmse(values), "spread_m": _spread(values),
            "p95_m": round(float(np.percentile(np.abs(values), 95)), 2)}


def _xyz_rmse(residuals) -> dict:
    return {axis: _rmse(residuals[:, i]) for i, axis in enumerate("xyz")}


def camera_errors(given: dict, placed: dict) -> dict:
    """How far the solved cameras sit from their input positions, overall and by flight.

    Z includes the later terrain correction. Distance errors compare the spacing of pairs
    of solved cameras with the spacing of their input GPS positions.
    """
    names = [n for n in placed if n in given]
    if not names:
        return {}
    before = np.array([given[n]["position"] for n in names], dtype="float64")
    after = np.array([placed[n]["center"] for n in names], dtype="float64")
    flights = np.array([given[n]["flight"] for n in names])
    residuals = after - before
    by_flight = {str(f): {"photos": int((flights == f).sum()), **_xyz_rmse(residuals[flights == f])}
                 for f in np.unique(flights)}
    result = {"camera_rmse_m": _xyz_rmse(residuals), "camera_rmse_by_flight_m": by_flight}
    ranked = [f for f, v in by_flight.items() if v["photos"] >= 10]
    if len(ranked) > 1:
        result["camera_rmse_range_m"] = {}
        for axis in "xyz":
            order = sorted(ranked, key=lambda f: by_flight[f][axis])
            result["camera_rmse_range_m"][axis] = {
                label: {"flight": f, "rmse_m": by_flight[f][axis], "photos": by_flight[f]["photos"]}
                for label, f in (("best", order[0]), ("worst", order[-1]))}
    result["distance_error_m"] = distance_errors(before[:, :2], after[:, :2])
    return result


def distance_errors(before: np.ndarray, after: np.ndarray) -> list:
    """Error in the horizontal distance between pairs of cameras, by separation."""
    count = len(before)
    if count < 3:
        return []
    if count <= 1500:
        i, j = np.triu_indices(count, 1)
    else:
        rng = np.random.default_rng(0)
        i, j = rng.integers(0, count, (2, 1_000_000))
        i, j = i[i != j], j[i != j]
    spacing = np.linalg.norm(before[i] - before[j], axis=1)
    error = np.linalg.norm(after[i] - after[j], axis=1) - spacing
    found = []
    for low, high in zip(DISTANCE_BINS, (*DISTANCE_BINS[1:], np.inf)):
        chosen = error[(spacing >= low) & (spacing < high)]
        if chosen.size >= 30:
            found.append({"from_m": low, "to_m": None if np.isinf(high) else high,
                          **_pair_errors(chosen)})
    # The longest bin often holds only a few corner-to-corner pairs.
    if len(found) > 1 and found[-1]["pairs"] < 0.01 * found[-2]["pairs"]:
        found.pop()
    return found


def _terrain_gap(dtm: Path, reference: Path, max_side: int):
    data, _, bounds, _, _ = _read_raster(dtm, max_side)
    rows, cols = np.indices(data.shape)
    x = bounds.left + (cols + 0.5) * (bounds.right - bounds.left) / data.shape[1]
    y = bounds.top - (rows + 0.5) * (bounds.top - bounds.bottom) / data.shape[0]
    gap = data.filled(np.nan) - sample_raster(reference, x.ravel(), y.ravel()).reshape(x.shape)
    return gap, x, y, bounds


def tile_errors(gap: np.ndarray, x: np.ndarray, y: np.ndarray, bounds) -> Optional[dict]:
    """Best and worst vertical RMSE among square tiles that are at least half covered."""
    ok = np.isfinite(gap)
    cell_x = (bounds.right - bounds.left) / gap.shape[1]
    cell_y = (bounds.top - bounds.bottom) / gap.shape[0]
    extent = max(np.ptp(x[ok]), np.ptp(y[ok]))
    size = max([s for s in TILE_SIZES if s <= extent / 4] or [TILE_SIZES[0]])
    size = max(size, round(5 * max(cell_x, cell_y)))
    col = ((x[ok] - bounds.left) // size).astype(int)
    row = ((y[ok] - bounds.bottom) // size).astype(int)
    width = col.max() + 1
    key = row * width + col
    counts = np.bincount(key)
    squares = np.bincount(key, weights=gap[ok] ** 2)
    enough = np.flatnonzero(counts >= max(10, 0.5 * size * size / (cell_x * cell_y)))
    if enough.size < 2:
        return None
    values = np.sqrt(squares[enough] / counts[enough])

    def tile(index):
        k = enough[index]
        return {"rmse_m": round(float(values[index]), 2),
                "easting": round(float(bounds.left + (k % width + 0.5) * size), 1),
                "northing": round(float(bounds.bottom + (k // width + 0.5) * size), 1)}

    low, middle, high = np.percentile(values, [10, 50, 90])
    return {"tile_size_m": size, "tiles": int(values.size),
            "best": tile(values.argmin()), "worst": tile(values.argmax()),
            "p10_m": round(float(low), 2), "median_m": round(float(middle), 2),
            "p90_m": round(float(high), 2)}


def height_difference_errors(gap: np.ndarray, bounds, floor: float = 0.0) -> list:
    """Error in the height difference between two points, by how far apart they are."""
    rows, cols = np.nonzero(np.isfinite(gap))
    cell_x = (bounds.right - bounds.left) / gap.shape[1]
    cell_y = (bounds.top - bounds.bottom) / gap.shape[0]
    reach = np.hypot(np.ptp(cols) * cell_x, np.ptp(rows) * cell_y)
    rng = np.random.default_rng(0)
    found = []
    for separation in HEIGHT_SEPARATIONS:
        if separation < max(floor, 2 * max(cell_x, cell_y)) or separation > 0.75 * reach:
            continue
        start = rng.integers(0, rows.size, 100_000)
        angle = rng.uniform(0, 2 * np.pi, start.size)
        r2 = np.round(rows[start] + separation * np.sin(angle) / cell_y).astype(int)
        c2 = np.round(cols[start] + separation * np.cos(angle) / cell_x).astype(int)
        inside = (r2 >= 0) & (r2 < gap.shape[0]) & (c2 >= 0) & (c2 < gap.shape[1])
        error = gap[r2[inside], c2[inside]] - gap[rows[start[inside]], cols[start[inside]]]
        error = error[np.isfinite(error)]
        if error.size >= 100:
            found.append({"separation_m": separation, **_pair_errors(error)})
    return found


def compare_with_terrain(project: Path, dtm: Optional[Path] = None) -> Optional[dict]:
    """DTM minus reference terrain. A bend or tilt here means the model is warped."""
    import rasterio

    reference = terrain_reference(project)
    if reference is None:
        return None
    with rasterio.open(reference) as src:
        reference_cell = abs(src.res[0])
    surface = Path(dtm) if dtm is not None else output_paths(project)["dtm"]
    with rasterio.open(surface) as src:
        extent = max(src.bounds.right - src.bounds.left, src.bounds.top - src.bounds.bottom)
    matched = int(np.clip(round(extent / reference_cell), 1, 2000))
    gap, x, y, bounds = _terrain_gap(surface, reference, 800 if dtm is None else matched)
    ok = np.isfinite(gap)
    if ok.sum() < 100:
        return None
    u, v, d = (x[ok] - x[ok].mean()) / 100, (y[ok] - y[ok].mean()) / 100, gap[ok]
    terms = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
    keep = np.abs(d - np.median(d)) < 10
    for _ in range(8):
        fit = np.linalg.lstsq(terms[keep], d[keep], rcond=None)[0]
        rest = d - terms @ fit
        keep = np.abs(rest) < 3 * 1.4826 * np.median(np.abs(rest[keep])) + 1e-6
    shape = terms @ fit
    middle = np.median(d)
    result = {"median_m": round(float(middle), 2),
              "spread_m": round(float(1.4826 * np.median(np.abs(d - middle))), 2),
              "rmse_m": _rmse(d),
              "bend_and_tilt_m": round(float(np.ptp(np.percentile(shape, [2, 98]))), 2),
              "beyond_2m_fraction": round(float((np.abs(d - middle) > 2).mean()), 4)}
    tiles = tile_errors(gap, x, y, bounds)
    if tiles:
        result["tile_rmse_m"] = tiles
    # Short separations need cells close to the reference terrain's own size.
    fine, fine_bounds = gap, bounds
    if dtm is None and matched > max(gap.shape):
        fine, _, _, fine_bounds = _terrain_gap(surface, reference, matched)
    if np.isfinite(fine).sum() >= 100:
        result["height_difference_error_m"] = height_difference_errors(
            fine, fine_bounds, floor=2 * reference_cell)
    return result


def local_scatter(dsm: Path, window_m: float = 1.5) -> Optional[dict]:
    """Fine vertical noise of a DSM: spread of its residuals from a local median."""
    import rasterio
    from rasterio.windows import Window
    from scipy.ndimage import distance_transform_edt, median_filter

    with rasterio.open(dsm) as src:
        resolution = abs(src.res[0])
        window = max(3, int(round(window_m / resolution)) | 1)
        if window > 61 or min(src.width, src.height) < 3 * window:
            return None
        side = min(max(5 * window, 150), src.width, src.height)
        rng = np.random.default_rng(0)
        residuals = []
        for _ in range(40):
            if len(residuals) == 8:
                break
            r0 = int(rng.integers(0, src.height - side + 1))
            c0 = int(rng.integers(0, src.width - side + 1))
            z = src.read(1, window=Window(c0, r0, side, side), masked=True)
            z = z.astype("float64").filled(np.nan)
            mask = np.isfinite(z)
            if mask.mean() < 0.6:
                continue
            residual = z - median_filter(np.where(mask, z, np.nanmedian(z)), size=window)
            use = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] > window // 2
            if use.sum() >= 100:
                residuals.append(residual[use])
    if not residuals:
        return None
    values = np.concatenate(residuals)
    return {"window_m": round(window * resolution, 2),
            "spread_m": round(float(1.4826 * np.median(np.abs(values - np.median(values)))), 3)}


def check_detail(project: Path, folder: Path, given: Optional[dict] = None,
                 model: Optional[dict] = None) -> dict:
    """The same kinds of errors for one high-resolution area, written beside its maps."""
    import rasterio
    from detail_rebuild import photos_seeing_region

    project, folder = Path(project), Path(folder)
    if given is None:
        given = {p["name"]: p for p in json.loads(
            (project / "cameras_in.json").read_text())["photos"]}
    if model is None:
        model = json.loads((project / "cameras.json").read_text())
    dsm, dtm = folder / "dsm.tif", folder / "dtm.tif"
    with rasterio.open(dsm) as src:
        b = src.bounds
        resolution = abs(src.res[0])
    region = {"name": folder.name, "west": b.left, "south": b.bottom,
              "east": b.right, "north": b.top}
    names = photos_seeing_region(model["cameras"], model["offset"], model["ground_z"], region)
    result = {"name": folder.name, "resolution_m": round(resolution, 3),
              "size_m": [round(b.right - b.left, 1), round(b.top - b.bottom, 1)],
              "photos": len(names),
              **camera_errors(given, {n: model["cameras"][n] for n in names})}
    if dtm.exists() and output_paths(project)["dtm"].exists():
        result["against_usgs"] = compare_with_terrain(project, dtm)
    result["local_scatter"] = local_scatter(dsm)
    (folder / "check.json").write_text(json.dumps(result, indent=1))
    return result


def detail_folders(project: Path) -> list:
    return sorted(p.parent for p in (Path(project) / "results" / "detail").glob("*/dsm.tif"))


def check_results(project: Path) -> dict:
    """Numeric checks. Holes, steps and orthomosaic alignment still need eyes."""
    project = Path(project)
    if not (project / "cameras.json").exists():
        raise ReconstructionError(f"No solved cameras in {project}; run it first.")
    given = {p["name"]: p for p in json.loads(
        (project / "cameras_in.json").read_text())["photos"]}
    model = json.loads((project / "cameras.json").read_text())
    placed = model["cameras"]
    table = pd.DataFrame([[given[n]["flight"], *(np.array(c["center"]) - given[n]["position"])]
                          for n, c in placed.items()], columns=["flight", "x", "y", "z"])
    result = {
        "photos": len(given),
        "placed_in_largest_model": len(placed),
        "placed_fraction": round(len(placed) / max(len(given), 1), 4),
        "separate_models": model["separate_models"],
        "reprojection_error_px": round(model["reprojection_error_px"], 3),
        "not_placed": sorted(set(given) - set(placed)),
        "horizontal_residual_median_m": round(float(np.hypot(table["x"], table["y"]).median()), 2),
        **camera_errors(given, placed),
        "height_residual_by_flight_m": {
            str(f): {"photos": len(g), "median": round(float(g["z"].median()), 2),
                     "spread": round(float(g["z"].std(ddof=0)), 2)}
            for f, g in table.groupby("flight")}}
    outputs = output_paths(project)
    if outputs["dsm"].exists():
        result["dsm"] = dsm_summary(outputs["dsm"])
        result["against_usgs"] = compare_with_terrain(project)
    details = detail_folders(project)
    if details:
        result["detail"] = {f.name: check_detail(project, f, given, model) for f in details}
    terrain = result.get("against_usgs")
    result["passes_numeric_checks"] = bool(
        result["placed_fraction"] >= 0.95 and result["reprojection_error_px"] <= 1.0
        and all(path.exists() for path in outputs.values())
        and (terrain is None or terrain["spread_m"] <= 1.0))
    (project / "check.json").write_text(json.dumps(result, indent=1))
    return result


def _read_raster(path: Path, max_side: int = 3000):
    """Read band 1 downsampled, as a masked float array, with its pixel size in meters."""
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(path) as src:
        scale = max(1.0, max(src.width, src.height) / max_side)
        shape = (max(1, int(src.height / scale)), max(1, int(src.width / scale)))
        data = src.read(1, out_shape=shape, masked=True, resampling=Resampling.average)
        pixel = src.res[0] * src.width / shape[1]
        return data.astype("float64"), pixel, src.bounds, src.crs, src.res[0]


def dsm_summary(path: Path) -> dict:
    from scipy.ndimage import binary_fill_holes

    data, _, _, crs, resolution = _read_raster(path)
    valid = ~np.ma.getmaskarray(data)
    footprint = binary_fill_holes(valid)
    values = data.compressed()
    low, high = np.percentile(values, [1, 99]) if values.size else (np.nan, np.nan)
    return {"crs": str(crs), "resolution_m": round(resolution, 3),
            "elevation_p1_m": round(float(low), 2), "elevation_p99_m": round(float(high), 2),
            "interior_hole_fraction": round(1 - valid.sum() / max(footprint.sum(), 1), 4)}


# --------------------------------------------------------------------------
# Hillshade and coverage map
# --------------------------------------------------------------------------

def make_products(project: Path) -> list:
    """Write PNG maps of the DSM/DTM and of how many placed photos see each spot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib_config  # noqa: F401
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource

    project = Path(project)
    folder = project / "products"
    folder.mkdir(exist_ok=True)
    written = []
    outputs = output_paths(project)
    for name in ("dsm", "dtm", "dsm_filled", "dtm_filled"):
        if not outputs[name].exists():
            continue
        data, pixel, bounds, _, _ = _read_raster(outputs[name])
        filled = data.filled(np.ma.median(data))
        shade = np.ma.array(LightSource(azdeg=315, altdeg=45).hillshade(
            filled, dx=pixel, dy=pixel), mask=np.ma.getmaskarray(data))
        extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
        low, high = np.percentile(data.compressed(), [1, 99])
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.imshow(shade, cmap="gray", extent=extent, vmin=0, vmax=1)
        tint = ax.imshow(data, cmap="terrain", extent=extent, alpha=0.45, vmin=low, vmax=high)
        fig.colorbar(tint, ax=ax, label="Elevation (m)", shrink=0.8)
        label = name[:3].upper()
        if name == "dsm_filled" and outputs["filled_cells"].exists():
            estimated = _read_raster(outputs["filled_cells"])[0].filled(0) > 0.5
            ax.contour(estimated, levels=[0.5], colors="crimson", linewidths=0.6,
                       extent=extent, origin="upper")
            label += ", gaps estimated (outlined in red)"
        elif name.endswith("filled"):
            label += ", gaps estimated"
        ax.set(title=f"{label}: {project.name}",
               xlabel="Easting (m)", ylabel="Northing (m)")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.grid(False)
        path = folder / f"{name}_hillshade.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    for name in ("dsm_filled", "dtm_filled"):
        if outputs[name].exists():
            written.append(_shaded_picture(outputs[name], folder / f"{name}_picture.png", plt))
    lidar = terrain_reference(project) if outputs["dtm"].exists() else None
    if lidar is not None:
        written.append(_shaded_picture(lidar, folder / "lidar_hillshade.png", plt))
    if outputs["dtm"].exists() and lidar is not None:
        data, _, bounds, _, _ = _read_raster(outputs["dtm"], 1500)
        rows, cols = np.indices(data.shape)
        x = bounds.left + (cols + 0.5) * (bounds.right - bounds.left) / data.shape[1]
        y = bounds.top - (rows + 0.5) * (bounds.top - bounds.bottom) / data.shape[0]
        gap = data.filled(np.nan) - sample_raster(
            terrain_reference(project), x.ravel(), y.ravel()).reshape(data.shape)
        written.append(_map_image(plt, gap, bounds, folder / "dtm_minus_terrain.png",
                                  f"DTM minus reference terrain: {project.name}",
                                  "Difference (m)", cmap="RdBu_r", vmin=-3, vmax=3))
    if outputs["orthophoto"].exists():
        written.append(_orthomosaic_preview(outputs["orthophoto"], folder, plt, project.name))
    if (project / "cameras.json").exists():
        written.append(_coverage_map(project, folder, plt))
    return written


def _shaded_picture(source: Path, path: Path, plt) -> Path:
    """Large colour picture of a DEM for ordinary image viewers, which cannot show heights."""
    from matplotlib.colors import LightSource
    from PIL import Image

    data, pixel, _, _, _ = _read_raster(source, 8000)
    empty = np.ma.getmaskarray(data)
    low, high = np.percentile(data.compressed(), [1, 99])
    filled = data.filled(low)
    shade = LightSource(azdeg=315, altdeg=45).hillshade(filled, vert_exag=2, dx=pixel, dy=pixel)
    color = plt.get_cmap("terrain")(np.clip((filled - low) / (high - low), 0, 1) * 0.9)[..., :3]
    rgb = np.clip(color * (0.35 + 0.9 * shade[..., None]), 0, 1)
    rgb[empty] = 1
    Image.fromarray((rgb * 255).astype("uint8")).save(path)
    return path


def _map_image(plt, data, bounds, path, title, label, **style) -> Path:
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(data, extent=(bounds[0], bounds[2], bounds[1], bounds[3]), **style)
    fig.colorbar(image, ax=ax, label=label, shrink=0.8)
    ax.set(title=title, xlabel="Easting (m)", ylabel="Northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.grid(False)
    fig.savefig(path)
    plt.close(fig)
    return path


def _orthomosaic_preview(source: Path, folder: Path, plt, name: str) -> Path:
    import rasterio

    with rasterio.open(source) as src:
        scale = max(1.0, max(src.width, src.height) / 3000)
        shape = (int(src.height / scale), int(src.width / scale))
        rgb = src.read(out_shape=(3, *shape)).transpose(1, 2, 0)
        mask = src.dataset_mask(out_shape=shape)
        bounds = src.bounds
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(np.dstack([rgb, mask]), extent=(bounds.left, bounds.right, bounds.bottom, bounds.top))
    ax.set(title=f"Ortho: {name}", xlabel="Easting (m)", ylabel="Northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.grid(False)
    path = folder / "orthomosaic.png"
    fig.savefig(path, dpi=250)
    plt.close(fig)
    return path


def _coverage_map(project: Path, folder: Path, plt) -> Path:
    """Count photos per 5 m cell from the solved cameras, assuming flat ground."""
    model = json.loads((project / "cameras.json").read_text())
    cell, counts = 5.0, {}
    for camera in model["cameras"].values():
        fx, fy, cx, cy = camera["k"]
        w, h = camera["size"]
        center = np.array(camera["center"])
        corners = np.array([[(u - cx) / fx, (v - cy) / fy, 1]
                            for u, v in ((0, 0), (w, 0), (w, h), (0, h))])
        corners = corners @ np.array(camera["rotation"])  # camera to world
        if (corners[:, 2] >= -0.1).any():
            continue
        steps = (model["ground_z"] - center[2]) / corners[:, 2]
        quad = center[:2] + corners[:, :2] * steps[:, None] + model["offset"][:2]
        for key in _cells_in_quad(quad, cell):
            counts[key] = counts.get(key, 0) + 1
    keys = np.array(list(counts))
    low, high = keys.min(axis=0), keys.max(axis=0) + 1
    grid = np.full(tuple((high - low)[::-1]), np.nan)
    for (i, j), n in counts.items():
        grid[j - low[1], i - low[0]] = n
    return _map_image(plt, grid, (*(low * cell), *(high * cell)), folder / "coverage.png",
                      f"Coverage from solved cameras: {project.name}",
                      "Images seeing each spot", origin="lower", cmap="viridis", vmin=1, vmax=12)


def _cells_in_quad(quad: np.ndarray, cell: float) -> Iterable[tuple]:
    from matplotlib.path import Path as Outline

    low = np.floor(quad.min(axis=0) / cell).astype(int)
    high = np.ceil(quad.max(axis=0) / cell).astype(int)
    i, j = np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1]))
    cells = np.column_stack([i.ravel(), j.ravel()])
    inside = Outline(quad).contains_points((cells + 0.5) * cell)
    return map(tuple, cells[inside].tolist())


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["status", "prepare", "run", "check", "products", "detail", "export", "lidar", "flythrough", "clean"])
    parser.add_argument("preset", nargs="?", choices=sorted(PRESETS), default="pilot")
    parser.add_argument("--name", help="project folder name (default: the preset name)")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--quality", choices=list(QUALITY_LEVELS),
                        help="point-cloud kind: low, medium, high or ultra")
    parser.add_argument("--dem-cm", type=int, help="DSM cell size in cm")
    parser.add_argument("--ortho-cm", type=int, help="ortho pixel size in cm")
    parser.add_argument("--out", type=Path, help="folder for exported maps")
    parser.add_argument("--kind", action="append", choices=["preview", "picture", "gis"],
                        help="export preview pictures, full-resolution pictures or GIS files")
    parser.add_argument("--map", action="append", dest="maps",
                        help="map key to export, such as orthomosaic or surface_hillshade")
    parser.add_argument("--file", type=Path, help="lidar DEM GeoTIFF, or a folder of tiles")
    parser.add_argument("--download", action="store_true", help="download USGS 3DEP for this survey")
    args = parser.parse_args()
    project = args.runs_dir / (args.name or args.preset)

    def log(text):
        print(time.strftime("%H:%M:%S"), text, flush=True)

    try:
        if args.action == "status":
            print(f"Ready: {engine_status()}")
        elif args.action == "prepare":
            survey = load_metadata(args.metadata)
            photos = select_photos(survey, PRESETS[args.preset])
            log(f"{len(photos)} images, by flight: "
                f"{photos['flight'].value_counts().sort_index().to_dict()}")
            prepare_project(photos, project, survey, log=log)
            log(f"Ready: {project}")
        elif args.action == "run":
            given = {"quality": args.quality, "dem_cm": args.dem_cm, "ortho_cm": args.ortho_cm}
            if args.quality and args.dem_cm is None and args.ortho_cm is None:
                given.update(suggested_resolution(args.quality))
            print(json.dumps(run_reconstruction(
                project, {k: v for k, v in given.items() if v is not None}, log=log), indent=1))
        elif args.action == "detail":
            from detail_rebuild import rebuild_detail
            given = {"quality": args.quality or "ultra", "dem_cm": args.dem_cm,
                     "ortho_cm": args.ortho_cm}
            print(json.dumps(rebuild_detail(
                project, {k: v for k, v in given.items() if v is not None}, log=log), indent=1))
        elif args.action == "check":
            result = check_results(project)
            print(json.dumps(result, indent=1))
            return 0 if result["passes_numeric_checks"] else 2
        elif args.action == "export":
            from map_export import export_maps
            if args.out is None:
                raise ReconstructionError("Choose a folder with --out.")
            for path in export_maps(project, args.out, keys=args.maps, kinds=args.kind, log=log):
                print(path)
        elif args.action == "lidar":
            from import_lidar import LidarError, import_lidar
            try:
                result = import_lidar(project, source=args.file, download=args.download, log=log)
            except LidarError as error:
                raise ReconstructionError(str(error)) from error
            print(json.dumps(result["lidar"], indent=1))
        elif args.action == "flythrough":
            from flythrough import build_flythrough
            try:
                build_flythrough(project, args.out, log=log)
            except (FileNotFoundError, ValueError) as error:
                raise ReconstructionError(str(error)) from error
        elif args.action == "clean":
            from ortho_clean import clean_orthomosaic
            try:
                clean_orthomosaic(project, out=args.out, log=log)
            except (FileNotFoundError, ValueError) as error:
                raise ReconstructionError(str(error)) from error
        else:
            for path in make_products(project):
                print(path)
    except ReconstructionError as error:
        print(f"ERROR: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

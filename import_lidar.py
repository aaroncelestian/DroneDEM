#!/usr/bin/env python3
"""Import a USGS lidar DEM and compare it with a finished drone survey.

The imported surface is used for comparison maps and check numbers. It does not
rebuild the drone DEM or retie the cameras. Rebuild the survey if the new lidar
should also hold the camera heights.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

LIDAR_NAME = "usgs_terrain.tif"
BUILD_COPY = "usgs_terrain_build.tif"
PREVIOUS = "usgs_terrain_previous.tif"


class LidarError(RuntimeError):
    """The lidar file could not be read or does not cover this survey."""


def _survey_grid(project: Path):
    import rasterio

    project = Path(project)
    for name in ("dtm.tif", "dsm.tif", "dtm_filled.tif", "dsm_filled.tif"):
        path = project / "results" / name
        if path.exists():
            with rasterio.open(path) as src:
                return tuple(src.bounds), str(src.crs), src.res[0]
    raise LidarError("Build the DEM before importing lidar for comparison.")


def _tile_paths(source: Path) -> list[Path]:
    source = Path(source)
    if source.is_file():
        if source.suffix.lower() in {".laz", ".las", ".zlas"}:
            raise LidarError(
                "This importer reads a lidar DEM GeoTIFF. "
                "Download the USGS 1 m DEM, or grid the point cloud first.")
        return [source]
    if source.is_dir():
        tiles = sorted(
            path for path in source.rglob("*")
            if path.suffix.lower() in {".tif", ".tiff", ".img"})
        if not tiles:
            raise LidarError(f"No GeoTIFF lidar tiles in {source}")
        return tiles
    raise LidarError(f"Lidar file not found: {source}")


def _open_source(source: Path):
    import rasterio
    from rasterio.merge import merge

    tiles = _tile_paths(source)
    datasets = [rasterio.open(path) for path in tiles]
    try:
        if len(datasets) == 1:
            return datasets[0], False
        mosaic, transform = merge(datasets)
        meta = datasets[0].meta.copy()
        meta.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=transform)
        packed = (mosaic, meta, datasets[0].crs, datasets[0].nodata)
        return packed, True
    finally:
        if len(datasets) > 1:
            for dataset in datasets:
                dataset.close()


def _vertical_scale(crs) -> float:
    """Meters per vertical unit. USGS DEMs are usually already in meters."""
    if crs is None:
        return 1.0
    try:
        unit = (crs.linear_units or "").lower()
    except Exception:
        unit = ""
    if "foot" in unit or "feet" in unit or unit in {"ft", "us-ft"}:
        return 0.3048006096012192 if "us" in unit else 0.3048
    return 1.0


def write_survey_lidar(source: Path, project: Path, log=print) -> Path:
    """Reproject and clip a lidar DEM onto the survey CRS and DTM extent."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject, transform_bounds

    project = Path(project)
    bounds, crs, _ = _survey_grid(project)
    west, south, east, north = bounds
    opened, mosaic = _open_source(source)
    try:
        if mosaic:
            data, meta, src_crs, nodata = opened
            src_transform = meta["transform"]
            src_bounds = rasterio.transform.array_bounds(data.shape[1], data.shape[2], src_transform)
            height_scale = _vertical_scale(src_crs)
            band = data[0].astype("float32")
        else:
            src = opened
            src_crs = src.crs
            nodata = src.nodata
            src_transform = src.transform
            src_bounds = src.bounds
            height_scale = _vertical_scale(src_crs)
            band = src.read(1).astype("float32")
        if src_crs is None:
            raise LidarError("The lidar file has no map projection.")
        if nodata is not None:
            band = np.where(band == nodata, np.nan, band)
        band = np.where(np.isfinite(band) & (band > -1000), band * height_scale, np.nan)

        overlap = transform_bounds(src_crs, crs, *src_bounds, densify_pts=21)
        if overlap[2] < west or overlap[0] > east or overlap[3] < south or overlap[1] > north:
            raise LidarError("This lidar does not overlap the drone survey.")

        pixel = 1.0
        if not mosaic:
            pixel = max(abs(opened.res[0]), abs(opened.res[1]))
            if str(src_crs) != str(crs):
                pixel = 1.0
        else:
            pixel = max(abs(src_transform.a), abs(src_transform.e))
        pixel = float(min(max(pixel, 0.5), 10.0))
        width = max(1, int(np.ceil((east - west) / pixel)))
        height = max(1, int(np.ceil((north - south) / pixel)))
        transform = from_origin(west, north, pixel, pixel)
        dest = np.full((height, width), np.nan, "float32")
        reproject(
            source=band, destination=dest,
            src_transform=src_transform, src_crs=src_crs,
            dst_transform=transform, dst_crs=crs,
            src_nodata=np.nan, dst_nodata=np.nan,
            resampling=Resampling.bilinear)
        if np.isfinite(dest).sum() < 10:
            raise LidarError("The lidar has no heights over this survey.")
        log(f"Lidar grid {width} × {height} at {pixel:.2f} m, "
            f"{int(np.isfinite(dest).sum()):,} cells")
    finally:
        if not mosaic:
            opened.close()

    results = project / "results"
    results.mkdir(exist_ok=True)
    current = results / LIDAR_NAME
    if current.exists() and not (results / BUILD_COPY).exists():
        shutil.copy2(current, results / BUILD_COPY)
    if current.exists():
        shutil.copy2(current, results / PREVIOUS)
    target = results / LIDAR_NAME
    profile = {
        "driver": "GTiff", "height": dest.shape[0], "width": dest.shape[1],
        "count": 1, "dtype": "float32", "crs": crs, "transform": transform,
        "nodata": np.nan, "compress": "deflate",
    }
    with rasterio.open(target, "w", **profile) as dst:
        dst.write(dest, 1)
    shutil.copy2(target, project / LIDAR_NAME)
    shutil.copy2(target, results / "reference_terrain.tif")
    shutil.copy2(target, project / "reference_terrain.tif")
    return target


def download_usgs_lidar(project: Path, log=print) -> Path:
    """Download USGS 3DEP for the finished survey and store it as the comparison lidar."""
    from reference_terrain import TerrainError, fetch_terrain

    project = Path(project)
    bounds, crs, _ = _survey_grid(project)
    tmp = project / "results" / "usgs_download.tif"
    try:
        fetch_terrain(bounds, crs, tmp, pixel=1.0)
    except (OSError, TerrainError) as error:
        raise LidarError(f"USGS lidar download failed ({error}).") from error
    path = write_survey_lidar(tmp, project, log=log)
    tmp.unlink(missing_ok=True)
    log(f"Downloaded USGS 3DEP to {path}")
    return path


def refresh_comparison(project: Path, log=print) -> dict:
    """Rewrite the lidar comparison map and the check numbers."""
    import reconstruction_runner as runner

    project = Path(project)
    runner.make_products(project)
    result = {}
    if (project / "cameras.json").exists():
        result = runner.check_results(project)
        terrain = result.get("against_usgs")
        if terrain:
            log(f"Against lidar: median {terrain['median_m']} m, "
                f"spread {terrain['spread_m']} m, bend and tilt {terrain['bend_and_tilt_m']} m")
    info = lidar_info(project)
    (project / "results" / "lidar_import.json").write_text(json.dumps(info, indent=1))
    return {"lidar": info, "check": result}


def import_lidar(project: Path, source: Path | None = None, download: bool = False,
                 log=print) -> dict:
    """Import a lidar DEM, or download USGS 3DEP, then refresh the comparison."""
    project = Path(project)
    if download:
        download_usgs_lidar(project, log=log)
    elif source is None:
        raise LidarError("Choose a lidar GeoTIFF, a folder of tiles, or download USGS 3DEP.")
    else:
        log(f"Importing lidar from {source}")
        write_survey_lidar(Path(source), project, log=log)
    return refresh_comparison(project, log=log)


def lidar_info(project: Path) -> dict:
    """Short description of the lidar currently used for comparison."""
    import rasterio

    project = Path(project)
    path = project / "results" / LIDAR_NAME
    if not path.exists():
        path = project / LIDAR_NAME
    if not path.exists():
        return {"path": None}
    with rasterio.open(path) as src:
        data = src.read(1, masked=True)
        values = data.compressed()
        return {
            "path": str(path),
            "crs": str(src.crs),
            "cell_m": round(float(src.res[0]), 3),
            "width": src.width,
            "height": src.height,
            "valid_cells": int(values.size),
            "elevation_min_m": round(float(values.min()), 2) if values.size else None,
            "elevation_max_m": round(float(values.max()), 2) if values.size else None,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="finished reconstruction run folder")
    parser.add_argument("--file", type=Path, help="lidar DEM GeoTIFF, or a folder of tiles")
    parser.add_argument("--download", action="store_true", help="download USGS 3DEP for this survey")
    args = parser.parse_args()
    result = import_lidar(args.run, source=args.file, download=args.download)
    print(json.dumps(result["lidar"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

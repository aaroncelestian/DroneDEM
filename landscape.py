#!/usr/bin/env python3
"""USGS lidar and aerial imagery around a finished drone survey.

Google Earth imagery cannot be downloaded into DroneDEM. The public stand-in is
USGS NAIP Plus aerial photography and USGS 3DEP elevation from The National Map.
"""

from __future__ import annotations

import urllib.parse
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np

USGS_DEM = ("https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/"
            "ImageServer/exportImage")
NAIP_URL = ("https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/"
            "ImageServer/exportImage")
DEM_NAME = "landscape_dem.tif"
IMAGE_NAME = "landscape_naip.tif"


class LandscapeError(RuntimeError):
    """The surrounding lidar or imagery could not be downloaded."""


def landscape_bounds(bounds, pad_share=1.4):
    """Expand survey bounds so the fly-through can show the surrounding land."""
    west, south, east, north = bounds
    pad = pad_share * max(east - west, north - south)
    return west - pad, south - pad, east + pad, north + pad


def _covers(path, bounds, crs):
    import rasterio

    if not path.exists():
        return False
    try:
        with rasterio.open(path) as src:
            if str(src.crs) != str(crs):
                return False
            west, south, east, north = bounds
            width = src.bounds.right - src.bounds.left
            height = src.bounds.top - src.bounds.bottom
            wanted = max(east - west, north - south)
            # Reject a leftover world-tile mosaic from an earlier failed download.
            if max(width, height) > wanted * 2.5:
                return False
            return (src.bounds.left <= west + 1 and src.bounds.bottom <= south + 1
                    and src.bounds.right >= east - 1 and src.bounds.top >= north - 1)
    except Exception:
        return False


def _latlon_bounds(bounds, crs):
    from rasterio.warp import transform_bounds

    return transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)


def _download(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as reply:
        return reply.read()


def _write_rgb(path, rgb, bounds, crs):
    import rasterio
    from rasterio.transform import from_bounds

    west, south, east, north = bounds
    path.parent.mkdir(parents=True, exist_ok=True)
    transform = from_bounds(west, south, east, north, rgb.shape[1], rgb.shape[0])
    with rasterio.open(path, "w", driver="GTiff", height=rgb.shape[0], width=rgb.shape[1],
                       count=3, dtype="uint8", crs=crs, transform=transform,
                       compress="deflate") as dst:
        dst.write(np.moveaxis(rgb, 2, 0))


def _warp_to_bounds(source, target, bounds, crs):
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    west, south, east, north = bounds
    with rasterio.open(source) as src:
        width = max(2, int(round((east - west) / 2.0)))
        height = max(2, int(round((north - south) / 2.0)))
        data = np.full((height, width), np.nan, np.float32)
        reproject(rasterio.band(src, 1), data, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=from_bounds(west, south, east, north, width, height),
                  dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
        profile = src.profile.copy()
    profile.update(crs=crs, transform=from_bounds(west, south, east, north, width, height),
                   width=width, height=height, dtype="float32", count=1, nodata=np.nan,
                   compress="deflate")
    with rasterio.open(target, "w", **profile) as dst:
        dst.write(data, 1)
    return target


def fetch_landscape_dem(bounds, crs, path, pixel=2.0, log=print):
    """Download USGS 3DEP for the surrounding land, clipped to the survey CRS."""
    from reference_terrain import TerrainError, fetch_terrain

    path = Path(path)
    if _covers(path, bounds, crs):
        log(f"Using cached landscape elevation {path.name}")
        return path
    log("Downloading USGS elevation for the surrounding landscape")
    west, south, east, north = _latlon_bounds(bounds, crs)
    width = max(2, min(2000, int(round((bounds[2] - bounds[0]) / pixel))))
    height = max(2, min(2000, int(round((bounds[3] - bounds[1]) / pixel))))
    query = urllib.parse.urlencode({
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": 4326, "imageSR": 4326, "format": "tiff", "pixelType": "F32",
        "f": "image", "size": f"{width},{height}",
        "interpolation": "RSP_BilinearInterpolation",
    })
    raw = path.with_suffix(".download.tif")
    try:
        data = _download(f"{USGS_DEM}?{query}", timeout=120)
        if data[:2] not in (b"II", b"MM"):
            raise LandscapeError("USGS did not return elevation for the surrounding land")
        raw.write_bytes(data)
        return _warp_to_bounds(raw, path, bounds, crs)
    except Exception as error:
        log(f"USGS elevation download failed ({error}); trying the survey reference service")
        try:
            fetch_terrain(bounds, str(crs), path, pixel=pixel)
            if _covers(path, bounds, crs):
                return path
            return _warp_to_bounds(path, path.with_suffix(".clip.tif"), bounds, crs).replace(path)
        except (TerrainError, Exception) as fallback:
            raise LandscapeError(str(fallback)) from fallback
    finally:
        raw.unlink(missing_ok=True)


def fetch_landscape_image(bounds, crs, path, pixel=2.0, log=print):
    """Download USGS NAIP Plus aerial imagery as a GeoTIFF in the survey CRS."""
    from PIL import Image
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    path = Path(path)
    if _covers(path, bounds, crs):
        log(f"Using cached landscape imagery {path.name}")
        return path
    west, south, east, north = _latlon_bounds(bounds, crs)
    width = max(2, min(2000, int(round((bounds[2] - bounds[0]) / pixel))))
    height = max(2, min(2000, int(round((bounds[3] - bounds[1]) / pixel))))
    query = urllib.parse.urlencode({
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": 4326, "imageSR": 4326,
        "size": f"{width},{height}",
        "format": "png", "f": "image",
    })
    log("Downloading USGS aerial imagery for the surrounding landscape")
    try:
        data = _download(f"{NAIP_URL}?{query}", timeout=180)
    except Exception as error:
        raise LandscapeError(f"USGS aerial imagery download failed: {error}") from error
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise LandscapeError("USGS did not return aerial imagery for this area")
    rgb = np.array(Image.open(BytesIO(data)).convert("RGB"))
    if rgb.size < 12:
        raise LandscapeError("USGS aerial imagery was empty")
    # The PNG is in lon/lat. Warp it onto the survey CRS.
    tmp = path.with_suffix(".ll.tif")
    _write_rgb(tmp, rgb, (west, south, east, north), "EPSG:4326")
    out_w = max(2, int(round((bounds[2] - bounds[0]) / pixel)))
    out_h = max(2, int(round((bounds[3] - bounds[1]) / pixel)))
    placed = np.zeros((3, out_h, out_w), np.uint8)
    with rasterio.open(tmp) as src:
        reproject(rasterio.band(src, [1, 2, 3]), placed,
                  src_transform=src.transform, src_crs=src.crs,
                  dst_transform=from_bounds(*bounds, out_w, out_h), dst_crs=crs,
                  resampling=Resampling.bilinear)
    tmp.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=out_h, width=out_w, count=3,
                       dtype="uint8", crs=crs, compress="deflate",
                       transform=from_bounds(*bounds, out_w, out_h)) as dst:
        dst.write(placed)
    return path


def ensure_landscape(results, bounds, crs, log=print):
    """Cache surrounding DEM and imagery beside the survey results."""
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    dem = fetch_landscape_dem(bounds, crs, results / DEM_NAME, log=log)
    image = None
    try:
        image = fetch_landscape_image(bounds, crs, results / IMAGE_NAME, log=log)
    except LandscapeError as error:
        log(str(error))
    return dem, image

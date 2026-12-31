#!/usr/bin/env python3
"""Reference elevation for any survey location.

United States surveys use USGS 3DEP when it is available. Everywhere else, and
whenever USGS fails, the Copernicus GLO-30 / GLO-90 tiles are used.
"""

from __future__ import annotations

import math
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

USGS_URL = ("https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/"
            "ImageServer/exportImage")
COP30 = "https://copernicus-dem-30m.s3.amazonaws.com"
COP90 = "https://copernicus-dem-90m.s3.amazonaws.com"


class TerrainError(RuntimeError):
    """No reference elevation could be downloaded for this area."""


def fetch_terrain(bounds, crs: str, path: Path, pixel: float = 1.0) -> Path:
    """Download reference elevation as a GeoTIFF in the survey CRS."""
    path = Path(path)
    try:
        return _fetch_usgs(bounds, crs, path, pixel)
    except Exception:
        return _fetch_copernicus(bounds, crs, path)


def _fetch_usgs(bounds, crs: str, path: Path, pixel: float) -> Path:
    import urllib.parse

    west, south, east, north = bounds
    pixel = max(pixel, (east - west) / 4000, (north - south) / 4000)
    query = urllib.parse.urlencode({
        "bbox": f"{west},{south},{east},{north}", "bboxSR": crs.split(":")[1],
        "imageSR": crs.split(":")[1], "format": "tiff", "pixelType": "F32", "f": "image",
        "size": f"{max(1, int((east - west) / pixel))},{max(1, int((north - south) / pixel))}",
        "interpolation": "RSP_BilinearInterpolation"})
    with urllib.request.urlopen(f"{USGS_URL}?{query}", timeout=60) as reply:
        data = reply.read()
    if data[:2] not in (b"II", b"MM"):
        raise TerrainError("USGS did not return a map")
    path.write_bytes(data)
    check_usgs(path)
    return path


def check_usgs(path: Path) -> None:
    """Raise TerrainError when a USGS download holds no real elevation."""
    with __import__("rasterio").open(path) as src:
        sample = src.read(1, masked=True)
        # Outside its coverage the service sends a flat sheet of zeros.
        if sample.count() < 10 or float(sample.max()) == float(sample.min()):
            raise TerrainError("USGS has no elevation here")


def _tile_name(lat: float, lon: float, glo30: bool) -> str:
    south = math.floor(lat)
    west = math.floor(lon)
    ns = f"{'N' if south >= 0 else 'S'}{abs(south):02d}_00"
    ew = f"{'E' if west >= 0 else 'W'}{abs(west):03d}_00"
    code = "10" if glo30 else "30"
    return f"Copernicus_DSM_COG_{code}_{ns}_{ew}_DEM"


def _download(url: str, dest: Path) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=120) as reply:
            dest.write_bytes(reply.read())
        return dest.stat().st_size > 1000
    except Exception:
        dest.unlink(missing_ok=True)
        return False


def _latlon_bounds(bounds, crs: str):
    from rasterio.warp import transform_bounds

    west, south, east, north = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
    return west, south, east, north


def _fetch_copernicus(bounds, crs: str, path: Path) -> Path:
    import rasterio
    from rasterio.merge import merge
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    west, south, east, north = _latlon_bounds(bounds, crs)
    tiles = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for lat in range(math.floor(south), math.floor(north) + 1):
            for lon in range(math.floor(west), math.floor(east) + 1):
                dest = tmp / f"{lat}_{lon}.tif"
                name30 = _tile_name(lat + 0.1, lon + 0.1, True)
                name90 = _tile_name(lat + 0.1, lon + 0.1, False)
                if not (_download(f"{COP30}/{name30}/{name30}.tif", dest)
                        or _download(f"{COP90}/{name90}/{name90}.tif", dest)):
                    continue
                tiles.append(rasterio.open(dest))
        if not tiles:
            raise TerrainError("No global elevation tiles cover this survey.")
        mosaic, transform = merge(tiles)
        meta = tiles[0].meta.copy()
        for tile in tiles:
            tile.close()
        meta.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=transform,
                    crs="EPSG:4326")
        mosaic_path = tmp / "mosaic.tif"
        with rasterio.open(mosaic_path, "w", **meta) as dst:
            dst.write(mosaic)
        with rasterio.open(mosaic_path) as src:
            dst_transform, width, height = calculate_default_transform(
                src.crs, crs, src.width, src.height, *src.bounds)
            # Keep the requested survey window, with a small margin.
            kwargs = src.meta.copy()
            kwargs.update(crs=crs, transform=dst_transform, width=width, height=height)
            warped = path.with_suffix(".warp.tif")
            with rasterio.open(warped, "w", **kwargs) as dst:
                reproject(source=rasterio.band(src, 1), destination=rasterio.band(dst, 1),
                          src_transform=src.transform, src_crs=src.crs,
                          dst_transform=dst_transform, dst_crs=crs,
                          resampling=Resampling.bilinear)
        warped.replace(path)
    with rasterio.open(path) as src:
        if src.read(1, masked=True).count() < 10:
            raise TerrainError("Global elevation has no heights here")
    return path


def sample_height(path: Path, x, y) -> np.ndarray:
    """Bilinear heights at map coordinates in the raster CRS."""
    import rasterio
    from scipy.ndimage import map_coordinates

    with rasterio.open(path) as src:
        data = src.read(1, masked=True).astype("float64").filled(np.nan)
        col, row = ~src.transform * (np.asarray(x, float), np.asarray(y, float))
    data[data < -1000] = np.nan
    return map_coordinates(data, [row - 0.5, col - 0.5], order=1, cval=np.nan)

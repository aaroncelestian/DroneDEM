#!/usr/bin/env python3
"""Elevation and aerial imagery around a finished drone survey.

Google Earth imagery cannot be downloaded into DroneDEM. The public stand-in is
USGS NAIP Plus aerial photography and USGS 3DEP elevation from The National Map.
Your own elevation and imagery files can replace either layer:

    python landscape.py RUN --elevation dem.tif [more.tif ...] [--feet]
    python landscape.py RUN --imagery naip_tiles/
    python landscape.py RUN --reset elevation|imagery|both
"""

from __future__ import annotations

import argparse
import json
import os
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
CUSTOM = {"elevation": "landscape_custom_dem.tif", "imagery": "landscape_custom_image.tif"}
CUSTOM_INFO = "landscape_custom.json"
CUSTOM_CELLS = {"elevation": 4000, "imagery": 6144}
UNITS = {"m": 1.0, "ft": 0.3048, "us-ft": 1200 / 3937}
RASTER_SUFFIXES = (".tif", ".tiff", ".img", ".jp2", ".vrt", ".asc", ".dem")
TNM_DOWNLOADER = "https://apps.nationalmap.gov/downloader/"
THREEDEP_HOME = "https://www.usgs.gov/3d-elevation-program"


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
        from reference_terrain import check_usgs
        check_usgs(raw)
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
    if _covers(path, bounds, crs) and not _blank_image(path):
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
    # USGS marks ground it has no imagery for as transparent.
    rgba = np.array(Image.open(BytesIO(data)).convert("RGBA"))
    rgb = rgba[..., :3].copy()
    missing = rgba[..., 3] == 0
    if rgb.size < 12 or missing.mean() > 0.95:
        raise LandscapeError("USGS has no aerial imagery for this area. "
                             "Import your own imagery to fill the surroundings.")
    rgb[missing] = 0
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


def _blank_image(path):
    """True for a cached download of the flat fill USGS sends outside its coverage."""
    import rasterio

    with rasterio.open(path) as src:
        sample = src.read([1, 2, 3], out_shape=(3, 64, 64))
    return bool((sample == 253).mean() > 0.95)


def ensure_landscape(results, bounds, crs, log=print):
    """Cache surrounding DEM and imagery beside the survey results.

    Imported layers come first. Either path may be None when only one layer
    could be had.
    """
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    dem = custom_layer(results, "elevation", crs)
    image = custom_layer(results, "imagery", crs)
    if dem is not None:
        log(f"Using imported landscape elevation {dem.name}")
    if image is not None:
        log(f"Using imported landscape imagery {image.name}")
    if dem is None:
        try:
            dem = fetch_landscape_dem(bounds, crs, results / DEM_NAME, log=log)
        except LandscapeError as error:
            if image is None:
                raise
            log(str(error))
    if image is None:
        try:
            image = fetch_landscape_image(bounds, crs, results / IMAGE_NAME, log=log)
        except LandscapeError as error:
            log(str(error))
    return dem, image


# --------------------------------------------------------------------------
# Imported layers
# --------------------------------------------------------------------------

def custom_layer(results, kind, crs=None):
    """Path of an imported layer, or None."""
    path = Path(results) / CUSTOM[kind]
    if not path.exists():
        return None
    if crs is not None:
        import rasterio
        with rasterio.open(path) as src:
            if src.crs != rasterio.crs.CRS.from_user_input(crs):
                return None
    return path


def custom_info(results):
    """What was imported for each layer: {"elevation": {...}, "imagery": {...}}."""
    try:
        info = json.loads((Path(results) / CUSTOM_INFO).read_text())
    except (OSError, ValueError):
        info = {}
    return {kind: info.get(kind, {}) for kind in CUSTOM if custom_layer(results, kind)}


def _save_info(results, info):
    path = Path(results) / CUSTOM_INFO
    if info:
        path.write_text(json.dumps(info, indent=2))
    else:
        path.unlink(missing_ok=True)


def remove_custom(results, kind):
    """Go back to the automatic download for one layer."""
    info = custom_info(results)
    (Path(results) / CUSTOM[kind]).unlink(missing_ok=True)
    info.pop(kind, None)
    _save_info(results, info)


def _tiles(sources):
    if isinstance(sources, (str, Path)):
        sources = [sources]
    tiles = []
    for source in map(Path, sources):
        source = source.expanduser()
        if source.is_dir():
            found = sorted(p for p in source.rglob("*")
                           if p.suffix.lower() in RASTER_SUFFIXES and not p.name.startswith("."))
            if not found:
                raise LandscapeError(f"No map files were found in {source}.")
            tiles.extend(found)
        elif source.is_file():
            suffix = source.suffix.lower()
            if suffix in (".las", ".laz", ".zlas"):
                raise LandscapeError(
                    f"{source.name} is a lidar point cloud. Download the 3DEP elevation model "
                    "(DEM) GeoTIFF, or convert the point cloud to a DEM first.")
            if suffix == ".zip":
                raise LandscapeError(f"Unzip {source.name} first, then choose the files inside.")
            if suffix == ".sid":
                raise LandscapeError(
                    f"{source.name} is a MrSID file, which DroneDEM cannot read. "
                    "Choose GeoTIFF or JPEG 2000 imagery.")
            tiles.append(source)
        else:
            raise LandscapeError(f"File not found: {source}")
    if not tiles:
        raise LandscapeError("Choose at least one file.")
    return tiles


def _open(path):
    import rasterio
    from rasterio.errors import RasterioIOError

    try:
        src = rasterio.open(path)
    except RasterioIOError as error:
        raise LandscapeError(f"{Path(path).name} could not be read as a map ({error}).") from error
    if src.crs is None:
        src.close()
        raise LandscapeError(f"{Path(path).name} has no map projection, so it cannot be placed.")
    return src


def _overlaps(a, b):
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def _window(grid_bounds, transform, shape, area):
    """The part of the destination grid that one tile touches."""
    from rasterio.windows import Window, from_bounds

    west, south = max(grid_bounds[0], area[0]), max(grid_bounds[1], area[1])
    east, north = min(grid_bounds[2], area[2]), min(grid_bounds[3], area[3])
    w = from_bounds(west, south, east, north, transform)
    c0, r0 = max(0, int(w.col_off) - 1), max(0, int(w.row_off) - 1)
    c1 = min(shape[1], int(np.ceil(w.col_off + w.width)) + 1)
    r1 = min(shape[0], int(np.ceil(w.row_off + w.height)) + 1)
    return Window(c0, r0, max(1, c1 - c0), max(1, r1 - r0))


def _warp_elevation(src, transform, shape, crs, scale, coarse):
    import rasterio
    from rasterio.warp import Resampling, reproject

    if src.count >= 3 and src.dtypes[0] == "uint8":
        raise LandscapeError(f"{Path(src.name).name} looks like imagery. "
                             "Choose an elevation model here.")
    out = np.full(shape, np.nan, np.float32)
    reproject(rasterio.band(src, 1), out, src_nodata=src.nodata, dst_transform=transform,
              dst_crs=crs, dst_nodata=np.nan,
              resampling=Resampling.average if coarse else Resampling.bilinear)
    out = out * scale
    out[~np.isfinite(out) | (out < -1000) | (out > 9000)] = np.nan
    return out


def _warp_imagery(src, transform, shape, crs, coarse):
    import rasterio
    from rasterio.enums import ColorInterp
    from rasterio.warp import Resampling, reproject

    name = Path(src.name).name
    interp = list(src.colorinterp)
    resampling = Resampling.average if coarse else Resampling.bilinear
    if src.count == 1 and interp[0] == ColorInterp.palette:
        index = np.zeros(shape, src.dtypes[0])
        reproject(rasterio.band(src, 1), index, dst_transform=transform, dst_crs=crs,
                  resampling=Resampling.nearest)
        table = np.zeros((max(256, int(index.max()) + 1), 4), np.uint8)
        for key, colour in src.colormap(1).items():
            table[key] = colour
        rgba = table[index]
        seen = _footprint_mask(src, transform, shape, crs) & (rgba[..., 3] > 0)
        return np.moveaxis(rgba[..., :3], 2, 0).astype(np.float32), seen
    if src.count == 1 and src.dtypes[0] != "uint8":
        raise LandscapeError(f"{name} looks like elevation data. Choose aerial imagery here.")
    alpha = interp.index(ColorInterp.alpha) + 1 if ColorInterp.alpha in interp else None
    colour = [i + 1 for i in range(src.count) if i + 1 != alpha]
    # NAIP's fourth band is near infrared, so only the first three are used.
    bands = colour[:3] if len(colour) >= 3 else [colour[0]] * 3
    out = np.full((3, *shape), np.nan, np.float32)
    for k, band in enumerate(bands):
        if k and band == bands[0]:
            out[k] = out[0]
            continue
        reproject(rasterio.band(src, band), out[k], src_nodata=src.nodata,
                  dst_transform=transform, dst_crs=crs, dst_nodata=np.nan, resampling=resampling)
    seen = np.isfinite(out).all(axis=0)
    if alpha is not None:
        cover = np.zeros(shape, np.float32)
        reproject(rasterio.band(src, alpha), cover, dst_transform=transform, dst_crs=crs,
                  dst_nodata=0, resampling=Resampling.nearest)
        seen &= cover > 0
    elif src.nodata is None:
        seen &= np.nan_to_num(out).max(axis=0) > 0
    return out, seen


def _footprint_mask(src, transform, shape, crs):
    from rasterio.warp import Resampling, reproject

    small = (min(src.height, 512), min(src.width, 512))
    mask = src.dataset_mask(out_shape=small).astype(np.float32)
    out = np.zeros(shape, np.float32)
    reproject(mask, out, src_crs=src.crs, dst_transform=transform, dst_crs=crs,
              src_transform=src.transform * src.transform.scale(src.width / small[1],
                                                                src.height / small[0]),
              dst_nodata=0, resampling=Resampling.nearest)
    return out > 127


def _to_bytes(rgb, seen):
    """Bring 16-bit or float imagery into the 0-255 range."""
    values = rgb[:, seen]
    if values.size == 0:
        return np.zeros(rgb.shape, np.uint8)
    sample = values[:, ::max(1, values.shape[1] // 200000)]
    if sample.max() <= 1.0:
        rgb = rgb * 255.0
    elif sample.max() > 255.0:
        low, high = np.percentile(sample, [1, 99.5])
        rgb = (rgb - low) * (255.0 / max(high - low, 1e-6))
    return np.clip(np.nan_to_num(rgb), 0, 255).astype(np.uint8)


def _fill_from_automatic(results, kind, survey, crs, transform, shape, data, seen, log):
    """Fill gaps in an imported layer from the automatic download, when there is one."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    bounds = landscape_bounds(survey)
    try:
        if kind == "elevation":
            path = fetch_landscape_dem(bounds, crs, Path(results) / DEM_NAME, log=log)
        else:
            path = fetch_landscape_image(bounds, crs, Path(results) / IMAGE_NAME, log=log)
    except LandscapeError as error:
        log(f"Gaps in the imported {kind} were left open. {error}")
        return False
    with rasterio.open(path) as src:
        if kind == "elevation":
            fill = np.full(shape, np.nan, np.float32)
            reproject(rasterio.band(src, 1), fill, dst_transform=transform, dst_crs=crs,
                      dst_nodata=np.nan, resampling=Resampling.bilinear)
            fill[(fill < -1000) | (fill > 9000)] = np.nan
            both = seen & np.isfinite(fill)
            if both.sum() > 100:
                fill += float(np.median(data[both] - fill[both]))
            gap = ~seen & np.isfinite(fill)
            data[gap] = fill[gap]
        else:
            fill = np.zeros((3, *shape), np.uint8)
            reproject(rasterio.band(src, [1, 2, 3]), fill, dst_transform=transform, dst_crs=crs,
                      resampling=Resampling.bilinear)
            gap = ~seen & (fill.max(axis=0) > 0)
            data[:, gap] = fill[:, gap]
    seen |= gap
    return bool(gap.any())


def import_layer(results, kind, sources, survey, crs, units="m", log=print):
    """Store the user's own elevation or imagery for the land around a survey.

    `sources` is a file, a folder of tiles, or a list of them. `survey` is the
    survey bounds in `crs`. Returns a description of what was stored.
    """
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds
    from rasterio.windows import transform as window_transform

    if kind not in CUSTOM:
        raise ValueError(kind)
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    bounds = landscape_bounds(survey)
    west, south, east, north = bounds

    tiles = []
    for path in _tiles(sources):
        with _open(path) as src:
            area = transform_bounds(src.crs, crs, *src.bounds, densify_pts=21)
            if _overlaps(area, bounds):
                native = (area[2] - area[0]) / max(src.width, 1)
                tiles.append((native, path, area))
    if not tiles:
        raise LandscapeError(f"This {kind} does not cover the area around the survey. "
                             "Check that the files are for the same location.")
    # Coarse tiles go down first so finer ones end up on top.
    tiles.sort(key=lambda tile: -tile[0])
    span = max(east - west, north - south)
    cell = max(min(tile[0] for tile in tiles), span / CUSTOM_CELLS[kind], 0.25)
    shape = (max(2, round((north - south) / cell)), max(2, round((east - west) / cell)))
    transform = from_origin(west, north, cell, cell)
    data = (np.full(shape, np.nan, np.float32) if kind == "elevation"
            else np.zeros((3, *shape), np.uint8))
    seen = np.zeros(shape, bool)

    for number, (native, path, area) in enumerate(tiles, 1):
        log(f"Reading {path.name} ({number} of {len(tiles)})")
        window = _window(bounds, transform, shape, area)
        part = (int(window.height), int(window.width))
        where = window_transform(window, transform)
        rows = slice(int(window.row_off), int(window.row_off + window.height))
        cols = slice(int(window.col_off), int(window.col_off + window.width))
        coarse = native < cell * 0.7
        with _open(path) as src:
            if kind == "elevation":
                piece = _warp_elevation(src, where, part, crs, UNITS[units], coarse)
                have = np.isfinite(piece)
                data[rows, cols][have] = piece[have]
            else:
                piece, have = _warp_imagery(src, where, part, crs, coarse)
                if src.dtypes[0] == "uint8":
                    piece = np.clip(np.nan_to_num(piece), 0, 255).astype(np.uint8)
                else:
                    piece = _to_bytes(piece, have)
                data[:, rows, cols][:, have] = piece[:, have]
            seen[rows, cols] |= have
    coverage = float(seen.mean())
    if seen.sum() < 100:
        raise LandscapeError(f"These files hold no {kind} around the survey.")

    filled = False
    if coverage < 0.98:
        log(f"The imported {kind} covers {coverage:.0%} of the surroundings. Filling the gaps...")
        filled = _fill_from_automatic(results, kind, survey, crs, transform, shape, data, seen, log)

    target = results / CUSTOM[kind]
    temp = target.with_suffix(".part.tif")
    profile = dict(driver="GTiff", height=shape[0], width=shape[1], crs=crs,
                   transform=transform, compress="deflate", tiled=True)
    if kind == "elevation":
        with rasterio.open(temp, "w", count=1, dtype="float32", nodata=np.nan, **profile) as dst:
            dst.write(data, 1)
    else:
        from rasterio.enums import ColorInterp
        with rasterio.open(temp, "w", count=4, dtype="uint8", photometric="RGB", **profile) as dst:
            dst.write(data, [1, 2, 3])
            dst.write((seen * 255).astype(np.uint8), 4)
            dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue,
                               ColorInterp.alpha]
    os.replace(temp, target)

    names = [path.name for _, path, _ in tiles]
    entry = {"files": names, "cell_m": round(float(cell), 2),
             "coverage": round(coverage, 3), "gaps_filled": filled}
    if kind == "elevation":
        entry["units"] = units
    info = custom_info(results)
    info[kind] = entry
    _save_info(results, info)
    log(f"Imported {kind} at {cell:.2f} m per pixel, covering {coverage:.0%} of the surroundings")
    return entry


def describe(results, kind):
    """One line saying where a surrounding layer comes from."""
    entry = custom_info(results).get(kind)
    if entry is None:
        return ("Automatic: USGS 3DEP, or Copernicus outside the US" if kind == "elevation"
                else "Automatic: USGS NAIP aerial imagery (US only)")
    files = entry.get("files") or [CUSTOM[kind]]
    name = files[0] if len(files) == 1 else f"{files[0]} and {len(files) - 1} more"
    text = f"Imported: {name}"
    if "cell_m" in entry:
        text += f", {entry['cell_m']:g} m per pixel"
    coverage = entry.get("coverage", 1.0)
    if coverage < 0.98:
        text += f", covers {coverage:.0%}"
        text += " (gaps filled automatically)" if entry.get("gaps_filled") else " (gaps left open)"
    return text


def main():
    import rasterio
    from flythrough import sources

    parser = argparse.ArgumentParser(description="Import elevation and imagery around a survey.")
    parser.add_argument("run", type=Path, help="finished reconstruction run folder")
    parser.add_argument("--elevation", nargs="+", type=Path, help="DEM files or folders of tiles")
    parser.add_argument("--imagery", nargs="+", type=Path, help="imagery files or folders of tiles")
    parser.add_argument("--feet", action="store_true", help="imported heights are in feet")
    parser.add_argument("--reset", choices=["elevation", "imagery", "both"],
                        help="go back to the automatic download")
    args = parser.parse_args()
    run = args.run.expanduser()
    results = run / "results"
    found = sources(run)
    base = found["dtm"] or found["dsm"]
    if base is None:
        parser.error(f"No DEM was found in {results}.")
    with rasterio.open(base) as src:
        survey, crs = tuple(src.bounds), src.crs
    try:
        for kind in CUSTOM:
            if args.reset in (kind, "both"):
                remove_custom(results, kind)
            chosen = getattr(args, kind)
            if chosen:
                import_layer(results, kind, chosen, survey, crs, "ft" if args.feet else "m")
    except LandscapeError as error:
        parser.error(str(error))
    for kind in CUSTOM:
        print(f"{kind}: {describe(results, kind)}")


if __name__ == "__main__":
    main()

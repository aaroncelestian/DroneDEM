#!/usr/bin/env python3
"""
Turn a dense point cloud and solved cameras into a DSM, a DTM and an orthomosaic.

Point and camera coordinates are local metres; `offset` moves them to the map projection.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.fill import fillnodata
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy import ndimage

NODATA = -9999.0
CHUNK = 5_000_000
PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1",
             "char": "i1", "short": "<i2", "ushort": "<u2", "int": "<i4", "int32": "<i4",
             "uint": "<u4", "uint32": "<u4"}


def _row_starts(raw, lists, tail, count):
    """Byte offset of every point when points hold variable-length lists."""
    starts = np.empty(count, np.int64)
    position = 0
    for row in range(count):
        starts[row] = position
        for index in range(len(lists)):
            position += lists[index, 0]  # fixed bytes before this list
            position += 1 + int(raw[position]) * lists[index, 1]
        position += tail
    return starts


def read_points(path):
    """Read x, y, z of every point in a binary PLY file as an (n, 3) float32 array."""
    with open(path, "rb") as handle:
        count, in_vertex, fixed, lists, where = 0, False, 0, [], {}
        while True:
            words = handle.readline().decode("ascii").split()
            if not words:
                raise ValueError(f"{path} is not a readable PLY file")
            if words[0] == "format" and words[1] != "binary_little_endian":
                raise ValueError(f"{path} is {words[1]}, expected binary_little_endian")
            if words[0] == "element":
                in_vertex = words[1] == "vertex"
                if in_vertex:
                    count = int(words[2])
            elif words[0] == "property" and in_vertex:
                if words[1] == "list":
                    if np.dtype(PLY_TYPES[words[2]]).itemsize != 1:
                        raise ValueError(f"{path} has an unsupported list type")
                    lists.append((fixed, np.dtype(PLY_TYPES[words[3]]).itemsize))
                    fixed = 0
                else:
                    if words[2] in "xyz":
                        if lists:
                            raise ValueError(f"{path} stores coordinates after a list")
                        where[words[2]] = (fixed, PLY_TYPES[words[1]])
                    fixed += np.dtype(PLY_TYPES[words[1]]).itemsize
            elif words[0] == "end_header":
                break
        start = handle.tell()
    raw = np.memmap(path, dtype="u1", mode="r", offset=start)
    if lists:
        from numba import njit
        starts = njit(_row_starts)(raw, np.array(lists, np.int64), fixed, count)
    else:
        starts = np.arange(count, dtype=np.int64) * fixed
    points = np.empty((count, 3), "float32")
    for axis, name in enumerate("xyz"):
        shift, kind = where[name]
        size = np.dtype(kind).itemsize
        for low in range(0, count, CHUNK):
            rows = starts[low:low + CHUNK, None] + shift + np.arange(size)
            points[low:low + CHUNK, axis] = raw[rows].reshape(-1).view(kind)
    return points


def write_dem(path, data, west, north, resolution, crs):
    out = np.where(np.isfinite(data), data, NODATA).astype("float32")
    with rasterio.open(path, "w", driver="GTiff", width=out.shape[1], height=out.shape[0],
                       count=1, dtype="float32", crs=crs, nodata=NODATA, tiled=True,
                       transform=from_origin(west, north, resolution, resolution),
                       compress="deflate", predictor=3, BIGTIFF="IF_SAFER") as dst:
        dst.write(out, 1)


def _fill(data, distance_cells):
    """Interpolate empty cells that have data within the given distance."""
    valid = np.isfinite(data)
    filled = fillnodata(np.where(valid, data, NODATA).astype("float32"), mask=valid,
                        max_search_distance=distance_cells, smoothing_iterations=0)
    return np.where(filled == NODATA, np.nan, filled)


def grid_points(points, bounds, z_range, resolution):
    """Grid the cloud. Returns the upper and lower surface and the point count per cell.

    Upper is the mean of the points at or above each cell's mean height, lower the mean of
    those at or below it, so neither follows a single stray point.
    """
    west, south, east, north = bounds
    width = int(np.ceil((east - west) / resolution))
    height = int(np.ceil((north - south) / resolution))
    cells = width * height

    def chunks():
        for start in range(0, len(points), CHUNK):
            part = points[start:start + CHUNK]
            x, y, z = part.astype("float64").T
            col = np.floor((x - west) / resolution).astype("int64")
            row = np.floor((north - y) / resolution).astype("int64")
            keep = ((col >= 0) & (col < width) & (row >= 0) & (row < height)
                    & (z > z_range[0]) & (z < z_range[1]))
            yield row[keep] * width + col[keep], z[keep]

    count, total = np.zeros(cells), np.zeros(cells)
    for cell, z in chunks():
        count += np.bincount(cell, minlength=cells)
        total += np.bincount(cell, z, minlength=cells)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
        surfaces = []
        for sign in (1, -1):
            n, t = np.zeros(cells), np.zeros(cells)
            for cell, z in chunks():
                keep = sign * (z - mean[cell]) >= -1e-6
                n += np.bincount(cell[keep], minlength=cells)
                t += np.bincount(cell[keep], z[keep], minlength=cells)
            surfaces.append((t / n).reshape(height, width))
    return surfaces[0], surfaces[1], count.reshape(height, width)


def remove_spikes(surface, limit=3.0):
    """Drop isolated cells that stand far from the median of their neighbours."""
    filled = _fill(surface, 10)
    filled = np.where(np.isfinite(filled), filled, np.nanmedian(surface))
    middle = ndimage.median_filter(filled, size=5)
    return np.where(np.abs(surface - middle) > limit, np.nan, surface)


def remove_islands(surface, resolution, smallest=100.0):
    """Drop patches under `smallest` square metres that touch nothing else."""
    labels, count = ndimage.label(np.isfinite(surface), structure=np.ones((3, 3)))
    if count < 2:
        return surface
    small = np.bincount(labels.ravel()) * resolution ** 2 < smallest
    small[0] = False
    return np.where(small[labels], np.nan, surface)


def ground_filter(lower, resolution, cell=0.5, max_radius=12.0, slope=0.25, tolerance=0.4):
    """Bare-earth surface by progressive morphological opening (the idea behind SMRF).

    Objects narrower than twice max_radius that rise faster than `slope` are removed.
    Returns the terrain and its cell size.
    """
    factor = max(1, int(round(cell / resolution)))
    rows, cols = (int(np.ceil(n / factor)) for n in lower.shape)
    padded = np.full((rows * factor, cols * factor), np.inf)
    padded[:lower.shape[0], :lower.shape[1]] = np.where(np.isfinite(lower), lower, np.inf)
    lowest = padded.reshape(rows, factor, cols, factor).min(axis=(1, 3))
    known = np.isfinite(lowest)
    size = factor * resolution

    nearest = ndimage.distance_transform_edt(~known, return_distances=False,
                                             return_indices=True)
    surface = lowest[tuple(nearest)]
    # Stray points below the ground would drag the opening down with them
    middle = ndimage.median_filter(surface, size=5)
    surface = np.where(surface < middle - 1.0, middle, surface)

    objects = np.zeros_like(known)
    current = surface
    for radius in range(1, int(max_radius / size) + 1):
        opened = ndimage.grey_opening(current, size=(2 * radius + 1, 2 * radius + 1))
        objects |= current - opened > slope * radius * size
        current = opened
    ground = np.where(known & ~objects, surface, np.nan)
    rough = ndimage.median_filter(_nearest_fill(ground), size=9)
    ground[np.abs(ground - rough) > tolerance + slope * size * 4] = np.nan

    terrain = _fill(ground, int(40 / size))
    footprint = ndimage.binary_closing(np.pad(known, 10), iterations=6)[10:-10, 10:-10]
    smooth = ndimage.gaussian_filter(_nearest_fill(terrain), 1.0)
    return np.where(footprint & np.isfinite(terrain), smooth, np.nan), size


def _nearest_fill(data):
    index = ndimage.distance_transform_edt(~np.isfinite(data), return_distances=False,
                                           return_indices=True)
    return data[tuple(index)]


def make_dems(ply, cameras, offset, crs, ground_z, dsm_path, dtm_path, resolution=0.10,
              margin=50.0, log=print, dtm_cell=0.5, bounds=None):
    """Write the DSM and DTM GeoTIFFs."""
    points = read_points(ply)
    centers = np.array([c["center"] for c in cameras.values()])
    # Snap the grid to whole metres so products from different runs line up
    if bounds is None:
        low = np.floor(centers[:, :2].min(axis=0) - margin)
        high = np.ceil(centers[:, :2].max(axis=0) + margin)
    else:
        low = np.floor(np.asarray(bounds[:2], dtype="float64"))
        high = np.ceil(np.asarray(bounds[2:], dtype="float64"))
    ceiling = float(np.median(centers[:, 2])) - 5.0
    log(f"Gridding {len(points):,} points at {resolution * 100:.0f} cm")
    upper, lower, _ = grid_points(points, (low[0], low[1], high[0], high[1]),
                                  (ground_z - 80.0, ceiling), resolution)
    dsm = _fill(remove_spikes(upper), int(round(1.0 / resolution)))
    dsm = remove_islands(dsm, resolution)
    lower[~np.isfinite(dsm)] = np.nan
    west, north = low[0] + offset[0], high[1] + offset[1]
    write_dem(dsm_path, dsm + offset[2], west, north, resolution, crs)
    log("Filtering vegetation and structures for the DTM")
    terrain, size = ground_filter(remove_spikes(lower), resolution, cell=dtm_cell)
    write_dem(dtm_path, terrain + offset[2], west, north, size, crs)


def gaps_to_fill(known, cell, bridge=15.0):
    """Holes enclosed by data, plus slots up to twice `bridge` metres wide at the edges."""
    pad = int(np.ceil(bridge / cell)) + 2
    padded = np.pad(known, pad)
    grown = ndimage.distance_transform_edt(~padded) * cell <= bridge
    closed = ndimage.distance_transform_edt(np.pad(grown, 1, constant_values=False))[1:-1, 1:-1]
    closed = (closed * cell > bridge) | padded
    return ndimage.binary_fill_holes(closed)[pad:-pad, pad:-pad] & ~known


def interpolate_gaps(values, gaps):
    """Fill `gaps` with the smoothest surface that meets the known cells around them."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve

    number = np.full(values.shape, -1)
    number[gaps] = np.arange(gaps.sum())
    rows, cols = np.nonzero(gaps)
    unknown = len(rows)
    total, right = np.zeros(unknown), np.zeros(unknown)
    links = []
    for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        r, c = rows + dr, cols + dc
        inside = (r >= 0) & (c >= 0) & (r < values.shape[0]) & (c < values.shape[1])
        me = np.flatnonzero(inside)
        r, c = r[inside], c[inside]
        other = gaps[r, c]
        fixed = ~other & np.isfinite(values[r, c])
        links.append((me[other], number[r[other], c[other]]))
        np.add.at(right, me[fixed], values[r[fixed], c[fixed]])
        np.add.at(total, me[fixed], 1)
        np.add.at(total, me[other], 1)
    i, j = (np.concatenate(k) for k in zip(*links))
    matrix = diags(total) - coo_matrix((np.ones(len(i)), (i, j)), (unknown, unknown))
    out = values.copy()
    out[gaps] = spsolve(matrix.tocsc(), right)
    return out


def _coarse(data, factor):
    rows, cols = (int(np.ceil(n / factor)) for n in data.shape)
    padded = np.full((rows * factor, cols * factor), np.nan, "float32")
    padded[:data.shape[0], :data.shape[1]] = data
    blocks = padded.reshape(rows, factor, cols, factor)
    count = np.isfinite(blocks).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count >= factor * factor / 2,
                        np.nansum(blocks, axis=(1, 3), dtype="float64") / count, np.nan)


def _terrain_at(terrain, x, y):
    with rasterio.open(terrain) as src:
        heights = src.read(1).astype("float32")
        col, row = ~src.transform * (np.asarray(x, float), np.asarray(y, float))
    heights[heights < -1000] = np.nan
    return ndimage.map_coordinates(heights, [row - 0.5, col - 0.5], order=1, cval=np.nan)


def fill_dem(source, target, mask_path=None, terrain=None, step=1.0, log=print):
    """Write a copy of a DEM with its gaps estimated, and optionally a map of filled cells.

    With known terrain, the difference from it is interpolated and added back, so banks and
    slopes inside a gap keep their shape. Without it, heights are interpolated directly.
    """
    with rasterio.open(source) as src:
        dem = src.read(1, masked=True).astype("float32").filled(np.nan)
        crs, cell, bounds = src.crs, src.res[0], src.bounds
    factor = max(1, int(round(step / cell)))
    size = factor * cell
    coarse = _coarse(dem, factor)
    x = bounds.left + (np.arange(coarse.shape[1]) + 0.5) * size
    y = bounds.top - (np.arange(coarse.shape[0]) + 0.5) * size
    base = np.zeros_like(coarse)
    if terrain is not None:
        gx, gy = np.meshgrid(x, y)
        base = _terrain_at(terrain, gx.ravel(), gy.ravel()).reshape(gx.shape)
        base = np.where(np.isfinite(base), base, np.nan)
    known = np.isfinite(coarse) & np.isfinite(base)
    gaps = gaps_to_fill(known, size) & np.isfinite(base)
    offset = np.where(known, coarse - base, np.nan)
    offset = np.where(known, ndimage.median_filter(_nearest_fill(offset), size=5), np.nan)
    estimate = _nearest_fill(interpolate_gaps(offset, gaps) + base).astype("float32")

    filled = np.zeros(dem.shape, "uint8")
    region = gaps | known
    for top in range(0, dem.shape[0], 1000):
        part = dem[top:top + 1000]
        rows, cols = np.nonzero(~np.isfinite(part))
        inside = region[(rows + top) // factor, cols // factor]
        rows, cols = rows[inside], cols[inside]
        spot = [(rows + top + 0.5) / factor - 0.5, (cols + 0.5) / factor - 0.5]
        part[rows, cols] = ndimage.map_coordinates(estimate, spot, order=1, mode="nearest")
        filled[rows + top, cols] = 1
    write_dem(target, dem, bounds.left, bounds.top, cell, crs)
    if mask_path is not None:
        with rasterio.open(mask_path, "w", driver="GTiff", width=dem.shape[1],
                           height=dem.shape[0], count=1, dtype="uint8", crs=crs, tiled=True,
                           transform=from_origin(bounds.left, bounds.top, cell, cell),
                           compress="deflate") as dst:
            dst.write(filled, 1)
    share = filled.sum() / max(np.isfinite(dem).sum(), 1)
    log(f"{Path(target).name}: {filled.sum() * cell * cell / 1e4:.1f} ha estimated "
        f"({share:.1%} of the map)")


def make_orthomosaic(images, cameras, offset, dsm_path, out_path, resolution=0.05,
                     blend=3.0, tile=1024, workers=8, log=print,
                     progress=lambda done, total: None, should_stop=lambda: False):
    """Project each ground pixel into the photo taken most nearly overhead.

    Neighbouring photos fade into each other over about `blend` metres.
    """
    with rasterio.open(dsm_path) as src:
        dsm = src.read(1, masked=True).astype("float32").filled(np.nan) - offset[2]
        crs, cell, bounds = src.crs, src.res[0], src.bounds
    known = np.isfinite(dsm)
    reach = int(round(2.0 / cell))
    distance = ndimage.distance_transform_edt(~known)
    footprint = (distance <= reach).astype("uint8")
    # Sharp edges in the DSM tear the image, so drape the photos over a smoother surface
    surface = cv2.GaussianBlur(_nearest_fill(dsm), (0, 0), 0.5 / cell)
    west, north = bounds.left - offset[0], bounds.top - offset[1]
    width = int((bounds.right - bounds.left) / resolution)
    height = int((bounds.top - bounds.bottom) / resolution)

    names = sorted(cameras)
    centers = np.array([cameras[n]["center"] for n in names])
    rotations = [np.array(cameras[n]["rotation"]) for n in names]
    first = cameras[names[0]]
    ground = float(np.nanmedian(dsm))
    view = 0.5 * np.hypot(*first["size"]) / first["k"][0] * (
        float(np.median(centers[:, 2])) - ground) * 1.5

    @lru_cache(maxsize=96)
    def photo(name):
        image = cv2.imread(str(Path(images) / name))
        if image is None:
            raise RuntimeError(f"Could not read {Path(images) / name}")
        return image

    write_lock = threading.Lock()
    profile = dict(driver="GTiff", width=width, height=height, count=3, dtype="uint8", crs=crs,
                   transform=from_origin(bounds.left, bounds.top, resolution, resolution),
                   tiled=True, blockxsize=512, blockysize=512, compress="jpeg",
                   photometric="ycbcr", jpeg_quality=92, BIGTIFF="IF_SAFER")

    def render(window):
        if should_stop():
            return
        rows, cols = window.height, window.width
        x = west + (window.col_off + np.arange(cols) + 0.5) * resolution
        y = north - (window.row_off + np.arange(rows) + 0.5) * resolution
        gx, gy = np.meshgrid(x.astype("float32"), y.astype("float32"))
        map_x, map_y = (gx - west) / cell - 0.5, (north - gy) / cell - 0.5
        inside = cv2.remap(footprint, map_x, map_y, cv2.INTER_NEAREST) > 0
        if not inside.any():
            return
        gz = cv2.remap(surface, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        middle = np.array([x.mean(), y.mean()])
        near = np.hypot(*(centers[:, :2] - middle).T) < view + 0.75 * tile * resolution
        nearest = np.full((rows, cols), np.inf, "float32")
        seen = []
        for index in np.flatnonzero(near):
            r, c = rotations[index], centers[index]
            camera = cameras[names[index]]
            fx, fy, cx, cy = camera["k"]
            dx, dy, dz = gx - c[0], gy - c[1], gz - c[2]
            depth = r[2, 0] * dx + r[2, 1] * dy + r[2, 2] * dz
            with np.errstate(divide="ignore", invalid="ignore"):
                u = fx * (r[0, 0] * dx + r[0, 1] * dy + r[0, 2] * dz) / depth + cx - 0.5
                v = fy * (r[1, 0] * dx + r[1, 1] * dy + r[1, 2] * dz) / depth + cy - 0.5
            w, h = camera["size"]
            valid = inside & (depth > 1) & (u > 4) & (v > 4) & (u < w - 5) & (v < h - 5)
            if not valid.any():
                continue
            away = np.where(valid, np.hypot(dx, dy), np.inf).astype("float32")
            nearest = np.minimum(nearest, away)
            seen.append((names[index], u.astype("float32"), v.astype("float32"), away))
        if not seen:
            return
        total = np.zeros((rows, cols), "float32")
        color = np.zeros((rows, cols, 3), "float32")
        for name, u, v, away in seen:
            with np.errstate(invalid="ignore"):
                extra = np.where(np.isfinite(away), away - nearest, np.inf)
            weight = np.where(extra < blend, 1 - extra / blend, 0).astype("float32")
            if not weight.any():
                continue
            sample = cv2.remap(photo(name), u, v, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            color += sample * weight[..., None]
            total += weight
        done = total > 0
        color[done] /= total[done][:, None]
        rgb = np.clip(color + 0.5, 0, 255).astype("uint8")[..., ::-1].transpose(2, 0, 1)
        with write_lock:
            dst.write(rgb, window=window)
            dst.write_mask(done, window=window)

    windows = [Window(col, row, min(tile, width - col), min(tile, height - row))
               for row in range(0, height, tile) for col in range(0, width, tile)]
    log(f"Orthomosaic {width} x {height} px from {len(names)} photos")
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True, GDAL_NUM_THREADS="ALL_CPUS"):
        with rasterio.open(out_path, "w", **profile) as dst:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for done, _ in enumerate(pool.map(render, windows), 1):
                    progress(done, len(windows))
        if should_stop():
            return
        with rasterio.open(out_path, "r+") as dst:
            dst.build_overviews([2, 4, 8, 16, 32], rasterio.enums.Resampling.average)

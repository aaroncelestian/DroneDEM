#!/usr/bin/env python3
"""
Make fly-through videos of a finished run's orthomosaic and DEM.

Usage: python flythrough.py [run folder] [--seconds 24] [--size 1920x1080] [--out folder]
       (default: ~/DroneDEM_runs/full)

The camera path, height exaggeration and framing are chosen from the survey itself,
unless results/flythrough_path.json holds manual shots from the Fly-through tab.
The camera banks gently into turns; --no-bank keeps it level.
Both videos follow the same path, so they can be compared side by side.

A run writes to <run folder>/products:
  flythrough_orthomosaic.mp4   the orthomosaic draped over the surface model
  flythrough_dem.mp4           the bare-ground model with colour hillshade
  flythrough_*.jpg             a still from each video
"""

import argparse
import datetime
import json
import math
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib_config  # noqa: F401
import cv2
import numpy as np
import rasterio
from matplotlib.colors import LightSource
from numba import njit, prange
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import (binary_erosion, binary_fill_holes,
                           distance_transform_edt, gaussian_filter,
                           gaussian_filter1d, label, map_coordinates, maximum_filter,
                           maximum_filter1d)

from map_export import _hillshade_rgb
from surface_products import _nearest_fill

GEOMETRY_CELLS = 1600     # longest side of the terrain grid
TEXTURE_CELLS = 4096      # longest side of the imagery draped on it
IMPORTED_TEXTURE_CELLS = 6144  # longest side of the texture when an imported layer is used
MAX_SURVEY_CELLS = 20000  # longest side of the movie survey texture
MARGIN = 0.6              # surrounding ground added on each side, as a share of the survey
LANDSCAPE_MARGIN = 1.5    # wider surround when USGS lidar and imagery fill the gaps
PATH_FILE = "flythrough_path.json"
FPS = 30
FOV = 58.0                # horizontal field of view in degrees
MAX_BANK = 45.0           # steepest bank a shot can hold, in degrees
AUTO_BANK = 14.0          # steepest bank added automatically in turns, in degrees
MOVIE_SIZE = (1920, 1080)
HIGH_SIZE = (7680, 4320)  # 8K, the largest even frame the encoder writes here
SKY_TOP = np.array([92, 138, 190], np.float32)
SKY_HORIZON = np.array([214, 224, 232], np.float32)
GROUND = np.array([176, 172, 162], np.float32)


class Stopped(Exception):
    """The user stopped the fly-through."""


# --------------------------------------------------------------------------
# Reading the survey
# --------------------------------------------------------------------------

def _first(folder, *names):
    for name in names:
        path = folder / name
        if path.exists():
            return path
    return None


def sources(run, filled=True):
    """The rasters a fly-through can use from a run folder.

    Filled maps are the default. Gap-filled DEMs are written during the build.
    The cleaned orthomosaic is used when it exists; otherwise the generated
    orthomosaic is kept, and the fly-through still fills small interior holes.
    """
    results = Path(run) / "results"
    if filled:
        ortho = _first(results, "orthomosaic_clean.tif", "orthomosaic.tif")
        dsm = _first(results, "dsm_filled.tif", "dsm.tif")
        dtm = _first(results, "dtm_filled.tif", "dtm.tif")
    else:
        ortho = _first(results, "orthomosaic.tif", "orthomosaic_clean.tif")
        dsm = _first(results, "dsm.tif", "dsm_filled.tif")
        dtm = _first(results, "dtm.tif", "dtm_filled.tif")
    return {
        "dsm": dsm,
        "dtm": dtm,
        "ortho": ortho,
        "reference": _first(results, "reference_terrain.tif", "usgs_terrain.tif"),
    }


def _reduced(path, longest):
    """Read a raster at no more than `longest` cells across."""
    with rasterio.open(path) as src:
        scale = min(1.0, longest / max(src.width, src.height))
        height, width = max(2, round(src.height * scale)), max(2, round(src.width * scale))
        data = src.read(out_shape=(src.count, height, width), resampling=Resampling.average,
                        masked=True)
        transform = src.transform * src.transform.scale(src.width / width, src.height / height)
        return data, transform, src.crs


def _onto(data, transform, crs, grid, nodata=np.nan):
    """Place a reduced raster on the shared fly-through grid."""
    values = np.ma.filled(data.astype(np.float32), nodata)
    out = np.full((values.shape[0], *grid["shape"]), nodata, np.float32)
    reproject(values, out, src_transform=transform, src_crs=crs, src_nodata=nodata,
              dst_transform=grid["transform"], dst_crs=grid["crs"], dst_nodata=nodata,
              resampling=Resampling.bilinear)
    return out


def _heights(path, grid):
    data, transform, crs = _reduced(path, max(grid["shape"]) * 2)
    z = _onto(data[:1], transform, crs, grid)[0]
    z[(z < -1000) | (z > 10000)] = np.nan
    return z


def _imagery(path, grid):
    with rasterio.open(path) as src:
        scale = min(1.0, max(grid["shape"]) / max(src.width, src.height))
        height, width = max(2, round(src.height * scale)), max(2, round(src.width * scale))
        bands = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
        rgb = src.read(bands, out_shape=(3, height, width), resampling=Resampling.average)
        if src.count >= 4:
            alpha = src.read(4, out_shape=(height, width), resampling=Resampling.average)
            known = alpha > 0.9 * alpha.max()
        else:
            known = rgb.max(axis=0) > 0
        transform = src.transform * src.transform.scale(src.width / width, src.height / height)
        crs = src.crs
    rgb = rgb.astype(np.float32)
    if rgb.max() > 255:
        rgb *= 255.0 / np.percentile(rgb[:, known], 99.5) if known.any() else 1.0
    known = binary_erosion(known, iterations=2)
    masked = np.ma.masked_array(rgb, mask=np.broadcast_to(~known, rgb.shape))
    placed = _onto(masked, transform, crs, grid)
    valid = np.isfinite(placed[0])
    return np.nan_to_num(np.moveaxis(placed, 0, -1)), valid


def _grid(path, longest, margin=MARGIN):
    with rasterio.open(path) as src:
        left, bottom, right, top = src.bounds
        crs = src.crs
    span = max(right - left, top - bottom)
    pad = margin * span
    west, north = left - pad, top + pad
    width_m, height_m = right - left + 2 * pad, top - bottom + 2 * pad
    cell = max(width_m, height_m) / longest
    shape = (max(2, round(height_m / cell)), max(2, round(width_m / cell)))
    return {"shape": shape, "cell": cell, "crs": crs, "transform": from_origin(west, north, cell, cell),
            "width": shape[1] * cell, "height": shape[0] * cell,
            "west": west, "south": north - shape[0] * cell,
            "east": west + shape[1] * cell, "north": north,
            "survey": (left, bottom, right, top)}


def _texture_grid(path, longest):
    return _grid(path, longest, margin=0.0)


def _grid_gsd(path, gsd, margin=0.0):
    """A fly-through grid with a chosen ground sample distance."""
    with rasterio.open(path) as src:
        left, bottom, right, top = src.bounds
        crs = src.crs
    span = max(right - left, top - bottom)
    pad = margin * span
    west, north = left - pad, top + pad
    width_m, height_m = right - left + 2 * pad, top - bottom + 2 * pad
    cell = float(gsd)
    shape = (max(2, round(height_m / cell)), max(2, round(width_m / cell)))
    return {"shape": shape, "cell": cell, "crs": crs, "transform": from_origin(west, north, cell, cell),
            "width": shape[1] * cell, "height": shape[0] * cell,
            "west": west, "south": north - shape[0] * cell,
            "east": west + shape[1] * cell, "north": north,
            "survey": (left, bottom, right, top)}


def _survey_gsd(path, survey_span):
    """Native product GSD, coarsened only when the survey would exceed the movie texture cap."""
    with rasterio.open(path) as src:
        native = abs(float(src.transform.a))
    gsd = max(native, 1e-3)
    if survey_span / gsd > MAX_SURVEY_CELLS:
        gsd = survey_span / MAX_SURVEY_CELLS
    return gsd


def _placement(grid, texture_grid):
    """Where the texture sits on the terrain grid, in terrain cells."""
    t, u = grid["transform"], texture_grid["transform"]
    cell = grid["cell"]
    return np.array([(u.c - t.c) / cell, (t.f - u.f) / cell,
                     texture_grid["width"] / cell, texture_grid["height"] / cell], np.float64)


def _on_texture(array, grid, texture_grid):
    """Resample a terrain-grid array onto the texture grid."""
    left, top, width, height = _placement(grid, texture_grid)
    rows, cols = texture_grid["shape"]
    sx, sy = width / cols, height / rows
    matrix = np.array([[sx, 0, left + sx / 2 - 0.5], [0, sy, top + sy / 2 - 0.5]], np.float32)
    return cv2.warpAffine(np.asarray(array, np.float32), matrix, (cols, rows),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _blur(array, sigma):
    """Gaussian blur, done on a reduced copy when the blur is wide."""
    if sigma <= 6:
        return gaussian_filter(array, sigma)
    factor = int(sigma // 3)
    shape = (max(2, array.shape[0] // factor), max(2, array.shape[1] // factor))
    small = cv2.resize(np.asarray(array, np.float32), shape[::-1], interpolation=cv2.INTER_AREA)
    return _resize(gaussian_filter(small, sigma / factor), array.shape)


def _clean_mask(valid):
    """Drop stray specks of surface outside the main survey."""
    parts, count = label(valid)
    if count <= 1:
        return valid
    sizes = np.bincount(parts.ravel())
    sizes[0] = 0
    keep = sizes >= max(20, 0.002 * sizes.max())
    return keep[parts]


def _fill_surface(z, valid, reference, imported=False):
    """Extend the measured surface into a continuous surrounding terrain."""
    measured = np.where(valid, z, np.nan)
    size = max(z.shape) / (1 + 2 * MARGIN)
    distance = distance_transform_edt(~valid)
    shared = np.isfinite(reference[valid]).mean() if reference is not None else 0.0
    if shared > 0.5 or (imported and reference is not None and np.isfinite(reference).any()):
        ref = _nearest_fill(reference)
        if shared > 0.02:
            offset = np.where(valid & np.isfinite(reference), measured - ref, np.nan)
            offset = _blur(_nearest_fill(offset), size / 25)
        else:
            offset = 0.0
        background = ref + offset
        # Away from the survey, settle into a smooth plain so the reference's edges vanish.
        plain = _blur(background, size / 10)
        calm = _smoothstep(distance / (size / 12))
        known = np.isfinite(reference)
        if not known.all():
            calm = np.maximum(calm, 1 - _smoothstep(distance_transform_edt(known) / (size / 15)))
        background = background * (1 - calm) + plain * calm
    else:
        background = _blur(_nearest_fill(measured), size / 15)
    edge = _nearest_fill(measured)
    soft = _smoothstep(distance / max(2.0, size / 100))
    edge = edge * (1 - soft) + _blur(edge, max(1.0, size / 100)) * soft
    blend = _smoothstep(distance / (size / 40))
    surface = np.where(valid, measured, edge * (1 - blend) + background * blend)
    return surface.astype(np.float32)


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def exaggeration_for(relief, span):
    """Lift flat surveys so their landforms read in 3D."""
    if relief <= 0 or span <= 0:
        return 1.0
    wanted = 0.045 * span / relief
    return float(np.clip(round(wanted * 2) / 2, 1.0, 4.0))


# --------------------------------------------------------------------------
# Textures
# --------------------------------------------------------------------------

def _resize(array, shape):
    return cv2.resize(array, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def _shade(z, cell, exaggeration):
    return LightSource(azdeg=315, altdeg=40).hillshade(z, vert_exag=exaggeration, dx=cell, dy=cell)


def _feather(mask, width):
    inside = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    return _smoothstep((inside - 1) / width).astype(np.float32)


def _footprint(valid):
    """The surveyed area with its interior gaps closed."""
    size = max(valid.shape)
    radius = max(1, size // 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    closed = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    return binary_fill_holes(closed) | valid


def fill_gaps(rgb, valid):
    """Paint interior gaps in the imagery with the colours around them."""
    factor = 4
    small = (max(2, valid.shape[0] // factor), max(2, valid.shape[1] // factor))
    mask = cv2.resize(valid.astype(np.float32), small[::-1], interpolation=cv2.INTER_AREA)
    footprint = _footprint(mask > 0.5)
    gaps = _resize(footprint.astype(np.float32), valid.shape) > 0.5
    gaps &= ~valid
    if not gaps.any():
        return rgb, valid
    colour = cv2.resize(rgb * valid[..., None], small[::-1], interpolation=cv2.INTER_AREA)
    # Pull colours down a pyramid, then push them back up into the gaps.
    pyramid = [(colour, mask)]
    while min(pyramid[-1][1].shape) > 2:
        c, m = pyramid[-1]
        size = (max(1, m.shape[1] // 2), max(1, m.shape[0] // 2))
        pyramid.append((cv2.resize(c, size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0], 3),
                        cv2.resize(m, size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0])))
    filled = np.broadcast_to(rgb[valid].mean(axis=0), pyramid[-1][0].shape).astype(np.float32)
    for c, m in reversed(pyramid):
        below = _resize(filled, m.shape)
        own = c / np.maximum(m, 1e-6)[..., None]
        weight = np.clip(m * 2, 0, 1)[..., None]
        filled = cv2.GaussianBlur(own * weight + below * (1 - weight), (0, 0), 1.0)
    patch = _resize(filled.astype(np.float32), valid.shape)
    out = np.where(gaps[..., None], patch, rgb)
    return out.astype(np.float32), valid | gaps


def ground_light(z, cell, exaggeration):
    """Brightness of the plain ground around the survey."""
    return (0.78 + 0.32 * _shade(z, cell, exaggeration)).astype(np.float32)


def _drape(rgb, valid, ground):
    alpha = _feather(valid, max(2.0, max(valid.shape) / 500))[..., None]
    return (rgb * alpha + ground * (1 - alpha)).astype(np.uint8)


def ortho_texture(rgb, valid, shade, light):
    flat = np.sin(np.radians(40))
    relief = np.clip(1.0 + 0.8 * (shade - flat), 0.6, 1.25)
    lit = np.clip(rgb * relief[..., None], 0, 255)
    return _drape(lit, valid, GROUND * light[..., None])


def dem_texture(z, valid, cell, light):
    values = z[valid]
    low, high = np.percentile(values, [1, 99])
    scale = high - low if high > low else 1.0
    rgb = _hillshade_rgb(z, cell, low=low, scale=scale).astype(np.float32)
    return _drape(rgb, valid, GROUND * light[..., None])


def _mips(texture):
    levels = [np.ascontiguousarray(texture)]
    while min(levels[-1].shape[:2]) > 16:
        last = levels[-1]
        size = (max(1, last.shape[1] // 2), max(1, last.shape[0] // 2))
        levels.append(cv2.resize(last, size, interpolation=cv2.INTER_AREA))
    offsets, shapes, start = [], [], 0
    for level in levels:
        offsets.append(start)
        shapes.append(level.shape[:2])
        start += level.shape[0] * level.shape[1]
    packed = np.concatenate([level.reshape(-1, 3) for level in levels])
    return packed, np.array(offsets, np.int64), np.array(shapes, np.int64)


# --------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------

@njit(cache=True, nogil=True, parallel=True, fastmath=True)
def _project(z, cell, eye, right, up, forward, focal, width, height):
    rows, cols = z.shape
    screen = np.empty((rows, cols, 3), np.float32)
    for r in prange(rows):
        y = (rows - r - 0.5) * cell - eye[1]
        for c in range(cols):
            x = (c + 0.5) * cell - eye[0]
            h = z[r, c] - eye[2]
            depth = x * forward[0] + y * forward[1] + h * forward[2]
            across = x * right[0] + y * right[1] + h * right[2]
            above = x * up[0] + y * up[1] + h * up[2]
            inv = 1.0 / depth if depth > 1e-6 else 0.0
            screen[r, c, 0] = width * 0.5 + focal * across * inv
            screen[r, c, 1] = height * 0.5 - focal * above * inv
            screen[r, c, 2] = depth
    return screen


@njit(cache=True, nogil=True)
def _bin(screen, width, height, near, band):
    """List the visible grid cells that touch each horizontal band of the frame."""
    rows, cols = screen.shape[0] - 1, screen.shape[1] - 1
    bands = (height + band - 1) // band
    first = np.full((rows, cols), -1, np.int32)
    last = np.full((rows, cols), -1, np.int32)
    counts = np.zeros(bands + 1, np.int64)
    for r in range(rows):
        for c in range(cols):
            d0, d1 = screen[r, c, 2], screen[r, c + 1, 2]
            d2, d3 = screen[r + 1, c, 2], screen[r + 1, c + 1, 2]
            if min(min(d0, d1), min(d2, d3)) < near:
                continue
            x0, x1, x2, x3 = screen[r, c, 0], screen[r, c + 1, 0], screen[r + 1, c, 0], screen[r + 1, c + 1, 0]
            y0, y1, y2, y3 = screen[r, c, 1], screen[r, c + 1, 1], screen[r + 1, c, 1], screen[r + 1, c + 1, 1]
            left, right = min(min(x0, x1), min(x2, x3)), max(max(x0, x1), max(x2, x3))
            top, bottom = min(min(y0, y1), min(y2, y3)), max(max(y0, y1), max(y2, y3))
            if right < 0 or left > width or bottom < 0 or top > height:
                continue
            a = max(0, int(top) // band)
            b = min(bands - 1, int(bottom) // band)
            first[r, c], last[r, c] = a, b
            for k in range(a, b + 1):
                counts[k + 1] += 1
    for k in range(bands):
        counts[k + 1] += counts[k]
    fill = counts[:-1].copy()
    cells = np.empty(counts[bands], np.int64)
    for r in range(rows):
        for c in range(cols):
            if first[r, c] < 0:
                continue
            for k in range(first[r, c], last[r, c] + 1):
                cells[fill[k]] = r * cols + c
                fill[k] += 1
    return counts, cells


@njit(cache=True, nogil=True, inline="always", fastmath=True)
def _triangle(buffer, r0, c0, r1, c1, r2, c2, screen, width, top, bottom):
    x0, y0, i0 = screen[r0, c0, 0], screen[r0, c0, 1], 1.0 / screen[r0, c0, 2]
    x1, y1, i1 = screen[r1, c1, 0], screen[r1, c1, 1], 1.0 / screen[r1, c1, 2]
    x2, y2, i2 = screen[r2, c2, 0], screen[r2, c2, 1], 1.0 / screen[r2, c2, 2]
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    if abs(area) < 1e-9:
        return
    inv_area = 1.0 / area
    xa = max(0, int(math.floor(min(x0, min(x1, x2)))))
    xb = min(width - 1, int(math.ceil(max(x0, max(x1, x2)))))
    ya = max(top, int(math.floor(min(y0, min(y1, y2)))))
    yb = min(bottom - 1, int(math.ceil(max(y0, max(y1, y2)))))
    for py in range(ya, yb + 1):
        sy = py + 0.5
        for px in range(xa, xb + 1):
            sx = px + 0.5
            w1 = ((sx - x0) * (y2 - y0) - (x2 - x0) * (sy - y0)) * inv_area
            w2 = ((x1 - x0) * (sy - y0) - (sx - x0) * (y1 - y0)) * inv_area
            w0 = 1.0 - w1 - w2
            if w0 < -1e-5 or w1 < -1e-5 or w2 < -1e-5:
                continue
            a, b, c = w0 * i0, w1 * i1, w2 * i2
            inv = a + b + c
            if inv <= buffer[py, px, 2]:
                continue
            buffer[py, px, 0] = (a * c0 + b * c1 + c * c2) / inv
            buffer[py, px, 1] = (a * r0 + b * r1 + c * r2) / inv
            buffer[py, px, 2] = inv


@njit(cache=True, nogil=True, parallel=True, fastmath=True)
def _rasterize(screen, counts, cells, width, height, band):
    buffer = np.zeros((height, width, 3), np.float32)
    cols = screen.shape[1] - 1
    for k in prange(counts.shape[0] - 1):
        top = k * band
        bottom = min(height, top + band)
        for n in range(counts[k], counts[k + 1]):
            r, c = cells[n] // cols, cells[n] % cols
            _triangle(buffer, r, c, r, c + 1, r + 1, c + 1, screen, width, top, bottom)
            _triangle(buffer, r, c, r + 1, c + 1, r + 1, c, screen, width, top, bottom)
    return buffer


@njit(cache=True, nogil=True, inline="always", fastmath=True)
def _sample(packed, offsets, shapes, level, u, v, out, weight):
    h, w = shapes[level, 0], shapes[level, 1]
    x = min(max(u * w - 0.5, 0.0), w - 1.001)
    y = min(max(v * h - 0.5, 0.0), h - 1.001)
    x0, y0 = int(x), int(y)
    fx, fy = x - x0, y - y0
    base = offsets[level] + y0 * w + x0
    for k in range(3):
        upper = packed[base, k] * (1 - fx) + packed[base + 1, k] * fx
        lower = packed[base + w, k] * (1 - fx) + packed[base + w + 1, k] * fx
        out[k] += weight * (upper * (1 - fy) + lower * fy)


@njit(cache=True, nogil=True, inline="always", fastmath=True)
def _bilinear(grid, r, c):
    rows, cols = grid.shape
    r0, c0 = min(max(int(r), 0), rows - 2), min(max(int(c), 0), cols - 2)
    fr, fc = r - r0, c - c0
    return ((grid[r0, c0] * (1 - fc) + grid[r0, c0 + 1] * fc) * (1 - fr)
            + (grid[r0 + 1, c0] * (1 - fc) + grid[r0 + 1, c0 + 1] * fc) * fr)


@njit(cache=True, nogil=True, parallel=True, fastmath=True)
def _shade_frame(buffer, packed, offsets, shapes, placement, light, visibility, cell,
                 right, up, forward, focal, sky_top, horizon, ground, fog,
                 fine_packed, fine_offsets, fine_shapes, fine_placement, fine_weight, use_fine):
    height, width = buffer.shape[0], buffer.shape[1]
    frame = np.empty((height, width, 3), np.uint8)
    texels = shapes[0, 1] / (placement[2] * cell)
    levels = offsets.shape[0]
    fine_texels = fine_shapes[0, 1] / (fine_placement[2] * cell)
    fine_levels = fine_offsets.shape[0]
    fine_rows, fine_cols = fine_weight.shape
    for py in prange(height):
        colour = np.zeros(3, np.float32)
        fine_colour = np.zeros(3, np.float32)
        for px in range(width):
            dx, dy = (px + 0.5 - width * 0.5) / focal, (height * 0.5 - py - 0.5) / focal
            rz = forward[2] + dx * right[2] + dy * up[2]
            rz /= math.sqrt(1.0 + dx * dx + dy * dy)
            t = math.sqrt(min(max(rz / 0.45, 0.0), 1.0))
            inv = buffer[py, px, 2]
            if inv <= 0:
                for k in range(3):
                    frame[py, px, k] = horizon[k] + (sky_top[k] - horizon[k]) * t
                continue
            c, r = buffer[py, px, 0], buffer[py, px, 1]
            depth = 1.0 / inv
            u = (c + 0.5 - placement[0]) / placement[2]
            v = (r + 0.5 - placement[1]) / placement[3]
            if u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0:
                lit = _bilinear(light, r, c)
                for k in range(3):
                    colour[k] = ground[k] * lit
            else:
                footprint = depth / focal * texels / max(abs(rz), 0.25)
                lod = min(max(math.log2(max(footprint, 1e-6)) - 0.3, 0.0), levels - 1.0)
                low = int(lod)
                mix = lod - low if low + 1 < levels else 0.0
                colour[:] = 0.0
                _sample(packed, offsets, shapes, low, u, v, colour, 1.0 - mix)
                if mix > 0.0:
                    _sample(packed, offsets, shapes, low + 1, u, v, colour, mix)
            if use_fine:
                fu = (c + 0.5 - fine_placement[0]) / fine_placement[2]
                fv = (r + 0.5 - fine_placement[1]) / fine_placement[3]
                if 0.0 <= fu <= 1.0 and 0.0 <= fv <= 1.0:
                    weight = _bilinear(fine_weight, fv * fine_rows - 0.5, fu * fine_cols - 0.5)
                    if weight > 0.01:
                        footprint = depth / focal * fine_texels / max(abs(rz), 0.25)
                        lod = min(max(math.log2(max(footprint, 1e-6)) - 0.3, 0.0), fine_levels - 1.0)
                        low = int(lod)
                        mix = lod - low if low + 1 < fine_levels else 0.0
                        fine_colour[:] = 0.0
                        _sample(fine_packed, fine_offsets, fine_shapes, low, fu, fv, fine_colour, 1.0 - mix)
                        if mix > 0.0:
                            _sample(fine_packed, fine_offsets, fine_shapes, low + 1, fu, fv, fine_colour, mix)
                        for k in range(3):
                            colour[k] = fine_colour[k] * weight + colour[k] * (1.0 - weight)
            far = max(depth - fog, 0.0) / fog
            keep = _bilinear(visibility, r, c) * math.exp(-far * far)
            for k in range(3):
                sky = horizon[k] + (sky_top[k] - horizon[k]) * t
                value = colour[k] * keep + sky * (1 - keep)
                frame[py, px, k] = min(max(value, 0.0), 255.0)
    return frame


def camera_axes(eye, target, bank=0.0):
    """Forward, right and up directions of a camera.

    `bank` rolls the camera about its line of sight, in degrees. A positive
    bank lowers the right wing, as in a right turn.
    """
    forward = np.asarray(target, np.float64) - np.asarray(eye, np.float64)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    if bank:
        c, s = math.cos(math.radians(bank)), math.sin(math.radians(bank))
        right, up = right * c - up * s, up * c + right * s
    return forward, right, up


class Terrain:
    """A height grid with draped imagery that can be drawn from any camera."""

    def __init__(self, z, cell, texture, placement, light, visibility, span,
                 fine_texture=None, fine_placement=None, fine_weight=None):
        self.z = np.ascontiguousarray(z, np.float32)
        self.cell = float(cell)
        self.texture = np.ascontiguousarray(texture)
        self.mips = _mips(self.texture)
        self.placement = placement
        self.light = np.ascontiguousarray(light, np.float32)
        self.visibility = np.ascontiguousarray(visibility, np.float32)
        self.span = float(span)
        if fine_texture is None:
            self.fine_texture = None
            self.fine_mips = _mips(np.zeros((1, 1, 3), np.uint8))
            self.fine_placement = np.array([0.0, 0.0, 1.0, 1.0], np.float64)
            self.fine_weight = np.zeros((1, 1), np.float32)
            self.use_fine = 0
        else:
            self.fine_texture = np.ascontiguousarray(fine_texture)
            self.fine_mips = _mips(self.fine_texture)
            self.fine_placement = np.asarray(fine_placement, np.float64)
            self.fine_weight = np.ascontiguousarray(fine_weight, np.float32)
            self.use_fine = 1

    def render(self, eye, target, width, height, fov=FOV, bank=0.0):
        eye = np.asarray(eye, np.float64)
        forward, right, up = camera_axes(eye, target, float(bank))
        focal = (width / 2) / math.tan(math.radians(float(fov)) / 2)
        screen = _project(self.z, self.cell, eye, right, up, forward, focal, width, height)
        band = 16
        counts, cells = _bin(screen, width, height, self.cell * 0.5, band)
        buffer = _rasterize(screen, counts, cells, width, height, band)
        return _shade_frame(buffer, *self.mips, self.placement, self.light, self.visibility,
                            self.cell, right, up, forward, focal, SKY_TOP, SKY_HORIZON, GROUND,
                            self.span * 1.8, *self.fine_mips, self.fine_placement, self.fine_weight,
                            self.use_fine)


def surroundings(valid, cell, span):
    """Full strength over the survey, fading into the haze far outside it."""
    away = distance_transform_edt(~_footprint(valid)) * cell
    fade = 1 - _smoothstep((away - 0.15 * span) / (0.4 * span))
    rows, cols = valid.shape
    r = np.arange(rows)[:, None]
    c = np.arange(cols)[None, :]
    border = np.minimum(np.minimum(r, rows - 1 - r), np.minimum(c, cols - 1 - c)) * cell
    return (fade * _smoothstep(border / (0.1 * span))).astype(np.float32)


# --------------------------------------------------------------------------
# Camera path
# --------------------------------------------------------------------------

def _ground(z, cell, points):
    rows, cols = z.shape
    points = np.atleast_2d(points)
    c = np.clip(points[:, 0] / cell - 0.5, 0, cols - 1)
    r = np.clip(rows - 0.5 - points[:, 1] / cell, 0, rows - 1)
    return map_coordinates(z, [r, c], order=1, mode="nearest")


def survey_axes(valid, z, cell):
    """Centre, long-axis direction, length and width of the surveyed area."""
    rows, cols = np.nonzero(valid)
    step = max(1, len(rows) // 50000)
    rows, cols = rows[::step], cols[::step]
    xy = np.column_stack([(cols + 0.5) * cell, (valid.shape[0] - rows - 0.5) * cell])
    centre = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - centre, full_matrices=False)
    along = vt[0]
    across = np.array([-along[1], along[0]])
    s = (xy - centre) @ along
    q = (xy - centre) @ across
    s0, s1 = np.percentile(s, [2, 98])
    q0, q1 = np.percentile(q, [2, 98])
    centre = centre + along * (s0 + s1) / 2 + across * (q0 + q1) / 2
    heights = z[rows, cols]
    # Fly uphill, so the rising ground stays in view ahead of the camera.
    low_end = heights[s < np.percentile(s, 25)].mean()
    high_end = heights[s > np.percentile(s, 75)].mean()
    if low_end > high_end:
        along = -along
    return centre, along, float(s1 - s0), float(q1 - q0)


def _offset(yaw, pitch):
    return np.array([-math.cos(yaw) * math.cos(pitch), -math.sin(yaw) * math.cos(pitch),
                     math.sin(pitch)])


def _basis(yaw, pitch):
    forward = -_offset(yaw, pitch)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return forward, right, np.cross(right, forward)


def framing_distance(points, aim, yaw, pitch, aspect, fill=0.88):
    """How far back the camera must be for every point to fit in the frame."""
    half_h = math.tan(math.radians(FOV) / 2) * fill
    half_v = half_h / aspect
    forward, right, up = _basis(yaw, pitch)
    rel = points - aim
    depth, across, above = rel @ forward, rel @ right, rel @ up
    needed = np.maximum(np.abs(across) / half_h, np.abs(above) / half_v) - depth
    return float(np.percentile(needed, 99.5))


def centred_view(points, aim, yaw, pitch, aspect):
    """An aim point and distance that centre the survey in the frame."""
    forward, right, up = _basis(yaw, pitch)
    aim = np.array(aim, np.float64)
    for _ in range(4):
        distance = framing_distance(points, aim, yaw, pitch, aspect)
        rel = points - (aim - forward * distance)
        depth = rel @ forward
        x, y = (rel @ right) / depth, (rel @ up) / depth
        x0, x1 = np.percentile(x, [0.5, 99.5])
        y0, y1 = np.percentile(y, [0.5, 99.5])
        aim = aim + distance * ((x0 + x1) / 2 * right + (y0 + y1) / 2 * up)
    return aim, framing_distance(points, aim, yaw, pitch, aspect)


def camera_path(z, valid, cell, frames, aspect=16 / 9):
    """Camera positions and look-at points for each frame."""
    centre, along, length, width = survey_axes(valid, z, cell)
    span = max(length, width)
    half_h = math.tan(math.radians(FOV) / 2)
    heading = math.atan2(along[1], along[0])
    smooth = _blur(z, max(1.0, span / cell / 30))

    rows, cols = np.nonzero(valid)
    step = max(1, len(rows) // 20000)
    rows, cols = rows[::step], cols[::step]
    points = np.column_stack([(cols + 0.5) * cell, (valid.shape[0] - rows - 0.5) * cell,
                              z[rows, cols]])
    middle = np.array([*centre, _ground(smooth, cell, centre)[0]])
    first, start = centred_view(points, middle, heading + math.radians(-28), math.radians(40), aspect)
    last, end = centred_view(points, middle, heading + math.radians(75), math.radians(40), aspect)
    overview = min(start, end)
    cruise = max(0.45 * width, 0.16 * length) / half_h
    cruise = float(np.clip(cruise, 0.15 * overview, 0.42 * overview))

    # time, position along the axis, distance, pitch in degrees, turn in degrees
    keys = np.array([
        [0.00, 0.00, start, 40, -28],
        [0.08, -0.04, start * 0.9, 38, -25],
        [0.25, -0.30, cruise * 1.3, 28, -14],
        [0.44, -0.08, cruise, 22, 10],
        [0.62, 0.16, cruise, 22, -8],
        [0.78, 0.22, cruise * 1.6, 30, 30],
        [0.92, 0.02, end * 0.95, 39, 68],
        [1.00, 0.00, end, 40, 75],
    ])
    t = np.linspace(0, 1, frames)
    eased = t * t * (3 - 2 * t)
    eased = 0.35 * eased + 0.65 * t
    s, pitch, turn = (PchipInterpolator(keys[:, 0], keys[:, i])(eased) for i in (1, 3, 4))
    distance = np.exp(PchipInterpolator(keys[:, 0], np.log(keys[:, 2]))(eased))

    aim_xy = centre + np.outer(s * length, along)
    aim_z = _ground(smooth, cell, aim_xy)
    aim = np.column_stack([aim_xy, aim_z])
    aim += np.outer(1 - _smoothstep((eased - 0.05) / 0.2), first - middle)
    aim += np.outer(_smoothstep((eased - 0.75) / 0.2), last - middle)

    yaw = heading + np.radians(turn)
    tilt = np.radians(pitch)
    back = np.column_stack([-np.cos(yaw) * np.cos(tilt), -np.sin(yaw) * np.cos(tilt), np.sin(tilt)])
    eye = aim + back * distance[:, None]

    # Keep the camera well clear of the ground beneath and just ahead of it.
    reach = max(3, int(cruise / cell / 4)) | 1
    ceiling = maximum_filter(z, size=reach)
    clearance = 0.12 * cruise
    lift = np.maximum(0, _ground(ceiling, cell, eye[:, :2]) + clearance - eye[:, 2])
    window = max(3, frames // 12)
    lift = gaussian_filter1d(maximum_filter1d(lift, window, mode="nearest"), window / 3, mode="nearest")
    eye[:, 2] += lift
    return eye, aim


# --------------------------------------------------------------------------
# Labels and video
# --------------------------------------------------------------------------

OVERLAYS = (
    ("details", "Image type, resolution and vertical exaggeration"),
    ("compass", "Compass"),
    ("position", "Latitude, longitude and altitude"),
    ("project", "Project name"),
    ("drone", "Drone model"),
    ("date", "Imaging date"),
)
DEFAULT_OVERLAYS = ("details", "compass")
OVERLAY_TEXT = ("project", "drone", "date")


def overlay_settings(settings=None):
    """Overlay choices with defaults filled in: {"show": [...], "text": {...}}."""
    settings = settings if isinstance(settings, dict) else {}
    show = settings.get("show", DEFAULT_OVERLAYS)
    text = settings.get("text") or {}
    return {"show": [key for key, _ in OVERLAYS if key in show],
            "text": {key: str(text[key]) for key in OVERLAY_TEXT if text.get(key)}}


def _font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name),
                                  max(6, round(size)))
    except OSError:
        return ImageFont.load_default(size=max(6, round(size)))


def _drone_name(make, model, product=""):
    make, model, product = (str(v or "").replace("\x00", "").strip() for v in (make, model, product))
    from camera_detect import KNOWN_CAMERAS
    if model in KNOWN_CAMERAS:
        return KNOWN_CAMERAS[model]["name"]
    name = product or model
    if not name:
        return make
    return name if not make or name.lower().startswith(make.lower()) else f"{make} {name}"


def _parse_date(text):
    match = re.search(r"((?:19|20)\d\d)[-:]?(\d\d)[-:]?(\d\d)", str(text or ""))
    if not match:
        return None
    try:
        return datetime.date(*map(int, match.groups()))
    except ValueError:
        return None


def _date_text(days):
    days = sorted(d for d in days if d)
    if not days:
        return ""
    first, last = days[0], days[-1]
    def full(d):
        return f"{d:%b} {d.day}, {d.year}"

    if first == last:
        return full(first)
    if first.year != last.year:
        return f"{full(first)} – {full(last)}"
    if first.month != last.month:
        return f"{first:%b} {first.day} – {full(last)}"
    return f"{first:%b} {first.day}–{last.day}, {last.year}"


def _image_facts(path):
    """Drone name and capture date recorded in one survey image."""
    drone, day = "", None
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            xmp = image.info.get("xmp") or b""
            if isinstance(xmp, str):
                xmp = xmp.encode()
            product = re.search(rb'ProductName="([^"]+)"', xmp)
            drone = _drone_name(exif.get(0x010F), exif.get(0x0110),
                                product.group(1).decode("utf-8", "replace") if product else "")
            day = _parse_date(exif.get_ifd(0x8769).get(0x9003) or exif.get(0x0132))
    except Exception:
        pass
    return drone, day or _name_date(Path(path).name)


def _name_date(name):
    match = re.search(r"(?<!\d)(20\d{6})(?:\d{6})?(?!\d)", name)
    return _parse_date(match.group(1)) if match else None


def survey_facts(run, project=None):
    """Project name, drone model and imaging date for a run, where they are known."""
    run = Path(run)
    project = Path(project) if project else (run if (run / "project.json").exists() else None)
    name = ""
    if project is not None:
        try:
            name = json.loads((project / "project.json").read_text()).get("name") or ""
        except (OSError, ValueError, AttributeError):
            pass
        name = name or project.name
    drone, days = "", []
    folder = run / "images"
    images = sorted(p for p in folder.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".tif", ".tiff")) if folder.is_dir() else []
    if images:
        picks = sorted({round(i) for i in np.linspace(0, len(images) - 1, min(12, len(images)))})
        for i in picks:
            found, day = _image_facts(images[i])
            drone = drone or found
            days.append(day)
        days += [_name_date(p.name) for p in images]
    elif (run / "cameras.json").exists():
        try:
            days = [_name_date(n) for n in json.loads((run / "cameras.json").read_text())["cameras"]]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    table = project / "metadata" / "image_metadata.csv" if project is not None else None
    if table is not None and table.is_file() and (not drone or not any(days)):
        import csv
        with table.open(newline="", encoding="utf-8", errors="replace") as handle:
            rows = list(csv.DictReader(handle))
        if rows and not drone:
            drone = _drone_name(rows[0].get("camera_make"), rows[0].get("camera_model"))
        if not any(days):
            days = [_parse_date(r.get("datetime") or r.get("date_time")) for r in rows]
    return {"project": name or run.name, "drone": drone, "date": _date_text(days)}


def _resolution_text(path):
    with rasterio.open(path) as src:
        gsd = abs(float(src.res[0]))
    if gsd < 1:
        return f"{round(gsd * 100, 1):g} cm resolution"
    return f"{round(gsd, 2):g} m resolution"


def _blend(frame, patch, x, y):
    """Lay an RGBA patch over the frame with its top-left corner at x, y."""
    colour, alpha = patch
    h, w = alpha.shape[:2]
    x, y = int(x), int(y)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    c = colour[y0 - y:y1 - y, x0 - x:x1 - x]
    a = alpha[y0 - y:y1 - y, x0 - x:x1 - x]
    region = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (region + (c - region) * a).astype(np.uint8)


def _patch(layer):
    rgba = np.asarray(layer, np.float32)
    return rgba[..., :3], rgba[..., 3:] / 255


class Overlay:
    """The chosen labels and compass drawn over each frame."""

    PANEL = (20, 24, 28, 150)
    BRIGHT = (255, 255, 255, 255)
    SOFT = (225, 230, 235, 255)

    def __init__(self, width, height, settings, scene, job, facts=None):
        settings = overlay_settings(settings)
        self.show = set(settings["show"])
        self.width, self.height = width, height
        self.unit = u = height / 720
        self.margin = round(22 * u)
        self.big, self.small = _font(23 * u, bold=True), _font(15 * u)
        self.scene = scene
        key, label, _ = job
        text = {**(facts or {}), **settings["text"]}

        lines = []
        if "project" in self.show and text.get("project"):
            lines.append((text["project"], self.big, self.BRIGHT))
        if "details" in self.show:
            found = sources(scene["run"], scene.get("filled", True))
            source = found["ortho"] if key == "orthomosaic" else (found["dtm"] or found["dsm"])
            parts = [_resolution_text(source)] if source else []
            parts.append(f"{scene['exaggeration']:g}× vertical exaggeration")
            lines.append((label, self.small if lines else self.big, self.BRIGHT))
            lines.append(("  ·  ".join(parts), self.small, self.SOFT))
        credit = [text[k] for k in ("drone", "date") if k in self.show and text.get(k)]
        if credit:
            lines.append(("  ·  ".join(credit), self.small, self.SOFT if lines else self.BRIGHT))
        self.panel = self._panel(lines) if lines else None

        self.geo = None
        if "position" in self.show:
            from pyproj import Transformer
            self.geo = Transformer.from_crs(scene["grid"]["crs"], "EPSG:4326", always_xy=True)
            widest = "00.00000° N    000.00000° W    Alt 0000 m"
            self.position_width = self.small.getlength(widest)

    def _panel(self, lines, min_width=0):
        u = self.unit
        pad, gap = round(13 * u), round(7 * u)
        limit = self.width * 0.7 - 2 * pad
        rows = []
        for text, font, colour in lines:
            if font.getlength(text) > limit:
                while len(text) > 1 and font.getlength(text + "…") > limit:
                    text = text[:-1]
                text = text.rstrip() + "…"
            ascent, descent = font.getmetrics()
            rows.append((text, font, colour, ascent + descent))
        width = int(max(min_width, *(font.getlength(t) for t, font, _, _ in rows))) + 2 * pad
        height = sum(r[3] for r in rows) + gap * (len(rows) - 1) + 2 * pad - round(4 * u)
        layer = Image.new("RGBA", (width, height), (*self.PANEL[:3], 0))
        draw = ImageDraw.Draw(layer)
        draw.rounded_rectangle([0, 0, width - 1, height - 1], radius=round(8 * u), fill=self.PANEL)
        y = pad - round(2 * u)
        for text, font, colour, size in rows:
            draw.text((pad, y), text, font=font, fill=colour)
            y += size + gap
        return _patch(layer)

    def position_text(self, eye):
        s = self.scene
        lon, lat = self.geo.transform(eye[0] + s["west"], eye[1] + s["south"])
        altitude = eye[2] / s["exaggeration"] + s["floor"]
        return (f"{abs(lat):.5f}° {'N' if lat >= 0 else 'S'}    "
                f"{abs(lon):.5f}° {'E' if lon >= 0 else 'W'}    Alt {altitude:.0f} m")

    def draw(self, frame, eye, aim, bank=0.0):
        if self.panel is not None:
            _blend(frame, self.panel, self.margin, self.margin)
        if self.geo is not None:
            patch = self._panel([(self.position_text(eye), self.small, self.BRIGHT)],
                                self.position_width)
            _blend(frame, patch, self.margin, self.height - self.margin - patch[1].shape[0])
        if "compass" in self.show:
            self._compass(frame, eye, aim, bank)
        return frame

    def _compass(self, frame, eye, aim, bank):
        look = np.asarray(aim[:2]) - np.asarray(eye[:2])
        angle = math.atan2(look[0], look[1])  # heading clockwise from north
        u = self.unit
        cx, cy, radius = int(self.width - 56 * u), int(58 * u), int(34 * u)
        cv2.circle(frame, (cx, cy), radius, (30, 34, 38), -1, cv2.LINE_AA)
        nx, ny = -math.sin(angle), -math.cos(angle)
        if bank:
            # Turn the arrow with the tilted view.
            c, s = math.cos(math.radians(bank)), math.sin(math.radians(bank))
            nx, ny = nx * c + ny * s, ny * c - nx * s
        tip = (int(cx + nx * radius * 0.2), int(cy + ny * radius * 0.2))
        tail = (int(cx - nx * radius * 0.7), int(cy - ny * radius * 0.7))
        cv2.arrowedLine(frame, tail, tip, (255, 255, 255), max(1, round(3 * u)), cv2.LINE_AA,
                        tipLength=0.4)
        scale, thick = 0.5 * u, max(1, round(1.5 * u))
        (tw, th), _ = cv2.getTextSize("N", cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        lx, ly = cx + nx * radius * 0.6, cy + ny * radius * 0.6
        cv2.putText(frame, "N", (int(lx - tw / 2), int(ly + th / 2)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), thick, cv2.LINE_AA)


class Video:
    """Writes RGB frames to an H.264 MP4."""

    def __init__(self, path, width, height, fps=FPS, crf=20):
        self.path = Path(path)
        self.temp = self.path.with_name(self.path.stem + ".part.mp4")
        try:
            import imageio_ffmpeg
            self.writer = imageio_ffmpeg.write_frames(
                str(self.temp), (width, height), fps=fps, codec="libx264", quality=None,
                macro_block_size=2, output_params=["-crf", str(int(crf)), "-preset", "medium",
                                                   "-movflags", "+faststart"])
            self.writer.send(None)
            self.cv = None
        except ImportError:
            self.writer = None
            self.cv = cv2.VideoWriter(str(self.temp), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                      (width, height))
            if not self.cv.isOpened():
                raise RuntimeError("No movie encoder is available. Install imageio-ffmpeg.")

    def write(self, frame):
        if self.writer is not None:
            self.writer.send(np.ascontiguousarray(frame))
        else:
            self.cv.write(frame[..., ::-1])

    def close(self, keep=True):
        if self.writer is not None:
            self.writer.close()
        else:
            self.cv.release()
        if keep:
            os.replace(self.temp, self.path)
        else:
            self.temp.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# User path, scene loading, and videos
# --------------------------------------------------------------------------

def heading_to_yaw(heading):
    """Compass heading, clockwise from north, to the renderer's yaw from east."""
    radians = math.radians(heading)
    return math.atan2(math.cos(radians), math.sin(radians))


def yaw_to_heading(yaw):
    """Renderer yaw from east to a compass heading, clockwise from north."""
    return math.degrees(math.atan2(math.cos(yaw), math.sin(yaw))) % 360.0


def path_file(run):
    return Path(run) / "results" / PATH_FILE


def load_path(run):
    """Saved Fly-through tab settings, or None."""
    path = path_file(run)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    shots = data.get("shots") or []
    return data if shots or "auto" in data else None


def save_path(run, shots, filled=True, landscape=True, seconds=24.0, include_dem=True,
              auto=False, auto_bank=True, overlays=None):
    path = path_file(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "filled": bool(filled),
        "landscape": bool(landscape),
        "seconds": float(seconds),
        "include_dem": bool(include_dem),
        "auto": bool(auto),
        "auto_bank": bool(auto_bank),
        "overlays": overlay_settings(overlays),
        "shots": shots,
    }, indent=2))
    return path


def shot_from_camera(eye, aim, scene, fov=FOV, bank=0.0):
    """Turn a renderer camera into a saved shot in survey coordinates."""
    look = np.asarray(aim, np.float64) - np.asarray(eye, np.float64)
    heading = math.degrees(math.atan2(look[0], look[1])) % 360.0
    pitch = math.degrees(math.atan2(-look[2], math.hypot(look[0], look[1])))
    return {
        "easting": float(eye[0] + scene["west"]),
        "northing": float(eye[1] + scene["south"]),
        "elevation": float(eye[2] / scene["exaggeration"] + scene["floor"]),
        "heading": float(heading),
        "pitch": float(np.clip(pitch, 5.0, 85.0)),
        "fov": float(fov),
        "bank": float(bank),
    }


def camera_from_shot(shot, scene, reach=None):
    """Renderer eye and aim point for one saved shot."""
    eye = np.array([
        float(shot["easting"]) - scene["west"],
        float(shot["northing"]) - scene["south"],
        (float(shot["elevation"]) - scene["floor"]) * scene["exaggeration"],
    ], np.float64)
    yaw = heading_to_yaw(float(shot["heading"]))
    pitch = math.radians(float(np.clip(shot["pitch"], 5.0, 85.0)))
    forward = -_offset(yaw, pitch)
    distance = reach if reach is not None else max(scene["span"] * 0.28, 40.0)
    return eye, eye + forward * distance


def default_shot(scene):
    """A starting overview shot that looks toward the survey centre."""
    centre = scene["centre"]
    span, length, breadth, relief = _metrics(scene)
    ground = float(_ground(scene["path_z"], scene["cell"], centre)[0])
    elevation = ground / scene["exaggeration"] + scene["floor"] + max(relief + 12.0, 0.08 * span)
    heading = yaw_to_heading(scene["heading"])
    radians = math.radians(heading)
    back = min(0.28 * span, 0.85 * _max_radius(scene))
    xy = _clamp_xy(scene, [centre[0] - math.sin(radians) * back, centre[1] - math.cos(radians) * back])
    return {
        "easting": float(xy[0] + scene["west"]),
        "northing": float(xy[1] + scene["south"]),
        "elevation": float(elevation),
        "heading": float(heading),
        "pitch": 32.0,
        "fov": 58.0,
        "bank": 0.0,
    }


def _metrics(scene):
    """Survey size and relief, with fallbacks for older scene dictionaries."""
    span = float(scene["span"])
    length = float(scene.get("length", span))
    breadth = float(scene.get("breadth", max(span * 0.7, 1.0)))
    relief = float(scene.get("relief", max(8.0, 0.04 * span)))
    return span, length, breadth, max(relief, 1.0)


def _max_radius(scene):
    """Largest camera offset from the survey centre that stays on the grid."""
    centre = np.asarray(scene["centre"], np.float64)
    grid = scene["grid"]
    inset = max(float(scene["cell"]) * 3.0, 5.0)
    return float(min(centre[0] - inset, centre[1] - inset,
                     grid["width"] - centre[0] - inset, grid["height"] - centre[1] - inset))


def _clamp_xy(scene, xy):
    grid = scene["grid"]
    inset = max(float(scene["cell"]) * 3.0, 5.0)
    xy = np.asarray(xy, np.float64)
    return np.array([
        float(np.clip(xy[0], inset, grid["width"] - inset)),
        float(np.clip(xy[1], inset, grid["height"] - inset)),
    ], np.float64)


def _shot_timing(eyes, frames):
    """Where each shot falls along the path, and where each frame samples it."""
    step = np.linalg.norm(np.diff(eyes, axis=0), axis=1)
    distance = np.concatenate([[0.0], np.cumsum(np.maximum(step, 1.0))])
    t = np.linspace(0.0, 1.0, frames)
    eased = 0.35 * (t * t * (3 - 2 * t)) + 0.65 * t
    return distance, eased * distance[-1]


def path_from_shots(shots, scene, frames):
    """Smooth camera path through the user's shots."""
    if not shots:
        raise ValueError("Add at least one camera shot.")
    if len(shots) == 1:
        eye, aim = camera_from_shot(shots[0], scene)
        fov = np.full(frames, float(shots[0].get("fov", FOV)))
        return np.repeat(eye[None, :], frames, axis=0), np.repeat(aim[None, :], frames, axis=0), fov

    cameras = [camera_from_shot(shot, scene) for shot in shots]
    eyes = np.asarray([eye for eye, _ in cameras], np.float64)
    aims = np.asarray([aim for _, aim in cameras], np.float64)
    distance, sample = _shot_timing(eyes, frames)
    eye = np.column_stack([PchipInterpolator(distance, eyes[:, i])(sample) for i in range(3)])
    aim = np.column_stack([PchipInterpolator(distance, aims[:, i])(sample) for i in range(3)])

    _, _, _, relief = _metrics(scene)
    clearance = max(6.0, 0.10 * relief) * float(scene["exaggeration"])
    ground = _ground(scene["path_z"], scene["cell"], eye[:, :2])
    lift = np.maximum(0.0, ground + clearance - eye[:, 2])
    window = max(3, frames // 12)
    lift = gaussian_filter1d(maximum_filter1d(lift, window, mode="nearest"), window / 3, mode="nearest")
    eye[:, 2] += lift
    fovs = np.array([float(shot.get("fov", FOV)) for shot in shots], np.float64)
    fov = PchipInterpolator(distance, fovs)(sample)
    return eye, aim, fov


def shot_bank(shots, scene, frames):
    """Bank angle for each frame, eased between the angles set on the shots."""
    banks = np.clip([float(shot.get("bank", 0.0)) for shot in shots], -MAX_BANK, MAX_BANK)
    if len(banks) == 1 or not banks.any():
        return np.full(frames, banks[0])
    eyes = np.asarray([camera_from_shot(shot, scene)[0] for shot in shots], np.float64)
    distance, sample = _shot_timing(eyes, frames)
    # Ease through each shot, then round off the changes in roll speed.
    count = max(frames, 240)
    _, fine = _shot_timing(eyes, count)
    bank = PchipInterpolator(distance, banks)(fine)
    gap = float(np.median(np.diff(distance))) / distance[-1] * count
    bank = gaussian_filter1d(bank, max(0.5, min(count / 60, gap / 6)), mode="nearest")
    return np.interp(np.linspace(0, 1, frames), np.linspace(0, 1, count), bank)


def turn_bank(eyes, aims, limit=AUTO_BANK, seconds=24.0):
    """Bank angle for each frame that leans the camera into its turns.

    The angle follows how fast the view is turning. Smoothing spreads each
    turn over time, so the camera rolls in ahead of the turn and rolls out
    after it. The first and last frames are level.
    """
    frames = len(eyes)
    if frames < 8:
        return np.zeros(frames)
    # Work on a fixed timeline so previews and movies bank alike.
    count = 720
    grid = np.linspace(0.0, 1.0, count)
    t = np.linspace(0.0, 1.0, frames)
    look = np.asarray(aims, np.float64) - np.asarray(eyes, np.float64)
    heading = np.unwrap(np.arctan2(look[:, 0], look[:, 1]))
    heading = np.interp(grid, t, np.degrees(heading))
    flat = np.hypot(look[:, 0], look[:, 1]) / np.maximum(np.linalg.norm(look, axis=1), 1e-9)
    flat = np.interp(grid, t, flat)

    # Longer movies turn more slowly, so they bank a little less.
    pace = 24.0 * math.sqrt(float(np.clip(seconds, 4.0, 240.0)) / 24.0)
    per_second = count / pace
    sigma = 0.9 * per_second
    heading = gaussian_filter1d(heading, sigma * 0.6, mode="nearest", truncate=3.0)
    rate = np.gradient(heading) * per_second
    bank = limit * np.tanh(rate / 10.0)
    bank *= _smoothstep((flat - 0.25) / 0.4)
    bank = gaussian_filter1d(bank, sigma, mode="nearest", truncate=3.0)
    edge = min(0.25, 2.5 / pace)
    bank *= _smoothstep(grid / edge) * _smoothstep((1.0 - grid) / edge)
    return np.interp(t, grid, bank)


def auto_path(scene, frames, aspect=16 / 9):
    """The automatic camera path, framed on the surveyed area."""
    valid = scene.get("valid")
    if valid is None:
        valid = np.isfinite(scene["path_z"])
    return camera_path(scene["path_z"], valid, scene["cell"], frames, aspect)


def flight_path(scene, frames, shots=None, auto_bank=True, seconds=24.0, aspect=16 / 9):
    """Eye, aim, field of view and bank for each frame.

    Flies the given shots, or the automatic path when there are none.
    """
    if shots:
        eyes, aims, fovs = path_from_shots(shots, scene, frames)
        banks = shot_bank(shots, scene, frames)
    else:
        eyes, aims = auto_path(scene, frames, aspect)
        fovs = np.full(frames, FOV)
        banks = np.zeros(frames)
    if auto_bank:
        banks = banks + turn_bank(eyes, aims, seconds=seconds)
    return eyes, aims, fovs, np.clip(banks, -MAX_BANK, MAX_BANK)


def _landscape_rgb(path, grid):
    """Read surrounding aerial imagery onto a fly-through grid."""
    rgb = np.zeros((*grid["shape"], 3), np.float32)
    valid = np.zeros(grid["shape"], bool)
    if path is None:
        return rgb, valid
    with rasterio.open(path) as src:
        data = src.read([1, 2, 3] if src.count >= 3 else [1, 1, 1]).astype(np.float32)
        resampling = Resampling.bilinear
        if src.count == 4:
            # Imported imagery carries its own coverage mask.
            data[:, src.read(4) < 128] = np.nan
            if abs(src.res[0]) < grid["cell"] * 0.7:
                resampling = Resampling.average
        placed = np.full((3, *grid["shape"]), np.nan, np.float32)
        reproject(data, placed, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=grid["transform"], dst_crs=grid["crs"], dst_nodata=np.nan,
                  resampling=resampling)
    known = np.isfinite(placed[0]) & (placed.max(axis=0) > 0)
    rgb[known] = np.moveaxis(placed, 0, -1)[known]
    return rgb, known


def _imported_cells(path, grid, longest, preview):
    """Texture size that keeps more of the detail in an imported layer."""
    if preview:
        return longest
    with rasterio.open(path) as src:
        native = abs(float(src.res[0]))
    wanted = max(grid["width"], grid["height"]) / native
    return int(np.clip(wanted, longest, max(longest, IMPORTED_TEXTURE_CELLS)))


def _drape_landscape(rgb, seen, land_rgb, land_seen):
    """Keep the drone orthomosaic where it exists, and USGS imagery around it."""
    if not land_seen.any():
        return rgb, seen
    out = np.where(land_seen[..., None], land_rgb, rgb)
    known = seen | land_seen
    fade = _feather(seen, 8.0)[..., None]
    out = rgb * fade + out * (1.0 - fade)
    return out.astype(np.float32), known


def _fine_surface(path, fine_grid, fallback, grid):
    """Read a DEM onto the survey texture grid, filling holes from the coarse surface."""
    z = _heights(path, fine_grid)
    missing = ~np.isfinite(z)
    if missing.any():
        z = np.where(missing, _on_texture(fallback, grid, fine_grid), z)
    return z.astype(np.float32)


def _fine_ortho_layer(ortho_path, surface_path, grid, surface, surface_valid, exaggeration,
                      survey_span, log):
    """Drape the survey orthomosaic at native resolution for movie rendering."""
    with rasterio.open(ortho_path) as src:
        ortho_span = max(src.bounds.right - src.bounds.left, src.bounds.top - src.bounds.bottom)
    gsd = _survey_gsd(ortho_path, max(survey_span, ortho_span))
    fine_grid = _grid_gsd(ortho_path, gsd, margin=0.0)
    log(f"Survey ortho texture {fine_grid['cell'] * 100:.1f} cm")
    rgb, seen = _imagery(ortho_path, fine_grid)
    seen &= _on_texture(surface_valid.astype(np.float32), grid, fine_grid) > 0.5
    if seen.any():
        rgb, seen = fill_gaps(rgb, seen)
    fine_z = _fine_surface(surface_path, fine_grid, surface, grid)
    shade = _shade(fine_z, fine_grid["cell"], exaggeration)
    light = ground_light(fine_z, fine_grid["cell"], exaggeration)
    texture = ortho_texture(rgb, seen, shade, light)
    weight = _feather(seen, max(4.0, max(seen.shape) / 400.0))
    return texture, _placement(grid, fine_grid), weight, fine_grid["cell"]


def _fine_dem_layer(dem_path, grid, surface, surface_valid, exaggeration, survey_span, log):
    """Shade the survey DEM at native resolution for movie rendering."""
    gsd = _survey_gsd(dem_path, survey_span)
    fine_grid = _grid_gsd(dem_path, gsd, margin=0.0)
    log(f"Survey DEM texture {fine_grid['cell'] * 100:.1f} cm")
    fine_z = _fine_surface(dem_path, fine_grid, surface, grid)
    valid = np.isfinite(fine_z) & (_on_texture(surface_valid.astype(np.float32), grid, fine_grid) > 0.5)
    light = ground_light(fine_z, fine_grid["cell"], exaggeration)
    texture = dem_texture(fine_z, valid, fine_grid["cell"], light)
    weight = _feather(valid, max(4.0, max(valid.shape) / 400.0))
    return texture, _placement(grid, fine_grid), weight, fine_grid["cell"]


def prepare_scene(run, filled=True, landscape=True, preview=False, high=False, log=print,
                  progress=None, should_stop=None):
    """Load terrain and textures for preview or movie rendering."""
    run = Path(run).expanduser()
    found = sources(run, filled=filled)
    base = found["dtm"] or found["dsm"]
    if base is None:
        raise FileNotFoundError(f"No DEM was found in {run / 'results'}. Build the survey first.")
    progress = progress or (lambda *_: None)
    should_stop = should_stop or (lambda: False)

    def check():
        if should_stop():
            raise Stopped("Fly-through stopped.")

    progress(2, "Reading the terrain")
    log(f"Reading {base.name}")
    margin = LANDSCAPE_MARGIN if landscape else MARGIN
    if preview:
        geometry, texture_cells = 900, 1400
    elif high:
        geometry = 2000 if landscape else GEOMETRY_CELLS
        texture_cells = 8192
    else:
        geometry = 2000 if landscape else GEOMETRY_CELLS
        texture_cells = TEXTURE_CELLS if not landscape else 4096
    grid = _grid(base, geometry, margin=margin)
    cell = grid["cell"]

    reference = None
    land_image = None
    land_dem = None
    imported_dem = imported_image = False
    if landscape:
        check()
        progress(3, "Loading the surrounding landscape")
        from landscape import CUSTOM, LandscapeError, ensure_landscape, landscape_bounds
        try:
            land_dem, land_image = ensure_landscape(
                run / "results", landscape_bounds(grid["survey"]), grid["crs"], log=log)
            if land_dem is not None:
                reference = _heights(land_dem, grid)
                imported_dem = Path(land_dem).name == CUSTOM["elevation"]
            imported_image = land_image is not None and Path(land_image).name == CUSTOM["imagery"]
        except LandscapeError as error:
            log(str(error))
    if reference is None and found["reference"]:
        reference = _heights(found["reference"], grid)

    dem = _heights(base, grid)
    dem_valid = _clean_mask(np.isfinite(dem))
    if dem_valid.sum() < 100:
        raise ValueError("This DEM has too little valid surface for a fly-through.")
    dem_surface = _fill_surface(dem, dem_valid, reference, imported_dem)

    centre, along, length, breadth = survey_axes(dem_valid, dem_surface, cell)
    span = max(length, breadth)
    low, high = np.percentile(dem[dem_valid], [2, 98])
    exaggeration = exaggeration_for(high - low, span)
    floor = float(np.percentile(dem[dem_valid], 1))
    log(f"Survey about {length:.0f} × {breadth:.0f} m with {high - low:.0f} m of relief; "
        f"heights exaggerated {exaggeration:g}×")

    def lifted(surface, smoothing=0.7):
        return ((gaussian_filter(surface, smoothing) - floor) * exaggeration).astype(np.float32)

    jobs = []
    dem_z = lifted(dem_surface)
    path_z = dem_z
    heading = math.atan2(along[1], along[0])
    if found["ortho"] is not None:
        check()
        progress(5, "Reading the ortho")
        log(f"Reading {found['ortho'].name}")
        surface_path = found["dsm"] or base
        if surface_path == base:
            surface, surface_valid = dem_surface, dem_valid
        else:
            raw = _heights(surface_path, grid)
            surface_valid = _clean_mask(np.isfinite(raw))
            surface = _fill_surface(raw, surface_valid, reference, imported_dem)
        cells = _imported_cells(land_image, grid, texture_cells, preview) if imported_image else texture_cells
        texture_grid = _grid(base, cells, margin=margin if landscape else 0.0)
        rgb, seen = _imagery(found["ortho"], texture_grid)
        seen &= _on_texture(surface_valid, grid, texture_grid) > 0.5
        if landscape and land_image is not None:
            land_rgb, land_seen = _landscape_rgb(land_image, texture_grid)
            rgb, seen = _drape_landscape(rgb, seen, land_rgb, land_seen)
        if seen.any():
            if not landscape:
                rgb, seen = fill_gaps(rgb, seen)
            light = ground_light(surface, cell, exaggeration)
            shade = _on_texture(_shade(surface, cell, exaggeration), grid, texture_grid)
            texture = ortho_texture(rgb, seen, shade, _on_texture(light, grid, texture_grid))
            surface_z = lifted(surface, 1.2)
            path_z = np.maximum(dem_z, surface_z)
            fade_valid = surface_valid | dem_valid
            if landscape:
                fade_valid = fade_valid | (_on_texture(seen, texture_grid, grid) > 0.5)
            fine = (None, None, None)
            if not preview:
                check()
                progress(6, "Draping the survey ortho")
                left, bottom, right, top = grid["survey"]
                fine = _fine_ortho_layer(
                    found["ortho"], surface_path, grid, surface, surface_valid, exaggeration,
                    max(right - left, top - bottom), log)[:3]
            jobs.append(("orthomosaic", "Ortho", Terrain(
                surface_z, cell, texture, _placement(grid, texture_grid), light,
                surroundings(fade_valid, cell, span), span,
                fine_texture=fine[0], fine_placement=fine[1], fine_weight=fine[2])))
        del rgb
    check()
    progress(8, "Shading the DEM")
    cells = max(400, texture_cells * 3 // 4)
    if imported_dem:
        cells = _imported_cells(land_dem, grid, cells, preview)
    dem_grid = _grid(base, cells, margin=margin if landscape else 0.0)
    fine = _heights(base, dem_grid)
    fine_valid = np.isfinite(fine) & (_on_texture(dem_valid, grid, dem_grid) > 0.5)
    if landscape and land_dem is not None:
        land_fine = _heights(land_dem, dem_grid)
        fine = np.where(fine_valid, fine, land_fine)
        fine_valid |= np.isfinite(land_fine)
    fine = np.where(np.isfinite(fine), fine, _on_texture(dem_surface, grid, dem_grid)).astype(np.float32)
    fine_valid |= _on_texture(_footprint(dem_valid), grid, dem_grid) > 0.5
    light = ground_light(dem_surface, cell, exaggeration)
    texture = dem_texture(fine, fine_valid, dem_grid["cell"], _on_texture(light, grid, dem_grid))
    title = "Bare-ground DEM" if found["dtm"] else "Surface DEM"
    dem_fine = (None, None, None)
    if not preview:
        check()
        progress(9, "Shading the survey DEM")
        left, bottom, right, top = grid["survey"]
        dem_fine = _fine_dem_layer(
            base, grid, dem_surface, dem_valid, exaggeration,
            max(right - left, top - bottom), log)[:3]
    shown = fine_valid if landscape else dem_valid
    jobs.append(("dem", title, Terrain(dem_z, cell, texture, _placement(grid, dem_grid), light,
                                       surroundings(shown, cell, span), span,
                                       fine_texture=dem_fine[0], fine_placement=dem_fine[1],
                                       fine_weight=dem_fine[2])))

    scene = {
        "run": run,
        "jobs": jobs,
        "grid": grid,
        "west": grid["west"],
        "south": grid["south"],
        "cell": cell,
        "span": span,
        "length": length,
        "breadth": breadth,
        "relief": float(high - low),
        "floor": floor,
        "exaggeration": exaggeration,
        "path_z": path_z,
        "valid": dem_valid,
        "centre": centre,
        "heading": heading,
        "filled": filled,
        "landscape": landscape,
        "imported": imported_dem or imported_image,
        "preview_job": jobs[0],
    }
    progress(10, "Scene ready")
    return scene


def render_scene(scene, eye, aim, size=(960, 540), fov=FOV, bank=0.0):
    """Draw one preview frame from the prepared scene."""
    width, height = (int(v) // 2 * 2 for v in size)
    key, label_text, terrain = scene["preview_job"]
    return terrain.render(eye, aim, width, height, fov=fov, bank=bank)


def build_flythrough(run, out=None, seconds=24.0, size=MOVIE_SIZE, log=print, progress=None,
                     should_stop=None, filled=True, landscape=False, shots=None, high=False,
                     include_dem=True, include_ortho=True, auto_bank=None,
                     overlays=None):
    """Render the orthomosaic and DEM fly-throughs. Returns the video paths."""
    run = Path(run).expanduser()
    out = Path(out) if out else run / "products"
    out.mkdir(parents=True, exist_ok=True)
    width, height = (int(v) // 2 * 2 for v in size)
    progress = progress or (lambda *_: None)
    should_stop = should_stop or (lambda: False)

    def check():
        if should_stop():
            raise Stopped("Fly-through stopped.")

    saved = load_path(run) if shots is None else None
    if shots is None and saved:
        shots = [] if saved.get("auto") else saved.get("shots")
        if auto_bank is None:
            auto_bank = saved.get("auto_bank", True)
        if overlays is None:
            overlays = saved.get("overlays")
        filled = saved.get("filled", filled)
        landscape = saved.get("landscape", landscape)
        seconds = saved.get("seconds", seconds)
    scene = prepare_scene(run, filled=filled, landscape=landscape, preview=False, high=high,
                          log=log, progress=progress, should_stop=should_stop)
    jobs = []
    for job in scene["jobs"]:
        if job[0] == "orthomosaic" and include_ortho:
            jobs.append(job)
        elif job[0] == "dem" and include_dem:
            jobs.append(job)
    if not jobs:
        raise ValueError("Choose the ortho movie, the DEM movie, or both.")
    frames = max(2, round(seconds * FPS))
    eyes, aims, fovs, banks = flight_path(
        scene, frames, shots, auto_bank=True if auto_bank is None else bool(auto_bank),
        seconds=seconds, aspect=width / height)
    log(f"Flying {len(shots)} user shots" if shots else "Flying the automatic camera path")
    overlays = overlay_settings(overlays)
    wanted = [key for key in OVERLAY_TEXT if key in overlays["show"]]
    facts = survey_facts(run) if any(key not in overlays["text"] for key in wanted) else {}
    for key in wanted:
        if not (overlays["text"].get(key) or facts.get(key)):
            log(f"{dict(OVERLAYS)[key]} was not found for this run, so that overlay is left out")

    written = []
    total = frames * len(jobs)
    done = 0
    for key, label_text, terrain in jobs:
        check()
        suffix = "_high" if high else ""
        target = out / f"flythrough_{key}{suffix}.mp4"
        log(f"Rendering {target.name} at {width}×{height}")
        overlay = Overlay(width, height, overlays, scene, (key, label_text, terrain), facts)
        video = Video(target, width, height, crf=16 if high else 20)
        still = None
        try:
            for i in range(frames):
                check()
                frame = overlay.draw(terrain.render(eyes[i], aims[i], width, height, fov=fovs[i],
                                                    bank=banks[i]),
                                     eyes[i], aims[i], bank=float(banks[i]))
                fade = min(1.0, (i + 1) / (FPS / 2), (frames - i) / (FPS / 2))
                if i == frames // 2:
                    still = frame.copy()
                if fade < 1:
                    frame = (frame * fade).astype(np.uint8)
                video.write(frame)
                done += 1
                if i % 10 == 0:
                    progress(10 + int(89 * done / total), f"Rendering {label_text.lower()} fly-through")
        except BaseException:
            video.close(keep=False)
            raise
        video.close()
        Image.fromarray(still).save(out / f"flythrough_{key}{suffix}.jpg", quality=92 if high else 90)
        log(f"{target.stat().st_size / 1e6:.1f} MB  {target}")
        written.append(target)
    progress(100, "Fly-through ready")
    return written


def main():
    parser = argparse.ArgumentParser(description="Make fly-through movies of an ortho and DEM.")
    parser.add_argument("run", nargs="?", default=str(Path.home() / "DroneDEM_runs/full"),
                        help="reconstruction run folder")
    parser.add_argument("--out", type=Path, help="folder for the movies (default: the run's products)")
    parser.add_argument("--seconds", type=float, default=24.0, help="length of each movie")
    parser.add_argument("--size", default="1920x1080", help="frame size, such as 1280x720")
    parser.add_argument("--high", action="store_true",
                        help="write the highest-resolution 8K movie")
    parser.add_argument("--unfilled", action="store_true",
                        help="use the measured DEM and ortho, without gap fill")
    parser.add_argument("--landscape", action="store_true",
                        help="fill the surrounding land with USGS or imported elevation and imagery")
    parser.add_argument("--auto-path", action="store_true",
                        help="ignore a saved user path and use the automatic camera path")
    parser.add_argument("--no-bank", action="store_true",
                        help="keep the camera level through turns")
    parser.add_argument("--overlays", metavar="LIST",
                        help="comma-separated overlays to draw: "
                             + ", ".join(key for key, _ in OVERLAYS) + ", all, or none")
    parser.add_argument("--ortho-only", action="store_true",
                        help="write only the ortho movie")
    parser.add_argument("--dem-only", action="store_true",
                        help="write only the DEM movie")
    args = parser.parse_args()
    try:
        size = tuple(int(v) for v in args.size.lower().split("x"))
        if len(size) != 2 or min(size) < 64:
            raise ValueError
    except ValueError:
        parser.error("--size should look like 1920x1080")
    overlays = None
    if args.overlays is not None:
        keys = [key for key, _ in OVERLAYS]
        chosen = [k.strip().lower() for k in args.overlays.split(",") if k.strip()]
        chosen = keys if chosen == ["all"] else [] if chosen == ["none"] else chosen
        unknown = [k for k in chosen if k not in keys]
        if unknown:
            parser.error(f"unknown overlay {unknown[0]}; choose from {', '.join(keys)}")
        saved = load_path(Path(args.run).expanduser()) or {}
        overlays = {"show": chosen, "text": overlay_settings(saved.get("overlays"))["text"]}
    try:
        if args.high:
            size = HIGH_SIZE
        if args.ortho_only and args.dem_only:
            parser.error("Use only one of --ortho-only and --dem-only")
        build_flythrough(args.run, args.out, args.seconds, size,
                         filled=not args.unfilled, landscape=args.landscape,
                         shots=[] if args.auto_path else None, high=args.high,
                         include_ortho=not args.dem_only, include_dem=not args.ortho_only,
                         auto_bank=False if args.no_bank else None, overlays=overlays)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

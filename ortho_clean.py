#!/usr/bin/env python3
"""
Clean up a finished orthomosaic so it reads as one image, and fill its gaps.

Usage: python ortho_clean.py [run folder] [--strength 1] [--gap 100] [--no-balance] [--no-fill]
       (default: ~/DroneDEM_runs/full)

  --strength S   how strongly to even out brightness and colour between photos (0 to 1)
  --gap N        fill gaps up to about N metres across; 0 fills every enclosed gap

The original orthomosaic is kept. A run writes:
  results/orthomosaic_clean.tif   the cleaned orthomosaic
  products/orthomosaic_clean.png  a preview of it

Colour balancing compares the overlapping photos of the same ground. It removes each photo's
exposure difference, the lens vignetting and the sun's bright spot, and keeps the fine detail
of the original orthomosaic. Gaps are filled from the photos wherever a photo saw that ground;
anything left is filled with texture borrowed from the surroundings.
"""

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

from surface_products import _nearest_fill, gaps_to_fill

BINS = 16
VIEW_LIMIT = 0.8
TILE = 1024


class Stopped(Exception):
    """The user stopped the clean-up."""


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _log(rgb):
    return np.log(np.maximum(np.asarray(rgb, np.float32), 2.0))


def _blur(values, known, sigma):
    """Gaussian blur that ignores unknown cells."""
    weight = known.astype(np.float32)
    if sigma > 8:
        factor = int(sigma // 4)
        shape = (max(2, values.shape[0] // factor), max(2, values.shape[1] // factor))
        small = cv2.resize(values * weight[..., None], shape[::-1], interpolation=cv2.INTER_AREA)
        small_w = cv2.resize(weight, shape[::-1], interpolation=cv2.INTER_AREA)
        s = sigma / factor
        out = cv2.GaussianBlur(small, (0, 0), s) / np.maximum(
            cv2.GaussianBlur(small_w, (0, 0), s), 1e-5)[..., None]
        return cv2.resize(out, values.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    out = cv2.GaussianBlur(values * weight[..., None], (0, 0), sigma)
    return out / np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma), 1e-5)[..., None]


def _spread(values, known):
    """Fill unknown cells smoothly from the known ones around them."""
    weight = known.astype(np.float32)
    pyramid = [(values * weight[..., None], weight)]
    while min(pyramid[-1][1].shape) > 2:
        v, w = pyramid[-1]
        size = (max(1, w.shape[1] // 2), max(1, w.shape[0] // 2))
        pyramid.append((cv2.resize(v, size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0], 3),
                        cv2.resize(w, size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0])))
    mean = values[known].mean(axis=0) if known.any() else np.zeros(3, np.float32)
    filled = np.broadcast_to(mean, pyramid[-1][0].shape).astype(np.float32)
    for v, w in reversed(pyramid):
        below = cv2.resize(filled, w.shape[::-1], interpolation=cv2.INTER_LINEAR).reshape(*w.shape, 3)
        own = v / np.maximum(w, 1e-6)[..., None]
        share = np.clip(w * 2, 0, 1)[..., None]
        filled = (own * share + below * (1 - share)).astype(np.float32)
        if min(w.shape) > 3:
            filled = cv2.GaussianBlur(filled, (0, 0), 0.8)
    return np.where(known[..., None], values, filled).astype(np.float32)


def _mean(keys, values, count, weights):
    total = np.bincount(keys, weights, count)
    sums = np.stack([np.bincount(keys, values[:, k] * weights, count) for k in range(3)], 1)
    return (sums / np.maximum(total, 1e-6)[:, None]).astype(np.float32), total


def _bins(coords):
    i = np.clip((coords[..., 0] * BINS).astype(np.int32), 0, BINS - 1)
    j = np.clip((coords[..., 1] * BINS).astype(np.int32), 0, BINS - 1)
    return j * BINS + i


def _lookup(table, coords):
    """Bilinear lookup in a BINS x BINS table."""
    grid = table.reshape(BINS, BINS, 3)
    shape = coords.shape[:-1]
    coords = np.clip(np.nan_to_num(coords, nan=0.5, posinf=1.0, neginf=0.0), 0, 1)
    x = (coords[..., 0] * BINS - 0.5).astype(np.float32).reshape(1, -1) if coords.ndim == 2 \
        else (coords[..., 0] * BINS - 0.5).astype(np.float32)
    y = (coords[..., 1] * BINS - 0.5).astype(np.float32).reshape(x.shape)
    if x.size > 30000 and x.shape[0] == 1:
        n = x.size
        width = 4096
        pad = (-n) % width
        xs = np.pad(x[0], (0, pad)).reshape(-1, width)
        ys = np.pad(y[0], (0, pad)).reshape(-1, width)
        return cv2.remap(grid, xs, ys, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:n]
    return cv2.remap(grid, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(*shape, 3)


def _upsample(field, window, factor):
    """Sample a coarse field at the full-resolution pixels of `window`."""
    rows, cols = int(window.height), int(window.width)
    c0 = int(np.clip(int(window.col_off / factor) - 2, 0, field.shape[1] - 1))
    r0 = int(np.clip(int(window.row_off / factor) - 2, 0, field.shape[0] - 1))
    c1 = int(np.clip(int((window.col_off + cols) / factor) + 3, c0 + 1, field.shape[1]))
    r1 = int(np.clip(int((window.row_off + rows) / factor) + 3, r0 + 1, field.shape[0]))
    patch = np.ascontiguousarray(field[r0:r1, c0:c1], np.float32)
    x = ((window.col_off + np.arange(cols) + 0.5) / factor - 0.5 - c0).astype(np.float32)
    y = ((window.row_off + np.arange(rows) + 0.5) / factor - 0.5 - r0).astype(np.float32)
    mx, my = np.meshgrid(x, y)
    return cv2.remap(patch, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# --------------------------------------------------------------------------
# Photos
# --------------------------------------------------------------------------

class Photos:
    """The solved cameras and undistorted photos of a run."""

    def __init__(self, run, transform, shape, factor, surface):
        model = json.loads((Path(run) / "cameras.json").read_text())
        self.folder = Path(run) / "undistorted" / "images"
        self.offset = np.array(model["offset"], float)
        self.cameras = model["cameras"]
        self.names = sorted(self.cameras)
        self.centers = np.array([self.cameras[n]["center"] for n in self.names], float)
        self.rotations = [np.array(self.cameras[n]["rotation"], float) for n in self.names]
        self.resolution = transform.a
        self.west = transform.c - self.offset[0]
        self.north = transform.f - self.offset[1]
        self.factor = factor
        self.cell = self.resolution * factor
        self.shape = shape
        self.surface = (surface - self.offset[2]).astype(np.float32)
        first = self.cameras[self.names[0]]
        self.height = max(1.0, float(np.median(self.centers[:, 2]) - np.median(self.surface)))
        self.footprint = max(first["size"]) / first["k"][0] * self.height
        self.reach = 0.5 * np.hypot(*first["size"]) / first["k"][0] * self.height * 1.3
        self.gain = np.zeros((len(self.names), 3), np.float32)
        self.vignette = np.zeros((BINS * BINS, 3), np.float32)
        self.sun = np.zeros((BINS * BINS, 3), np.float32)
        self.photo = lru_cache(maxsize=48)(self._read)
        per_photo = (self.footprint / self.cell) ** 2 * min(first["size"]) / max(first["size"])
        self.stride = max(1, int(np.ceil(per_photo * len(self.names) / 15_000_000)))

    @staticmethod
    def present(run):
        run = Path(run)
        folder = run / "undistorted" / "images"
        if not (run / "cameras.json").exists() or not folder.is_dir():
            return False
        cameras = json.loads((run / "cameras.json").read_text()).get("cameras") or {}
        return bool(cameras) and all((folder / name).exists() for name in list(cameras)[:20])

    def _read(self, name):
        image = cv2.imread(str(self.folder / name))
        if image is None:
            raise RuntimeError(f"Could not read {self.folder / name}")
        return image[..., ::-1].copy()

    def project(self, i, gx, gy, gz):
        camera = self.cameras[self.names[i]]
        r, c = self.rotations[i], self.centers[i]
        fx, fy, cx, cy = camera["k"]
        dx, dy, dz = gx - c[0], gy - c[1], gz - c[2]
        depth = r[2, 0] * dx + r[2, 1] * dy + r[2, 2] * dz
        with np.errstate(divide="ignore", invalid="ignore"):
            u = fx * (r[0, 0] * dx + r[0, 1] * dy + r[0, 2] * dz) / depth + cx
            v = fy * (r[1, 0] * dx + r[1, 1] * dy + r[1, 2] * dz) / depth + cy
        w, h = camera["size"]
        valid = (depth > 1) & (u > 4) & (v > 4) & (u < w - 4) & (v < h - 4)
        return u, v, valid, dx, dy, dz

    def correction(self, i, u, v, dx, dy, dz):
        w, h = self.cameras[self.names[i]]["size"]
        uv = np.stack([u / w, v / h], -1)
        view = np.stack([dx / -dz, dy / -dz], -1)
        view = (view + VIEW_LIMIT) / (2 * VIEW_LIMIT)
        return self.gain[i] + _lookup(self.vignette, uv) + _lookup(self.sun, view)

    def _observe(self, i):
        name = self.names[i]
        image = cv2.imread(str(self.folder / name), cv2.IMREAD_REDUCED_COLOR_8)
        if image is None:
            return None
        image = image[..., ::-1].astype(np.float32)
        w, h = self.cameras[name]["size"]
        metres_per_px = self.footprint / max(image.shape[:2])
        sigma = 0.5 * self.cell / metres_per_px
        if sigma > 0.3:
            image = cv2.GaussianBlur(image, (0, 0), sigma)
        cx, cy = self.centers[i, :2]
        rows, cols = self.shape
        c0 = max(0, int((cx - self.reach - self.west) / self.cell))
        c1 = min(cols, int((cx + self.reach - self.west) / self.cell) + 1)
        r0 = max(0, int((self.north - cy - self.reach) / self.cell))
        r1 = min(rows, int((self.north - cy + self.reach) / self.cell) + 1)
        if c1 <= c0 or r1 <= r0:
            return None
        rr, cc = np.mgrid[r0:r1, c0:c1]
        gx = self.west + (cc + 0.5) * self.cell
        gy = self.north - (rr + 0.5) * self.cell
        u, v, valid, dx, dy, dz = self.project(i, gx, gy, self.surface[r0:r1, c0:c1])
        if not valid.any():
            return None
        sx, sy = image.shape[1] / w, image.shape[0] / h
        sample = cv2.remap(image, np.nan_to_num(u * sx - 0.5).astype(np.float32),
                           np.nan_to_num(v * sy - 0.5).astype(np.float32), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        valid &= (rr + cc) % self.stride == 0
        cells = (rr[valid] * cols + cc[valid]).astype(np.int32)
        uv = np.stack([u[valid] / w, v[valid] / h], 1).astype(np.float32)
        view = np.stack([dx[valid] / -dz[valid], dy[valid] / -dz[valid]], 1).astype(np.float32)
        return cells, np.full(len(cells), i, np.int32), _log(sample[valid]), uv, view

    def balance(self, log=print, progress=lambda f: None, check=lambda: None, workers=8):
        """Fit the colour model and return the consensus image on the coarse grid."""
        log(f"Comparing {len(self.names)} overlapping photos")
        parts = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n, part in enumerate(pool.map(self._observe, range(len(self.names))), 1):
                check()
                if part is not None:
                    parts.append(part)
                if n % 25 == 0:
                    progress(n / len(self.names))
        if not parts:
            raise ValueError("None of the photos overlap the orthomosaic.")
        cells, pid, value, uv, view = (np.concatenate(a) for a in zip(*parts))
        del parts
        total = self.shape[0] * self.shape[1]
        count = np.bincount(cells, minlength=total)
        view_uv = (view + VIEW_LIMIT) / (2 * VIEW_LIMIT)

        step = max(1, len(cells) // 3_000_000)
        pick = np.flatnonzero(((cells // self.stride) % step == 0) & (count[cells] >= 2))
        if len(pick) > 1000:
            _, ci = np.unique(cells[pick], return_inverse=True)
            p, y = pid[pick], value[pick]
            ub, sb = _bins(uv[pick]), _bins(view_uv[pick])
            n_cells, n_photos = ci.max() + 1, len(self.names)
            weight = np.ones(len(pick), np.float32)
            for _ in range(8):
                check()
                target = y - self.vignette[ub] - self.sun[sb]
                A = sparse.csr_matrix((weight.astype(np.float64), (ci, p)), shape=(n_cells, n_photos))
                per_cell = np.asarray(A.sum(1)).ravel()
                per_photo = np.asarray(A.sum(0)).ravel()
                L = sparse.diags(per_photo) - A.T @ sparse.diags(1 / np.maximum(per_cell, 1e-9)) @ A
                reg = 0.01 * np.median(per_photo[per_photo > 0])
                mean, _ = _mean(ci, target, n_cells, weight)
                rhs = np.stack([np.bincount(p, weight * (target[:, k] - mean[ci, k]), n_photos)
                                for k in range(3)], 1)
                self.gain = spsolve((L + sparse.eye(n_photos) * reg).tocsc(), rhs).astype(np.float32)
                self.gain -= np.median(self.gain, axis=0)
                ground, _ = _mean(ci, target - self.gain[p], n_cells, weight)
                residual = y - ground[ci] - self.gain[p]
                error = np.abs(residual - self.vignette[ub] - self.sun[sb]).mean(1)
                weight = (1 / (1 + (error / 0.08) ** 2)).astype(np.float32)
                self.vignette = self._table(ub, residual - self.sun[sb], weight)
                self.sun = self._table(sb, residual - self.vignette[ub], weight)

        corrected = value - self.gain[pid] - _lookup(self.vignette, uv) - _lookup(self.sun, view_uv)
        away = np.hypot(view[:, 0], view[:, 1])
        weight = (np.exp(-(away / 0.35) ** 2) + 1e-3).astype(np.float32)
        consensus, seen = _mean(cells, corrected, total, weight)
        consensus, seen = consensus.reshape(*self.shape, 3), (seen > 0).reshape(self.shape)
        if self.stride > 1:
            filled = ndimage.binary_closing(seen, iterations=self.stride)
            consensus = _spread(consensus, seen)
            seen = filled | seen
        return consensus, seen

    @staticmethod
    def _table(keys, values, weight):
        table, total = _mean(keys, values, BINS * BINS, weight)
        ok = total > 0.01 * total.max()
        table[~ok] = 0
        grid = ndimage.gaussian_filter(table.reshape(BINS, BINS, 3), (1, 1, 0)).reshape(-1, 3)
        return (grid - grid[ok].mean(0)).astype(np.float32)

    def render(self, window, wanted, blend=4.0):
        """Draw the corrected photos over the `wanted` pixels of a window."""
        rows, cols = int(window.height), int(window.width)
        x = self.west + (window.col_off + np.arange(cols) + 0.5) * self.resolution
        y = self.north - (window.row_off + np.arange(rows) + 0.5) * self.resolution
        gx, gy = np.meshgrid(x.astype(np.float32), y.astype(np.float32))
        gz = _upsample(self.surface, window, self.factor)
        middle = np.array([x.mean(), y.mean()])
        near = np.hypot(*(self.centers[:, :2] - middle).T) < self.reach + TILE * self.resolution
        nearest = np.full((rows, cols), np.inf, np.float32)
        seen = []
        for i in np.flatnonzero(near):
            u, v, valid, dx, dy, dz = self.project(i, gx, gy, gz)
            valid &= wanted
            if not valid.any():
                continue
            away = np.where(valid, np.hypot(dx, dy), np.inf).astype(np.float32)
            nearest = np.minimum(nearest, away)
            seen.append((i, away))
        total = np.zeros((rows, cols), np.float32)
        colour = np.zeros((rows, cols, 3), np.float32)
        for i, away in seen:
            with np.errstate(invalid="ignore"):
                extra = away - nearest
            weight = np.where(extra < blend, 1 - extra / blend, 0).astype(np.float32)
            if not weight.any():
                continue
            u, v, _, dx, dy, dz = self.project(i, gx, gy, gz)
            u = np.nan_to_num(u).astype(np.float32)
            v = np.nan_to_num(v).astype(np.float32)
            sample = cv2.remap(self.photo(self.names[i]), u - 0.5, v - 0.5, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            with np.errstate(divide="ignore", invalid="ignore"):
                fixed = _log(sample) - np.nan_to_num(self.correction(i, u, v, dx, dy, dz))
            colour += fixed * weight[..., None]
            total += weight
        done = total > 0
        colour[done] /= total[done][:, None]
        return colour, done


# --------------------------------------------------------------------------
# Colour balancing
# --------------------------------------------------------------------------

def balance_from_photos(mosaic, known, consensus, seen, cell, footprint, strength):
    """Log-gain field that moves the mosaic toward the consensus of the photos."""
    both = known & seen
    difference = consensus - mosaic
    fine = max(1.0, 0.035 * footprint / cell)
    broad = max(fine * 4, 0.6 * footprint / cell)
    drift = _blur(difference, both, broad)
    drift = _spread(drift, ndimage.binary_dilation(both, iterations=max(1, int(broad / 2))))
    local = _blur(difference, both, fine)
    gain = np.clip(local - drift, -0.7, 0.7) * strength
    gain = _spread(gain, both)
    return gain.astype(np.float32), drift.astype(np.float32)


def balance_from_mosaic(mosaic, known, cell, footprint, strength):
    """Without the photos, gently flatten brightness swings at the scale of one photo."""
    fine = max(1.0, 0.12 * footprint / cell)
    broad = max(fine * 3, 0.6 * footprint / cell)
    swing = _blur(mosaic, known, fine) - _blur(mosaic, known, broad)
    gain = -np.clip(swing, -0.4, 0.4) * 0.6 * strength
    return _spread(gain, known)


# --------------------------------------------------------------------------
# Gaps
# --------------------------------------------------------------------------

def find_gaps(known, cell, size):
    """Gaps to fill: enclosed holes up to `size` metres across and narrow notches at the edge."""
    bridge = 15.0 if size <= 0 else min(max(size / 4, 2.0), 15.0)
    gaps = gaps_to_fill(known, cell, bridge=bridge)
    if size <= 0 or not gaps.any():
        return gaps
    labels, count = ndimage.label(gaps)
    depth = ndimage.distance_transform_edt(gaps) * cell
    widest = ndimage.maximum(depth, labels, np.arange(1, count + 1))
    keep = np.concatenate([[False], np.asarray(widest) * 2 <= size])
    return keep[labels]


def texture_sources(known, gaps, low, cell):
    """For each gap, an offset to nearby ground whose texture can be borrowed."""
    # Group specks that sit close together so they share one texture source.
    grouped = ndimage.binary_dilation(gaps, iterations=3) if gaps.any() else gaps
    labels, count = ndimage.label(grouped)
    labels = np.where(gaps, labels, 0)
    offsets = np.zeros((count + 1, 2), np.int32)
    rows, cols = known.shape
    for n, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        r, c = np.nonzero(labels[box] == n)
        r, c = r + box[0].start, c + box[1].start
        if len(r) > 400:
            pick = np.linspace(0, len(r) - 1, 400).astype(int)
            r, c = r[pick], c[pick]
        extent = max(box[0].stop - box[0].start, box[1].stop - box[1].start)
        target = low[r, c]
        best, best_score = (0, 0), np.inf
        for scale in (1.0, 1.5, 2.2, 3.0):
            distance = max(4, int(extent * scale) + 2)
            for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                dr, dc = int(round(distance * np.sin(angle))), int(round(distance * np.cos(angle)))
                rr, cc = r + dr, c + dc
                inside = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
                if inside.mean() < 0.9:
                    continue
                rr, cc = rr[inside], cc[inside]
                ok = known[rr, cc]
                if ok.mean() < 0.8:
                    continue
                mismatch = np.abs(low[rr[ok], cc[ok]] - target[inside][ok]).mean()
                score = mismatch + 0.5 * (1 - ok.mean()) + 0.02 * scale
                if score < best_score:
                    best, best_score = (dr, dc), score
        offsets[n] = best
    return labels.astype(np.int32), offsets


# --------------------------------------------------------------------------
# Running the clean-up
# --------------------------------------------------------------------------

def _surface(results, transform, crs, shape, factor):
    for name in ("dsm_filled.tif", "dsm.tif", "dtm_filled.tif", "dtm.tif"):
        path = results / name
        if path.exists():
            break
    else:
        raise FileNotFoundError(f"No DEM was found in {results}.")
    with rasterio.open(path) as src:
        scale = min(1.0, 2 * max(shape) / max(src.width, src.height))
        h, w = max(2, int(src.height * scale)), max(2, int(src.width * scale))
        data = src.read(1, out_shape=(h, w), masked=True, resampling=Resampling.average)
        data = data.astype(np.float32).filled(np.nan)
        src_t = src.transform * src.transform.scale(src.width / w, src.height / h)
        out = np.full(shape, np.nan, np.float32)
        reproject(data, out, src_transform=src_t, src_crs=src.crs, src_nodata=np.nan,
                  dst_transform=transform * transform.scale(factor), dst_crs=crs,
                  dst_nodata=np.nan, resampling=Resampling.bilinear)
    return cv2.GaussianBlur(_nearest_fill(out), (0, 0), 0.7)


def clean_orthomosaic(run, strength=1.0, gap=100.0, balance=True, fill=True, out=None,
                      log=print, progress=None, should_stop=None, workers=8):
    """Write a cleaned copy of a run's orthomosaic. Returns the preview picture."""
    run = Path(run).expanduser()
    results = run / "results"
    source = results / "orthomosaic.tif"
    if not source.exists():
        raise FileNotFoundError(f"No orthomosaic was found in {results}. Build the survey first.")
    if not (balance or fill):
        raise ValueError("Choose colour balancing, gap filling, or both.")
    progress = progress or (lambda *_: None)
    should_stop = should_stop or (lambda: False)

    def check():
        if should_stop():
            raise Stopped("Orthomosaic clean-up stopped.")

    target_dir = Path(out) if out else results
    preview_dir = Path(out) if out else run / "products"
    target_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "orthomosaic_clean.tif"

    progress(2, "Reading the orthomosaic")
    with rasterio.open(source) as src:
        transform, crs, width, height = src.transform, src.crs, src.width, src.height
        resolution = transform.a
        # About 1 m cells, fewer on very large surveys.
        factor = max(1, int(round(1.0 / resolution)))
        factor = max(factor, int(np.ceil(max(width, height) / 2500)))
        shape = (height // factor, width // factor)
        window = Window(0, 0, shape[1] * factor, shape[0] * factor)
        rgb = src.read([1, 2, 3], window=window, out_shape=(3, *shape),
                       resampling=Resampling.average).transpose(1, 2, 0)
        cover = src.dataset_mask(window=window, out_shape=shape, resampling=Resampling.average)
    cell = resolution * factor
    known = cover > 250
    if known.sum() < 100:
        raise ValueError("This orthomosaic has too little imagery to clean up.")
    mosaic = _log(rgb)

    photos = None
    footprint = 100.0
    gain = np.zeros((*shape, 3), np.float32)
    drift = np.zeros((*shape, 3), np.float32)
    seen = np.zeros(shape, bool)
    if Photos.present(run):
        surface = _surface(results, transform, crs, shape, factor)
        photos = Photos(run, transform, shape, factor, surface)
        footprint = photos.footprint
        consensus, seen = photos.balance(
            log=log, check=check, workers=workers,
            progress=lambda f: progress(5 + int(25 * f), "Comparing overlapping photos"))
        gain, drift = balance_from_photos(mosaic, known, consensus, seen, cell, footprint,
                                          strength if balance else 0.0)
        if not balance:
            # Gaps drawn from photos still need to match the untouched mosaic around them.
            drift = _spread(_blur(consensus - mosaic, known & seen, max(1.0, 0.1 * footprint / cell)),
                            known & seen)
    elif balance:
        log("The original photos are missing, so brightness is evened out from the mosaic alone.")
        gain = balance_from_mosaic(mosaic, known, cell, footprint, strength)
    check()

    cleaned = mosaic + gain
    gaps = np.zeros(shape, bool)
    if fill:
        progress(32, "Finding gaps")
        gaps = find_gaps(cover > 127, cell, gap)
        area = gaps.sum() * cell * cell
        from_photos = (gaps & seen).sum() * cell * cell
        log(f"Filling {area / 1e4:.2f} ha of gaps"
            + (f", {from_photos / 1e4:.2f} ha of it from the photos" if photos else ""))
    present = cover > 127
    region = np.zeros(shape, bool)
    region_f = np.zeros(shape, np.float32)
    if fill:
        footprint_mask = present | gaps
        # A smooth outline of the filled area, limited to the neighbourhood of the gaps.
        outline = cv2.GaussianBlur(footprint_mask.astype(np.float32), (0, 0), 0.8)
        nearby = ndimage.binary_dilation(gaps, iterations=4) if gaps.any() else gaps
        # Specks and slivers smaller than a coarse cell inside the imagery are filled too.
        interior = ndimage.binary_erosion(footprint_mask, iterations=1)
        region = nearby | (interior & (cover < 255))
        region_f = np.where(region, np.where(interior, 1.0, outline), 0).astype(np.float32)
    low = _spread(_blur(cleaned, known, 1.5), known)
    low = np.where(known[..., None], low, cv2.GaussianBlur(low, (0, 0), 2.0))
    labels, offsets = texture_sources(known, region & ~seen, low, cell)
    owner_map = _nearest_fill(np.where(labels > 0, labels, np.nan)).astype(np.int32) \
        if labels.any() else labels
    photo_f = seen.astype(np.float32)

    profile = dict(driver="GTiff", width=width, height=height, count=3, dtype="uint8", crs=crs,
                   transform=transform, tiled=True, blockxsize=512, blockysize=512,
                   compress="jpeg", photometric="ycbcr", jpeg_quality=92, BIGTIFF="IF_SAFER")
    temp = target.with_name(target.stem + ".part.tif")
    local = threading.local()
    handles = []
    lock = threading.Lock()
    feather = max(2.0, 1.0 / resolution)
    detail_sigma = max(2.0, 1.5 * factor)

    def reader():
        if not hasattr(local, "src"):
            local.src = rasterio.open(source)
            with lock:
                handles.append(local.src)
        return local.src

    def read(window):
        src = reader()
        data = src.read([1, 2, 3], window=window, boundless=True).transpose(1, 2, 0)
        mask = src.dataset_mask(window=window, boundless=True) > 0
        return data, mask

    def corrected(window):
        data, mask = read(window)
        if not mask.any():
            return np.zeros((*mask.shape, 3), np.float32), mask
        return _log(data) + _upsample(gain, window, factor), mask

    def synthesize(window, missing):
        rr = np.clip((int(window.row_off) + np.arange(int(window.height))) // factor, 0, shape[0] - 1)
        cc = np.clip((int(window.col_off) + np.arange(int(window.width))) // factor, 0, shape[1] - 1)
        owner = owner_map[np.ix_(rr, cc)]
        ids = np.unique(owner[missing])
        base = _upsample(low, window, factor)
        detail = np.zeros_like(base)
        todo = missing.copy()
        pad = int(2 * detail_sigma)
        inner = (slice(pad, pad + int(window.height)), slice(pad, pad + int(window.width)))

        def borrow(dr, dc, where):
            src_window = Window(window.col_off + dc - pad, window.row_off + dr - pad,
                                window.width + 2 * pad, window.height + 2 * pad)
            patch, ok = corrected(src_window)
            use = ok[inner] & where & todo
            if not use.any():
                return
            smooth = _blur(patch, ok, detail_sigma)
            detail[use] = (patch - smooth)[inner][use]
            todo[use] = False

        for n in ids[ids > 0]:
            dr, dc = (int(v) * factor for v in offsets[n])
            if dr or dc:
                borrow(dr, dc, owner == n)
        for step in (6 * factor, 20 * factor):
            for dr, dc in ((0, step), (step, 0), (0, -step), (-step, 0)):
                if not todo.any():
                    break
                borrow(dr, dc, todo)
        return base + np.clip(detail, -0.8, 0.8)

    def process(window):
        if should_stop():
            return
        image, mask = corrected(window)
        fill_here = np.zeros_like(mask)
        near = None
        if fill:
            r0, c0 = int(window.row_off) // factor, int(window.col_off) // factor
            r1 = (int(window.row_off + window.height)) // factor + 2
            c1 = (int(window.col_off + window.width)) // factor + 2
            around = (slice(max(0, r0 - 2), r1 + 1), slice(max(0, c0 - 2), c1 + 1))
            if present[around].any() or region[around].any():
                pad = max(int(np.ceil(feather)) + 1, 4 * factor)
                wide = Window(window.col_off - pad, window.row_off - pad,
                              window.width + 2 * pad, window.height + 2 * pad)
                wide_mask = reader().dataset_mask(window=wide, boundless=True) > 0
                if wide_mask.all():
                    wide_fill = np.zeros_like(wide_mask)
                else:
                    wide_fill = ~wide_mask & (_upsample(region_f, wide, factor) > 0.5)
                    # Thin slivers the coarse grid misses: holes enclosed by imagery.
                    holes = ndimage.binary_fill_holes(wide_mask | wide_fill) & ~wide_mask & ~wide_fill
                    if holes.any():
                        parts, count = ndimage.label(holes)
                        depth = ndimage.maximum(ndimage.distance_transform_edt(holes), parts,
                                                np.arange(1, count + 1))
                        limit = 3 * cell if gap <= 0 else min(gap, 3 * cell)
                        thin = np.concatenate([[False], np.asarray(depth) * 2 * resolution <= limit])
                        wide_fill |= thin[parts]
                inner = (slice(pad, -pad), slice(pad, -pad))
                fill_here = wide_fill[inner]
                if wide_fill.any():
                    near = ndimage.distance_transform_edt(~wide_fill)[inner]
        if not mask.any() and not fill_here.any():
            return
        if near is not None:
            # Draw the fill a little past the gap so the two can be blended.
            wanted = near <= feather
            patch = np.zeros_like(image)
            filled = np.zeros_like(mask)
            if photos is not None:
                by_photo = wanted & (_upsample(photo_f, window, factor) > 0.5)
                if by_photo.any():
                    drawn, done = photos.render(window, by_photo)
                    patch[done] = drawn[done] - _upsample(drift, window, factor)[done]
                    filled |= done
            rest = wanted & ~filled
            if rest.any():
                made = synthesize(window, rest)
                patch[rest] = made[rest]
                filled |= rest
            mix = np.clip(1 - near / feather, 0, 1).astype(np.float32)
            mix[~filled] = 0
            mix[fill_here] = 1
            image = np.where(filled[..., None], image * (1 - mix[..., None]) + patch * mix[..., None], image)
            mask = mask | fill_here
        out_rgb = np.clip(np.exp(image) + 0.5, 0, 255).astype(np.uint8)
        out_rgb[~mask] = 0
        with lock:
            dst.write(out_rgb.transpose(2, 0, 1), window=window)
            dst.write_mask(mask, window=window)

    windows = [Window(c, r, min(TILE, width - c), min(TILE, height - r))
               for r in range(0, height, TILE) for c in range(0, width, TILE)]
    log(f"Writing {target.name}")
    try:
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True, GDAL_NUM_THREADS="ALL_CPUS"):
            with rasterio.open(temp, "w", **profile) as dst:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for n, _ in enumerate(pool.map(process, windows), 1):
                        if n % 10 == 0:
                            progress(35 + int(60 * n / len(windows)),
                                     f"Cleaning the orthomosaic {n}/{len(windows)} tiles")
            check()
            progress(96, "Building previews")
            with rasterio.open(temp, "r+") as dst:
                dst.build_overviews([2, 4, 8, 16, 32], Resampling.average)
        os.replace(temp, target)
    finally:
        for handle in handles:
            handle.close()
        temp.unlink(missing_ok=True)
        if photos is not None:
            photos.photo.cache_clear()
    preview = _preview(target, preview_dir / "orthomosaic_clean.png", run.name)
    progress(100, "Cleaned orthomosaic ready")
    log(f"{target.stat().st_size / 1e6:.0f} MB  {target}")
    return preview


def _preview(source, path, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib_config  # noqa: F401
    import matplotlib.pyplot as plt

    with rasterio.open(source) as src:
        scale = max(1.0, max(src.width, src.height) / 3000)
        shape = (int(src.height / scale), int(src.width / scale))
        rgb = src.read(out_shape=(3, *shape)).transpose(1, 2, 0)
        mask = src.dataset_mask(out_shape=shape)
        bounds = src.bounds
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(np.dstack([rgb, mask]), extent=(bounds.left, bounds.right, bounds.bottom, bounds.top))
    ax.set(title=f"Cleaned orthomosaic: {name}", xlabel="Easting (m)", ylabel="Northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.grid(False)
    fig.savefig(path, dpi=250)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description="Even out and fill gaps in an orthomosaic.")
    parser.add_argument("run", nargs="?", default=str(Path.home() / "DroneDEM_runs/full"),
                        help="reconstruction run folder")
    parser.add_argument("--strength", type=float, default=1.0, help="colour balancing from 0 to 1")
    parser.add_argument("--gap", type=float, default=100.0,
                        help="largest gap to fill in metres; 0 fills every enclosed gap")
    parser.add_argument("--no-balance", action="store_true", help="leave the colours as they are")
    parser.add_argument("--no-fill", action="store_true", help="leave the gaps empty")
    parser.add_argument("--out", type=Path, help="folder for the results")
    args = parser.parse_args()
    try:
        clean_orthomosaic(args.run, args.strength, args.gap, not args.no_balance,
                          not args.no_fill, args.out)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

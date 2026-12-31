#!/usr/bin/env python3
"""
Turn a DEM into a topographic map with contour lines.

Usage: python topo_map.py [run folder or DEM .tif] [--interval 1] [--feet] [--surface] [--plain]
       (default: ~/DroneDEM_runs/full)

  --interval N   height between contour lines; chosen from the relief if left out
  --feet         contour in feet instead of meters
  --surface      use the surface with plants and objects instead of the bare ground
  --plain        white background instead of soft shading

A run writes to <run folder>/products; a separate DEM writes to a folder beside it:
  topo_map.pdf       printable map, contours stay sharp at any zoom
  topo_map.png       the same map as a picture
  contours.geojson   the contour lines with their heights, for QGIS and other GIS programs

Heights in the DEM are taken to be meters.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib_config  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from contourpy import contour_generator
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke
from rasterio.enums import Resampling
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import calculate_default_transform, reproject, transform, transform_bounds
from scipy.ndimage import (gaussian_filter, label, map_coordinates, maximum_filter,
                           minimum_filter)

from channel_relief import soft_light
from pit_map import _grid_step, _reference_terrain, _scale_length, add_grid, scale_bar
from surface_products import _nearest_fill

FOOT = 0.3048
BROWN = "#8a5a2b"
WATER = "#bcd9ea"
MAX_CELLS = 3000        # longest side of the grid that is contoured
SMOOTHING_M = 1.5       # removes grass and furrow noise that would make contours ragged
SHORTEST_M = 20.0       # specks shorter than this are left out
INDEX_EVERY = 5


def nice_interval(relief):
    """A round contour interval giving roughly 20 to 40 lines."""
    for step in (0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 25, 50, 100):
        if relief / step <= 40:
            return float(step)
    return 200.0


def find_source(source, surface=False):
    """The DEM to draw, the unfilled DEM showing where it was measured, and the output folder."""
    source = Path(source).expanduser()
    if source.is_file():
        return source, None, source.parent / f"{source.stem}_topo", None
    results = source / "results"
    for name in (("dsm", "dtm") if surface else ("dtm", "dsm")):
        if (results / f"{name}_filled.tif").exists():
            return (results / f"{name}_filled.tif", results / f"{name}.tif", source / "products",
                    _reference_terrain(results))
    raise FileNotFoundError(f"No finished DEM in {source}. Build the survey first.")


def load_grid(path):
    """Read a DEM onto a meter grid of at most MAX_CELLS a side."""
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"{path.name} has no coordinate system, so it can't be mapped.")
        crs, bounds = src.crs, src.bounds
        if not crs.is_projected or abs(crs.linear_units_factor[1] - 1) > 1e-6:
            west, south, east, north = transform_bounds(crs, "EPSG:4326", *bounds)
            lon, lat = (west + east) / 2, (south + north) / 2
            zone = min(60, int((lon + 180) // 6) + 1)
            crs = rasterio.crs.CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)
        fine, width, height = calculate_default_transform(src.crs, crs, src.width, src.height,
                                                          *bounds)
        west, south, east, north = array_bounds(height, width, fine)
        cell = max(fine.a, 1.0, max(east - west, north - south) / MAX_CELLS)
        shape = (int(np.ceil((north - south) / cell)), int(np.ceil((east - west) / cell)))
        grid = from_origin(west, north, cell, cell)
        z = np.full(shape, np.nan, "float32")
        method = Resampling.average if cell > fine.a * 1.5 else Resampling.bilinear
        reproject(rasterio.band(src, 1), z, dst_transform=grid, dst_crs=crs,
                  dst_nodata=np.nan, resampling=method)
    if not np.isfinite(z).any():
        raise ValueError(f"{path.name} holds no heights.")
    return z, grid, crs, cell


def match_grid(path, shape, grid, crs, method=Resampling.average):
    out = np.full(shape, np.nan, "float32")
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, 1), out, dst_transform=grid, dst_crs=crs,
                  dst_nodata=np.nan, resampling=method)
    return out


def find_water(terrain, cell, smallest=500.0):
    """Lakes and rivers, which reference terrain stores as perfectly flat areas."""
    solid = np.where(np.isfinite(terrain), terrain, 1e6)
    flat = maximum_filter(solid, 3) - minimum_filter(solid, 3) < 0.005
    flat &= np.isfinite(terrain)
    parts, _ = label(flat)
    big = np.bincount(parts.ravel()) * cell * cell >= smallest
    big[0] = False
    return maximum_filter(big[parts], 3) & np.isfinite(terrain)


def trace(z, guess, grid, levels):
    """Contour lines as (level, points, estimated, hollow), split where the DEM was filled in."""
    cell = grid.a
    x = grid.c + (np.arange(z.shape[1]) + 0.5) * cell
    y = grid.f - (np.arange(z.shape[0]) + 0.5) * cell
    maker = contour_generator(x, y, np.ma.masked_invalid(z))
    for level in levels:
        for points in maker.lines(level):
            length = np.hypot(*np.diff(points, axis=0).T).sum()
            closed = np.array_equal(points[0], points[-1])
            if length < SHORTEST_M:
                continue
            hollow = False
            if closed:
                dx, dy = (points - points[0]).T
                if np.sum(dx[:-1] * dy[1:] - dx[1:] * dy[:-1]) > 0:
                    points = points[::-1]  # clockwise, so the inside is on the right
                way = np.diff(points, axis=0)
                way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
                middle = (points[1:] + points[:-1]) / 2
                side = 0.5 * cell * np.column_stack([way[:, 1], -way[:, 0]])
                inside, outside = (map_coordinates(
                    z, [(y[0] - at[:, 1]) / cell, (at[:, 0] - x[0]) / cell], order=1,
                    mode="nearest") for at in (middle + side, middle - side))
                rise = inside - outside
                hollow = bool(np.isfinite(rise).any() and np.nanmean(rise) < 0)
            rows = np.clip(((grid.f - points[:, 1]) / cell).astype(int), 0, z.shape[0] - 1)
            cols = np.clip(((points[:, 0] - grid.c) / cell).astype(int), 0, z.shape[1] - 1)
            drawn = guess[rows, cols]
            cuts = np.flatnonzero(np.diff(drawn.astype(int))) + 1
            for start, stop in zip(np.r_[0, cuts], np.r_[cuts, len(points)]):
                part = points[start:min(stop + 1, len(points))]  # reach the next part: no gaps
                if len(part) > 1:
                    yield level, part, bool(drawn[start]), hollow


def hollow_ticks(points, spacing, length):
    """Short ticks on the downhill side of a line, the usual sign for a pit or hollow."""
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    count = int(round(along[-1] / spacing))
    if np.array_equal(points[0], points[-1]):
        count = max(4, count)  # small pits still need enough ticks to read
    at = (np.arange(count) + 0.5) * along[-1] / count
    here, ahead, behind = (np.column_stack([np.interp(at + d, along, points[:, k])
                                            for k in (0, 1)]) for d in (0, 1, -1))
    way = ahead - behind
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    return np.stack([here, here + length * np.column_stack([way[:, 1], -way[:, 0]])], axis=1)


def label_spots(points, spacing, room):
    """Straight places along a line for its height label: x, y and text angle."""
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    if along[-1] < 3 * room:
        return
    count = max(1, int(along[-1] // spacing))
    for centre in (np.arange(count) + 0.5) * along[-1] / count:
        best = None
        for shift in np.linspace(-0.3, 0.3, 13) * along[-1] / count:
            at = np.clip(centre + shift, room, along[-1] - room)
            ends = [np.interp(at + d, along, points[:, k]) for d in (-room / 2, room / 2)
                    for k in (0, 1)]
            straight = np.hypot(ends[2] - ends[0], ends[3] - ends[1]) / room
            if best is None or straight > best[0]:
                angle = np.degrees(np.arctan2(ends[3] - ends[1], ends[2] - ends[0]))
                best = (straight, np.interp(at, along, points[:, 0]),
                        np.interp(at, along, points[:, 1]), (angle + 90) % 180 - 90)
        if best[0] > 0.9:
            yield best[1:]


def write_contours(path, lines, crs, unit, scale):
    """Save the lines as GeoJSON, which always uses WGS84 longitude and latitude."""
    features = []
    for level, points, estimated, index, hollow in lines:
        lon, lat = transform(crs, "EPSG:4326", points[:, 0], points[:, 1])
        features.append({
            "type": "Feature",
            "properties": {"elevation": round(level, 3), "unit": unit,
                           "elevation_m": round(level * scale, 3), "index_contour": index,
                           "depression": hollow, "estimated": estimated},
            "geometry": {"type": "LineString",
                         "coordinates": [[round(a, 7), round(b, 7)] for a, b in zip(lon, lat)]}})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))


def build_topo_map(source, interval=None, feet=False, surface=False, shaded=True, log=print):
    """Write the contour map and contour lines; return the picture's path."""
    dem, unfilled, out, reference = find_source(source, surface)
    if interval is not None and interval <= 0:
        raise ValueError("The contour interval must be more than zero.")
    z, grid, crs, cell = load_grid(dem)
    log(f"Contouring {dem.name} on a {cell:.2g} m grid")
    known = np.isfinite(z)
    guess = np.zeros(z.shape, bool)
    if unfilled is not None and unfilled.exists():
        guess = known & ~np.isfinite(match_grid(unfilled, z.shape, grid, crs))
    water = np.zeros(z.shape, bool)
    if reference is not None:
        water = find_water(match_grid(reference, z.shape, grid, crs, Resampling.bilinear), cell)
    smooth = gaussian_filter(_nearest_fill(z), SMOOTHING_M / cell)

    scale, unit = (FOOT, "ft") if feet else (1.0, "m")
    land = np.where(known & ~water, smooth / scale, np.nan)
    if not np.isfinite(land).any():
        raise ValueError("The whole DEM looks like water, so there is nothing to contour.")
    low, high = np.nanmin(land), np.nanmax(land)
    if interval is None:
        interval = nice_interval(np.subtract(*np.nanpercentile(land, [99.5, 0.5])))
    if (high - low) / interval > 1000:
        raise ValueError(f"An interval of {interval:g} {unit} would draw over 1,000 levels. "
                         "Choose a larger one.")
    steps = np.arange(np.ceil(low / interval), np.floor(high / interval) + 1).astype(int)
    if not len(steps):
        raise ValueError(f"The ground varies by less than {interval:g} {unit}. "
                         "Choose a smaller interval.")
    lines = []
    for step in steps:
        for level, points, estimated, hollow in trace(land, guess, grid, [step * interval]):
            lines.append((float(level), points, estimated, bool(step % INDEX_EVERY == 0), hollow))
    log(f"{len(steps)} levels every {interval:g} {unit}, {low:.0f} to {high:.0f} {unit}")

    out.mkdir(parents=True, exist_ok=True)
    write_contours(out / "contours.geojson", lines, crs, unit, scale)

    rows, cols = np.nonzero(known)
    pad = 0.02 * max(np.ptp(rows), np.ptp(cols)) * cell
    bounds = (grid.c + cols.min() * cell - pad, grid.f - (rows.max() + 1) * cell - pad,
              grid.c + (cols.max() + 1) * cell + pad, grid.f - rows.min() * cell + pad)
    wide, tall = bounds[2] - bounds[0], bounds[3] - bounds[1]
    size = 17.0 / max(wide, tall)  # inches per meter
    fig, ax = plt.subplots(figsize=(max(9.0, wide * size) + 2, max(7.0, tall * size) + 2.5))
    rgb = np.ones((*z.shape, 3))
    if shaded:
        light = soft_light(np.where(water, np.nanmin(smooth), smooth), cell, exaggeration=2.5)
        rgb *= np.clip(0.93 + 0.9 * (light / np.sin(np.radians(40)) - 1), 0.55, 1)[..., None]
    rgb[water & known] = matplotlib.colors.to_rgb(WATER)
    rgb[~known] = 1
    west, south, east, north = array_bounds(*z.shape, grid)
    ax.imshow(rgb, extent=(west, east, south, north), zorder=1)
    for index in (False, True):
        for estimated in (False, True):
            ax.add_collection(LineCollection(
                [p for _, p, e, i, _ in lines if i == index and e == estimated], colors=BROWN,
                linewidths=1.3 if index else 0.5, linestyles=(0, (4, 2.5)) if estimated else "-",
                zorder=3))
    ticks = [hollow_ticks(p, 0.12 / size, 0.045 / size) for _, p, _, _, hollow in lines if hollow]
    if ticks:
        ax.add_collection(LineCollection(np.concatenate(ticks), colors=BROWN, linewidths=0.6,
                                         zorder=3))
    halo = [withStroke(linewidth=2.5, foreground="white")]
    digits = 0 if (interval * INDEX_EVERY) % 1 == 0 else 1
    for level, points, _, index, _ in lines:
        if index:
            for x, y, angle in label_spots(points, 6 / size, 0.45 / size):
                ax.text(x, y, f"{level:.{digits}f}", rotation=angle, rotation_mode="anchor",
                        ha="center", va="center", fontsize=8, color=BROWN, weight="bold",
                        path_effects=halo, zorder=4, clip_on=True)
    step, places = _grid_step(bounds, crs)
    add_grid(ax, bounds, crs, step, places)
    ax.set_aspect("equal")
    scale_bar(ax, bounds, _scale_length(bounds))
    ax.annotate("N", xy=(0.965, 0.97), xytext=(0.965, 0.90), xycoords="axes fraction",
                ha="center", va="center", fontsize=15, weight="bold", path_effects=halo, zorder=6,
                arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
    kind = "surface with plants and objects" if dem.name.startswith("dsm") else "bare ground"
    detail = f", {kind}" if unfilled is not None else ""
    ax.set_title(f"Topographic map: contours every {interval:g} {unit}{detail}")
    handles = [Line2D([], [], color=BROWN, lw=1.3,
                      label=f"Index contour, every {interval * INDEX_EVERY:g} {unit}"),
               Line2D([], [], color=BROWN, lw=0.5, label=f"Contour, every {interval:g} {unit}")]
    if any(line[2] for line in lines):
        handles.append(Line2D([], [], color=BROWN, lw=1, ls=(0, (4, 2.5)),
                              label="Estimated across a gap"))
    if ticks:
        handles.append(Line2D([], [], color=BROWN, lw=0.8, marker="|", ms=6, markevery=[0, 1],
                              label="Pit or hollow, ticks point downhill"))
    if (water & known).any():
        handles.append(Patch(color=WATER, label="Water, from reference terrain"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=5,
              frameon=False)
    name = rasterio.crs.CRS.from_user_input(crs).to_wkt().split('"')[1]
    ax.text(0.99, 0.01, f"{name}\nNot survey-grade", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=9, path_effects=halo, zorder=6)
    fig.savefig(out / "topo_map.pdf", dpi=300)
    fig.savefig(out / "topo_map.png", dpi=250)
    plt.close(fig)
    for name in ("topo_map.pdf", "topo_map.png", "contours.geojson"):
        log(f"{(out / name).stat().st_size / 1e6:.1f} MB  {out / name}")
    return out / "topo_map.png"


def main():
    parser = argparse.ArgumentParser(description="Turn a DEM into a topographic map.")
    parser.add_argument("source", nargs="?", default=str(Path.home() / "DroneDEM_runs/full"),
                        help="reconstruction run folder or a DEM GeoTIFF")
    parser.add_argument("--interval", type=float, help="height between contour lines")
    parser.add_argument("--feet", action="store_true", help="contour in feet")
    parser.add_argument("--surface", action="store_true", help="include plants and objects")
    parser.add_argument("--plain", action="store_true", help="white background, no shading")
    args = parser.parse_args()
    try:
        build_topo_map(args.source, args.interval, args.feet, args.surface, not args.plain)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

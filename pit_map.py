#!/usr/bin/env python3
"""
Colour DEM with a latitude/longitude grid and user-placed pits.

Usage: python pit_map.py [run folder]

Reads products/pits.json from the run folder. Place the pits in the Maps tab.

Writes to <run folder>/products:
  dem_pits_latlong.pdf        page 1: whole survey, page 2: close-up with coordinates
  dem_pits_latlong.png, dem_pits_closeup.png
  pits_latlong.csv            coordinates (WGS84), UTM position and approximate depth
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib_config  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize
from matplotlib.patheffects import withStroke
from rasterio.enums import Resampling
from rasterio.warp import transform
from rasterio.windows import from_bounds

COLORS = LinearSegmentedColormap.from_list("land", plt.get_cmap("terrain")(np.linspace(0, 0.9, 256)))
OUTLINE = [withStroke(linewidth=3, foreground="white")]


def read(path, bounds, cell):
    """Heights inside `bounds`, averaged to `cell` metres."""
    with rasterio.open(path) as src:
        shape = (round((bounds[3] - bounds[1]) / cell), round((bounds[2] - bounds[0]) / cell))
        return src.read(1, window=from_bounds(*bounds, src.transform), out_shape=shape,
                        resampling=Resampling.average, boundless=True, masked=True,
                        fill_value=src.nodata).astype("float32").filled(np.nan)


def measure_pit(path, x, y, reach=8.0, cell=0.2):
    """Centre of the hollow near a point, and its depth below the ground around it."""
    bounds = (x - 25, y - 25, x + 25, y + 25)
    z = read(path, bounds, cell)
    rows, cols = np.indices(z.shape)
    east, north = bounds[0] + (cols + 0.5) * cell, bounds[3] - (rows + 0.5) * cell
    far = np.hypot(east - x, north - y)
    ring = np.isfinite(z) & (far > 14)
    if ring.sum() < 10:
        return x, y, 0.0
    for limit in (1.0, 0.5, 0.3, 0.3):
        plane = np.c_[np.ones(ring.sum()), east[ring] - x, north[ring] - y]
        fit = np.linalg.lstsq(plane, z[ring], rcond=None)[0]
        off = z - (fit[0] + fit[1] * (east - x) + fit[2] * (north - y))
        ring = np.isfinite(z) & (far > 14) & (np.abs(off - np.median(off[ring])) < limit)
        if ring.sum() < 10:
            break
    drop = fit[0] + fit[1] * (east - x) + fit[2] * (north - y) - z
    near = np.isfinite(z) & (far < reach)
    if not near.any():
        return x, y, 0.0
    depth = float(np.percentile(drop[near], 99))
    hole = near & (drop > depth / 2)
    if not hole.any():
        return x, y, 0.0
    return float(east[hole].mean()), float(north[hole].mean()), depth


def picture(z, cell, low, high):
    empty = ~np.isfinite(z)
    filled = np.where(empty, low, z)
    shade = LightSource(azdeg=315, altdeg=45).hillshade(filled, vert_exag=2, dx=cell, dy=cell)
    rgb = COLORS(np.clip((filled - low) / (high - low), 0, 1))[..., :3]
    rgb = np.clip(rgb * (0.35 + 0.9 * shade[..., None]), 0, 1)
    rgb[empty] = 1
    return (rgb * 255).astype("uint8")


def _lon_label(value, digits):
    return f"{abs(value):.{digits}f}°{'E' if value >= 0 else 'W'}"


def _lat_label(value, digits):
    return f"{abs(value):.{digits}f}°{'N' if value >= 0 else 'S'}"


def add_grid(ax, bounds, crs, step, digits):
    """Draw true latitude/longitude lines, which are slightly tilted on a projected map."""
    west, south, east, north = bounds
    lon, lat = transform(crs, "EPSG:4326", [west, east, west, east], [south, south, north, north])
    ticks = {"x": ([], []), "y": ([], [])}
    for i in range(int(np.floor(min(lon) / step)), int(np.ceil(max(lon) / step)) + 1):
        x, y = transform("EPSG:4326", crs, [i * step] * 50, np.linspace(min(lat), max(lat), 50))
        ax.plot(x, y, color="black", lw=0.6, alpha=0.45, zorder=2)
        ticks["x"][0].append(np.interp(south, y, x))
        ticks["x"][1].append(_lon_label(i * step, digits))
    for i in range(int(np.floor(min(lat) / step)), int(np.ceil(max(lat) / step)) + 1):
        x, y = transform("EPSG:4326", crs, np.linspace(min(lon), max(lon), 50), [i * step] * 50)
        ax.plot(x, y, color="black", lw=0.6, alpha=0.45, zorder=2)
        ticks["y"][0].append(np.interp(west, x, y))
        ticks["y"][1].append(_lat_label(i * step, digits))
    ax.grid(False)
    ax.set_xticks(ticks["x"][0], ticks["x"][1], rotation=30, ha="right")
    ax.set_yticks(ticks["y"][0], ticks["y"][1])
    ax.set(xlim=(west, east), ylim=(south, north), xlabel="Longitude", ylabel="Latitude")
    for side in ax.spines.values():
        side.set_visible(True)


def scale_bar(ax, bounds, length):
    x, y = bounds[0] + 0.04 * (bounds[2] - bounds[0]), bounds[1] + 0.04 * (bounds[3] - bounds[1])
    ax.plot([x, x + length], [y, y], color="black", lw=5, solid_capstyle="butt", zorder=5,
            path_effects=[withStroke(linewidth=9, foreground="white")])
    ax.text(x + length / 2, y + 0.008 * (bounds[3] - bounds[1]), f"{length:.0f} m", ha="center",
            va="bottom", fontsize=13, path_effects=OUTLINE, zorder=5)


def _grid_step(bounds, crs):
    west, south, east, north = bounds
    lon, lat = transform(crs, "EPSG:4326", [west, east], [south, north])
    span = max(abs(lon[1] - lon[0]), abs(lat[1] - lat[0]), 1e-6)
    raw = span / 5
    for step in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1):
        if step >= raw:
            return step, 3 if step >= 0.001 else 4
    return 0.1, 2


def _scale_length(bounds):
    width = bounds[2] - bounds[0]
    for length in (20, 50, 100, 200, 500, 1000):
        if length >= width * 0.15:
            return length
    return 1000


def _reference_terrain(results: Path):
    for name in ("reference_terrain.tif", "usgs_terrain.tif"):
        path = results / name
        if path.exists():
            return path
    return None


def load_pits(run) -> list:
    path = Path(run) / "products" / "pits.json"
    if not path.exists():
        return []
    return json.loads(path.read_text()).get("pits", [])


def build_pit_map(run, pits, log=print):
    """Measure the placed pits and write the latitude/longitude maps."""
    run = Path(run)
    results, products = run / "results", run / "products"
    products.mkdir(parents=True, exist_ok=True)
    if not pits:
        raise ValueError("Place at least one pit on the map first.")
    dem = results / "dsm_filled.tif"
    if not dem.exists():
        dem = results / "dtm_filled.tif"
    if not dem.exists():
        raise FileNotFoundError(f"No filled DEM in {results}")
    with rasterio.open(dem) as src:
        crs, extent = src.crs, src.bounds
    z = read(dem, extent, 1.0)
    low, high = np.nanpercentile(z, [1, 99])
    rows, cols = np.nonzero(np.isfinite(z))
    whole = (extent.left + cols.min() - 30, extent.top - rows.max() - 30,
             extent.left + cols.max() + 30, extent.top - rows.min() + 30)

    measured = []
    terrain = _reference_terrain(results)
    for index, pit in enumerate(pits, 1):
        name = pit.get("name") or f"P{index}"
        kind = pit.get("kind", "pit")
        east, north, depth = measure_pit(dem, float(pit["x"]), float(pit["y"]))
        reference = np.nan
        if terrain is not None:
            reference = measure_pit(terrain, east, north, reach=5.0)[2]
        (lon,), (lat,) = transform(crs, "EPSG:4326", [east], [north])
        measured.append({
            "name": name, "kind": kind, "lat": lat, "lon": lon,
            "east": east, "north": north, "depth": depth, "reference": reference,
        })
        log(f"{name}: {lat:.6f}, {lon:.6f}, depth {depth:.1f} m")

    table = products / "pits_latlong.csv"
    with table.open("w") as handle:
        handle.write("pit,kind,latitude,longitude,easting_m,northing_m,approx_depth_m,reference_depth_m\n")
        for pit in measured:
            handle.write(
                f"{pit['name']},{pit['kind']},{pit['lat']:.6f},{pit['lon']:.6f},"
                f"{pit['east']:.1f},{pit['north']:.1f},{pit['depth']:.1f},{pit['reference']:.1f}\n")
    (products / "pits.json").write_text(json.dumps({"pits": pits}, indent=1))

    xs = [pit["east"] for pit in measured]
    ys = [pit["north"] for pit in measured]
    pad = 80
    close = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
    pages = []
    for title, bounds, cell, detail, filename in (
            ("Drone surface model with placed pits", whole, 0.5, False, "dem_pits_latlong.png"),
            ("Placed pits", close, 0.25, True, "dem_pits_closeup.png")):
        step, digits = _grid_step(bounds, crs)
        fig = plt.figure(figsize=(22, 17))
        ax = fig.add_axes([0.07, 0.07, 0.68, 0.87])
        ax.imshow(picture(read(dem, bounds, cell), cell, low, high), interpolation="none",
                  extent=(bounds[0], bounds[2], bounds[1], bounds[3]), zorder=1)
        add_grid(ax, bounds, crs, step, digits)
        ax.tick_params(labelsize=13)
        ax.xaxis.label.set_size(15)
        ax.yaxis.label.set_size(15)
        ax.set_title(title, fontsize=22, pad=14)
        scale_bar(ax, bounds, _scale_length(bounds))
        mid = 0.5 * (bounds[0] + bounds[2])
        for pit in measured:
            is_pit = pit["kind"] != "trench"
            ax.plot(pit["east"], pit["north"], marker="o" if is_pit else "s",
                    ms=20 if detail else 9, mfc="none",
                    mec="red" if is_pit else "purple", mew=2, zorder=4)
            left = pit["east"] > mid
            text = (f"{pit['name']}\n{pit['lat']:.5f}, {pit['lon']:.5f}" if detail
                    else pit["name"])
            ax.annotate(text, (pit["east"], pit["north"]),
                        xytext=(-15 if left else 15, 0) if detail else (-7 if left else 7, 0),
                        textcoords="offset points",
                        ha="right" if left else "left", va="center", fontsize=12, weight="bold",
                        color="darkred" if is_pit else "purple", path_effects=OUTLINE, zorder=5)

        side = fig.add_axes([0.77, 0.36, 0.22, 0.58])
        side.axis("off")
        table_artist = side.table(
            [[pit["name"], f"{pit['lat']:.5f}", f"{pit['lon']:.5f}"] for pit in measured],
            colLabels=["Pit", "Latitude", "Longitude"], colWidths=[0.16, 0.4, 0.44],
            cellLoc="center", bbox=[0, 0, 1, 1])
        table_artist.auto_set_font_size(False)
        table_artist.set_fontsize(14)
        for (row, _), box in table_artist.get_celld().items():
            box.set_edgecolor("0.75")
            if row == 0:
                box.set(facecolor="0.9")
                box.set_text_props(weight="bold")
        bar_ax = fig.add_axes([0.78, 0.28, 0.20, 0.018])
        fig.colorbar(plt.cm.ScalarMappable(Normalize(low, high), COLORS), cax=bar_ax,
                     orientation="horizontal", extend="both", label="Elevation (m)")
        fig.text(0.77, 0.21, "Coordinates: WGS84 decimal degrees.\n"
                 "Circles: pits. Squares: trenches.\n"
                 "Gaps in photo coverage are filled with estimates.", fontsize=13, va="top")
        pages.append((fig, filename))

    with PdfPages(products / "dem_pits_latlong.pdf") as pdf:
        for fig, name in pages:
            pdf.savefig(fig, dpi=300, bbox_inches=None)
            fig.savefig(products / name, dpi=300, bbox_inches=None)
            plt.close(fig)
    return products / "dem_pits_latlong.png"


def main():
    run = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "DroneDEM_runs/full"
    pits = load_pits(run)
    if not pits:
        raise SystemExit(f"No pits in {run / 'products' / 'pits.json'}. Place them in the Maps tab.")
    build_pit_map(run, pits)


if __name__ == "__main__":
    main()

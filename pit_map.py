#!/usr/bin/env python3
"""
Colour DEM with a latitude/longitude grid and the pits in the north field.

Usage: python pit_map.py [run folder]     (default: ~/DroneDEM_runs/full)

Writes to <run folder>/products:
  dem_pits_latlong.pdf        page 1: whole survey, page 2: close-up with coordinates at each pit
  dem_pits_latlong.png, dem_pits_closeup.png   the same pages as pictures
  pits_latlong.csv            coordinates (WGS84), UTM position and approximate depth
"""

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

# Approximate positions read from the orthomosaic (UTM 12N); the centres are measured below
PITS = [(433612, 5176408), (433620, 5176344), (433772, 5176273), (433819, 5176010),
        (433686, 5175983), (433868, 5175969), (433715, 5175959), (433747, 5175936),
        (433913, 5175923), (433780, 5175913), (433813, 5175889), (434181, 5175870),
        (433854, 5175867), (433902, 5175826)]
TRENCH = (433596, 5176108)
# Which side of its pit each close-up label goes on: the row beside the road, and P12 near the map edge
LEFT = {5, 7, 8, 10, 11, 12, 13}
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
    # Fit the open ground, leaving out spoil heaps and anything else that stands off it
    for limit in (1.0, 0.5, 0.3, 0.3):
        plane = np.c_[np.ones(ring.sum()), east[ring] - x, north[ring] - y]
        fit = np.linalg.lstsq(plane, z[ring], rcond=None)[0]
        off = z - (fit[0] + fit[1] * (east - x) + fit[2] * (north - y))
        ring = np.isfinite(z) & (far > 14) & (np.abs(off - np.median(off[ring])) < limit)
    drop = fit[0] + fit[1] * (east - x) + fit[2] * (north - y) - z
    near = np.isfinite(z) & (far < reach)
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


def add_grid(ax, bounds, crs, step, digits):
    """Draw true latitude/longitude lines, which are slightly tilted on a UTM map."""
    west, south, east, north = bounds
    lon, lat = transform(crs, "EPSG:4326", [west, east, west, east], [south, south, north, north])
    ticks = {"x": ([], []), "y": ([], [])}
    for i in range(int(np.floor(min(lon) / step)), int(np.ceil(max(lon) / step)) + 1):
        x, y = transform("EPSG:4326", crs, [i * step] * 50, np.linspace(min(lat), max(lat), 50))
        ax.plot(x, y, color="black", lw=0.6, alpha=0.45, zorder=2)
        ticks["x"][0].append(np.interp(south, y, x))
        ticks["x"][1].append(f"{abs(i * step):.{digits}f}°W")
    for i in range(int(np.floor(min(lat) / step)), int(np.ceil(max(lat) / step)) + 1):
        x, y = transform("EPSG:4326", crs, np.linspace(min(lon), max(lon), 50), [i * step] * 50)
        ax.plot(x, y, color="black", lw=0.6, alpha=0.45, zorder=2)
        ticks["y"][0].append(np.interp(west, x, y))
        ticks["y"][1].append(f"{i * step:.{digits}f}°N")
    ax.grid(False)
    ax.set_xticks(*ticks["x"], rotation=30, ha="right")
    ax.set_yticks(*ticks["y"])
    ax.set(xlim=(west, east), ylim=(south, north), xlabel="Longitude", ylabel="Latitude")
    for side in ax.spines.values():
        side.set_visible(True)


def scale_bar(ax, bounds, length):
    x, y = bounds[0] + 0.04 * (bounds[2] - bounds[0]), bounds[1] + 0.04 * (bounds[3] - bounds[1])
    ax.plot([x, x + length], [y, y], color="black", lw=5, solid_capstyle="butt", zorder=5,
            path_effects=[withStroke(linewidth=9, foreground="white")])
    ax.text(x + length / 2, y + 0.008 * (bounds[3] - bounds[1]), f"{length} m", ha="center",
            va="bottom", fontsize=13, path_effects=OUTLINE, zorder=5)


def main():
    run = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "DroneDEM_runs/full"
    results, products = run / "results", run / "products"
    dem = results / "dsm_filled.tif"
    with rasterio.open(dem) as src:
        crs, extent = src.crs, src.bounds
    z = read(dem, extent, 1.0)
    low, high = np.nanpercentile(z, [1, 99])
    rows, cols = np.nonzero(np.isfinite(z))
    whole = (extent.left + cols.min() - 30, extent.top - rows.max() - 30,
             extent.left + cols.max() + 30, extent.top - rows.min() + 30)

    pits = []
    for number, (x, y) in enumerate([*PITS, TRENCH], 1):
        name = f"P{number}" if number <= len(PITS) else "T1"
        east, north, depth = measure_pit(dem, x, y)
        lidar = measure_pit(results / "usgs_terrain.tif", east, north, reach=5.0)[2]
        (lon,), (lat,) = transform(crs, "EPSG:4326", [east], [north])
        pits.append((name, lat, lon, east, north, depth, lidar))
    with open(products / "pits_latlong.csv", "w") as f:
        f.write("pit,latitude,longitude,easting_m,northing_m,approx_depth_m,depth_in_2022_lidar_m\n")
        for name, lat, lon, east, north, depth, lidar in pits:
            line = f"{name},{lat:.6f},{lon:.6f},{east:.1f},{north:.1f},{depth:.1f},{lidar:.1f}"
            f.write(line + "\n")
            print(line)

    close = (433480, 5175760, 434300, 5176470)
    pages = []
    for title, bounds, cell, step, digits, bar in (
            ("Drone surface model with pits in the north field", whole, 0.5, 0.002, 3, 200),
            ("Pits in the north field", close, 0.25, 0.001, 3, 100)):
        detail = bounds is close
        fig = plt.figure(figsize=(22, 17))
        ax = fig.add_axes([0.07, 0.07, 0.68, 0.87])
        ax.imshow(picture(read(dem, bounds, cell), cell, low, high), interpolation="none",
                  extent=(bounds[0], bounds[2], bounds[1], bounds[3]), zorder=1)
        add_grid(ax, bounds, crs, step, digits)
        ax.tick_params(labelsize=13)
        ax.xaxis.label.set_size(15)
        ax.yaxis.label.set_size(15)
        ax.set_title(title, fontsize=22, pad=14)
        scale_bar(ax, bounds, bar)
        for number, (name, lat, lon, east, north, *_) in enumerate(pits, 1):
            pit = name.startswith("P")
            ax.plot(east, north, marker="o" if pit else "s", ms=20 if detail else 9, mfc="none",
                    mec="red" if pit else "purple", mew=2, zorder=4)
            left = number in LEFT
            text = f"{name}\n{lat:.5f}, {lon:.5f}" if detail else name
            ax.annotate(text, (east, north), xytext=(-15 if left else 15, 0) if detail
                        else (-7 if left else 7, 0), textcoords="offset points",
                        ha="right" if left else "left", va="center", fontsize=12, weight="bold",
                        color="darkred" if pit else "purple", path_effects=OUTLINE, zorder=5)

        side = fig.add_axes([0.77, 0.36, 0.22, 0.58])
        side.axis("off")
        table = side.table([[n, f"{lat:.5f}", f"{lon:.5f}"] for n, lat, lon, *_ in pits],
                           colLabels=["Pit", "Latitude", "Longitude"], colWidths=[0.16, 0.4, 0.44],
                           cellLoc="center", bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(14)
        for (row, _), box in table.get_celld().items():
            box.set_edgecolor("0.75")
            if row == 0:
                box.set(facecolor="0.9")
                box.set_text_props(weight="bold")
        bar_ax = fig.add_axes([0.78, 0.28, 0.20, 0.018])
        fig.colorbar(plt.cm.ScalarMappable(Normalize(low, high), COLORS), cax=bar_ax,
                     orientation="horizontal", extend="both", label="Elevation (m, NAVD88)")
        fig.text(0.77, 0.21, "Coordinates: WGS84 decimal degrees, accurate to\nabout 1–2 m. "
                 "Red circles: pits. Purple square (T1):\nshallower, partly overgrown trench.\n"
                 "Gaps in photo coverage are filled with estimates.", fontsize=13, va="top")
        pages.append(fig)

    with PdfPages(products / "dem_pits_latlong.pdf") as pdf:
        for fig, name in zip(pages, ("dem_pits_latlong.png", "dem_pits_closeup.png")):
            pdf.savefig(fig, dpi=300, bbox_inches=None)
            fig.savefig(products / name, dpi=300, bbox_inches=None)
    for name in ("dem_pits_latlong.pdf", "dem_pits_latlong.png", "dem_pits_closeup.png"):
        print(f"{(products / name).stat().st_size / 1e6:.0f} MB  {products / name}")


if __name__ == "__main__":
    main()

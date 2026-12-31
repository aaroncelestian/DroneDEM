#!/usr/bin/env python3
"""
Colour DEM with elevation profiles that run uphill at right angles to the river shoreline.

Usage: python topo_transects.py [run folder]     (default: ~/DroneDEM_runs/full)
Writes products/topo_transects.png and products/topo_transects.csv in the run folder.
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib_config  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LightSource
from rasterio.enums import Resampling
from scipy.ndimage import map_coordinates

INLAND = np.array([1.0, 1.0]) / np.sqrt(2)   # rough uphill direction (northeast)
ALONG = np.array([1.0, -1.0]) / np.sqrt(2)   # rough downstream direction (southeast)
POSITIONS = (0.16, 0.40, 0.70, 0.85)         # places along the mapped shoreline, 0 to 1
SPACING = 0.5                                # meters between profile samples
COLORS = ("#d62728", "#7b2cbf", "#111111", "#e8590c")


class Grid:
    """A raster averaged to about `cell` meters that can be sampled at map coordinates."""

    def __init__(self, path, cell, method=Resampling.average):
        with rasterio.open(path) as src:
            factor = max(1, round(cell / src.res[0]))
            shape = (src.height // factor, src.width // factor)
            self.data = src.read(1, masked=True, out_shape=shape, resampling=method
                                 ).astype("float64").filled(np.nan)
            self.bounds = src.bounds
        self.dx = (self.bounds.right - self.bounds.left) / shape[1]
        self.dy = (self.bounds.top - self.bounds.bottom) / shape[0]

    def at(self, xy, order=1):
        col = (xy[:, 0] - self.bounds.left) / self.dx - 0.5
        row = (self.bounds.top - xy[:, 1]) / self.dy - 0.5
        return map_coordinates(self.data, [row, col], order=order, cval=np.nan)


def find_shoreline(terrain, surface):
    """First land northeast of the river, every 5 m along it, where the DEM has data."""
    flat = np.round(terrain.data[np.isfinite(terrain.data)], 1)
    levels, counts = np.unique(flat, return_counts=True)
    water = levels[counts.argmax()]  # USGS draws the river as one flat level
    b = surface.bounds
    corner = np.array([b.left, b.bottom])
    reach = np.hypot(b.right - b.left, b.top - b.bottom)
    steps = np.arange(0, reach, 1.0)
    shore = []
    for s in np.arange(-reach, reach, 5.0):
        line = corner + s * ALONG + steps[:, None] * INLAND
        z = terrain.at(line)
        wet = np.abs(z - water) < 0.15
        dry = z > water + 0.3
        started = np.maximum.accumulate(np.convolve(wet, np.ones(20), "full")[:len(wet)] >= 20)
        land = np.flatnonzero(dry & started)
        if len(land) and np.isfinite(surface.at(line[land[0]:land[0] + 1] + 3 * INLAND)[0]):
            shore.append(line[land[0]])
    return np.array(shore), water


def transect(shore, fraction, surface, window=300.0):
    """Start on the shoreline and head inland at right angles to its local direction."""
    s = shore @ ALONG
    target = s.min() + fraction * (s.max() - s.min())
    near = shore[np.abs(s - target) < window]
    direction = np.linalg.svd(near - near.mean(axis=0))[2][0]
    normal = np.array([-direction[1], direction[0]])
    normal *= np.sign(normal @ INLAND)
    start = shore[np.abs(s - target).argmin()]
    distance = np.arange(0, 3000, SPACING)
    path = start + distance[:, None] * normal
    inside = np.flatnonzero(np.isfinite(surface.at(path)))
    breaks = np.flatnonzero(np.diff(inside) > 5 / SPACING)  # stop where coverage ends
    end = inside[breaks[0] if len(breaks) else -1] + 1
    return distance[:end], path[:end], np.degrees(np.arctan2(*normal)) % 360


def sample_line(start, end, spacing=SPACING):
    """Points every `spacing` meters from start to end, in map coordinates."""
    start = np.asarray(start, dtype="float64")
    end = np.asarray(end, dtype="float64")
    length = float(np.linalg.norm(end - start))
    if length < spacing:
        raise ValueError("A profile needs two points at least half a meter apart.")
    count = int(length / spacing) + 1
    distance = np.linspace(0, length, count)
    path = start + (end - start) * (distance / length)[:, None]
    return distance, path


def build_user_transects(run, lines, surface_name="dsm_filled", log=print):
    """Draw elevation profiles between the lines the user placed.

    `lines` is a list of {"name", "start": [easting, northing], "end": [easting, northing]}.
    Writes products/topo_transects.png, products/topo_transects.csv and products/transects.json.
    """
    import json

    run = Path(run)
    results, products = run / "results", run / "products"
    products.mkdir(parents=True, exist_ok=True)
    if not lines:
        raise ValueError("Add at least one profile before drawing.")
    surface_path = results / f"{surface_name}.tif"
    if not surface_path.exists():
        raise FileNotFoundError(f"{surface_path.name} is not in this run.")
    surface = Grid(surface_path, 0.5)
    cells_path = results / f"{surface_name}_cells.tif"
    guess = Grid(cells_path, 0.5, Resampling.nearest) if cells_path.exists() else None
    terrain_path = results / "usgs_terrain.tif"
    if not terrain_path.exists():
        terrain_path = results / "reference_terrain.tif"
    terrain = Grid(terrain_path, 1.0) if terrain_path.exists() else None

    drawn = []
    for line in lines:
        distance, path = sample_line(line["start"], line["end"])
        inside = np.flatnonzero(np.isfinite(surface.at(path)))
        if len(inside) < 2:
            raise ValueError(f"{line['name']} does not cross the elevation model.")
        drawn.append((line["name"], distance, path))

    label = "Surface" if surface_name.startswith("dsm") else "Bare ground"
    fig = plt.figure(figsize=(18, max(8, 2.4 * len(drawn) + 1)))
    grid = fig.add_gridspec(len(drawn), 2, width_ratios=[1.15, 1], hspace=0.45, wspace=0.16)
    ax = fig.add_subplot(grid[:, 0])
    z = surface.data
    bounds = surface.bounds
    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    low, high = np.nanpercentile(z, [1, 99])
    shade = LightSource(315, 45).hillshade(np.where(np.isfinite(z), z, low), vert_exag=2,
                                           dx=surface.dx, dy=surface.dy)
    norm = plt.Normalize(low, high)
    cmap = plt.get_cmap("terrain")
    rgb = np.clip(cmap(norm(z) * 0.9)[..., :3] * (0.35 + 0.9 * shade[..., None]), 0, 1)
    rgb[~np.isfinite(z)] = 1
    ax.imshow(rgb, extent=extent)
    shown = matplotlib.colors.LinearSegmentedColormap.from_list("t", cmap(np.linspace(0, 0.9, 256)))
    fig.colorbar(plt.cm.ScalarMappable(norm, shown), ax=ax, label="Elevation (m)",
                 orientation="horizontal", shrink=0.7, pad=0.07)
    ax.set(xlabel="Easting (m)", ylabel="Northing (m)", title=f"{label} elevation and profiles")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.grid(False)

    rows = []
    profiles = []
    longest = 1.0
    for index, (name, distance, path) in enumerate(drawn):
        color = COLORS[index % len(COLORS)]
        heights = surface.at(path)
        reference = terrain.at(path) if terrain is not None else np.full(len(path), np.nan)
        estimated = guess.at(path, order=0) > 0.5 if guess is not None else np.zeros(len(path), bool)
        bearing = np.degrees(np.arctan2(path[-1, 0] - path[0, 0], path[-1, 1] - path[0, 1])) % 360
        ax.plot(*path.T, color="white", lw=4.5, zorder=4)
        ax.plot(*path.T, color=color, lw=2.2, zorder=5)
        ax.plot(*path[0], "o", color=color, mec="white", ms=8, zorder=6)
        ax.text(*path[0], f"  {name}", color=color, fontsize=12, fontweight="bold", va="center")
        profiles.append((name, color, distance, heights, reference, estimated, bearing))
        longest = max(longest, distance[-1])
        rows += [[name, f"{d:.1f}", f"{x:.2f}", f"{y:.2f}",
                  "" if np.isnan(h) else f"{h:.3f}", int(e),
                  "" if np.isnan(u) else f"{u:.3f}"]
                 for d, (x, y), h, e, u in zip(distance, path, heights, estimated, reference)]
        log(f"{name}: {distance[-1]:.0f} m, bearing {bearing:.0f}")

    bottom = min(np.nanmin(p[3]) for p in profiles) - 1
    top_values = [np.nanmax(p[3]) for p in profiles]
    if terrain is not None:
        top_values += [np.nanmax(p[4]) for p in profiles if np.isfinite(p[4]).any()]
    top = max(top_values) + 1.5
    first = None
    panel = None
    for index, (name, color, distance, heights, reference, estimated, bearing) in enumerate(profiles):
        panel = fig.add_subplot(grid[index, 1], sharex=first, sharey=first)
        first = first or panel
        panel.fill_between(distance, bottom, heights, color=color, alpha=0.10, lw=0)
        if estimated.any():
            panel.fill_between(distance, bottom, top, where=estimated, color="0.6", alpha=0.35, lw=0,
                               label="Gap filled (estimated)")
        if terrain is not None:
            panel.plot(distance, reference, color="0.45", lw=1.1, ls="--", label="Reference terrain")
        panel.plot(distance, heights, color=color, lw=1.6, label=label)
        panel.set(xlim=(0, longest), ylim=(bottom, top), ylabel="Elevation (m)")
        panel.set_title(f"{name}, bearing {bearing:.0f}°", loc="left", color=color, fontweight="bold")
        panel.grid(alpha=0.3)
        if index == 0:
            panel.legend(loc="best", fontsize=9)
    if panel is not None:
        panel.set_xlabel("Distance along profile (m)")

    image = products / "topo_transects.png"
    table = products / "topo_transects.csv"
    fig.savefig(image, dpi=200, bbox_inches="tight")
    plt.close(fig)
    with open(table, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["transect", "distance_m", "easting_m", "northing_m", "elevation_m",
                         "estimated", "reference_elevation_m"])
        writer.writerows(rows)
    (products / "transects.json").write_text(json.dumps(
        {"surface": surface_name, "lines": lines}, indent=1))
    log(str(image))
    return image


def main():
    run = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "DroneDEM_runs/full"
    results, products = run / "results", run / "products"
    surface = Grid(results / "dsm_filled.tif", 0.5)
    guess = Grid(results / "dsm_filled_cells.tif", 0.5, Resampling.nearest)
    terrain = Grid(results / "usgs_terrain.tif", 1.0)
    shore, water = find_shoreline(terrain, surface)
    lines = [transect(shore, f, surface) for f in POSITIONS]
    print(f"River level in USGS: {water:.1f} m; shoreline points: {len(shore)}")

    fig = plt.figure(figsize=(18, 11))
    grid = fig.add_gridspec(4, 2, width_ratios=[1.15, 1], hspace=0.32, wspace=0.13)
    ax = fig.add_subplot(grid[:, 0])
    z = surface.data
    b = surface.bounds
    extent = (b.left, b.right, b.bottom, b.top)
    low, high = np.nanpercentile(z, [1, 99])
    shade = LightSource(315, 45).hillshade(np.where(np.isfinite(z), z, low), vert_exag=2,
                                           dx=surface.dx, dy=surface.dy)
    norm = plt.Normalize(low, high)
    cmap = plt.get_cmap("terrain")
    rgb = np.clip(cmap(norm(z) * 0.9)[..., :3] * (0.35 + 0.9 * shade[..., None]), 0, 1)
    rgb[~np.isfinite(z)] = 1
    ax.imshow(rgb, extent=extent)
    shown = matplotlib.colors.LinearSegmentedColormap.from_list("t", cmap(np.linspace(0, 0.9, 256)))
    fig.colorbar(plt.cm.ScalarMappable(norm, shown), ax=ax, label="Elevation (m)",
                 orientation="horizontal", shrink=0.7, pad=0.07)
    ax.scatter(shore[:, 0], shore[:, 1], s=3, color="white", edgecolor="black", linewidth=0.3,
               label="Shoreline (USGS)", zorder=3)
    ax.set(xlabel="Easting (m)", ylabel="Northing (m)", title="Surface elevation and transects")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.grid(False)

    rows = []
    longest = max(d[-1] for d, _, _ in lines)
    profiles = []
    for index, ((distance, path, bearing), color) in enumerate(zip(lines, COLORS), 1):
        name = f"T{index}"
        heights = surface.at(path)
        usgs = terrain.at(path)
        estimated = guess.at(path, order=0) > 0.5
        ax.plot(*path[[0, -1]].T, color="white", lw=4.5, zorder=4)
        ax.plot(*path[[0, -1]].T, color=color, lw=2.4, zorder=5)
        ax.plot(*path[0], "o", color=color, mec="white", ms=8, zorder=6)
        unit = (path[-1] - path[0]) / np.linalg.norm(path[-1] - path[0])
        ax.text(*(path[-1] + unit * 38), name, color=color, fontsize=15, fontweight="bold",
                ha="center", va="center")
        profiles.append((name, color, distance, heights, usgs, estimated, bearing))
        rows += [[name, f"{d:.1f}", f"{x:.2f}", f"{y:.2f}",
                  "" if np.isnan(h) else f"{h:.3f}", int(e), f"{u:.3f}"]
                 for d, (x, y), h, e, u in zip(distance, path, heights, estimated, usgs)]
        rise = np.nanmean(heights[-20:]) - np.nanmean(heights[:10])
        gap = (heights - usgs)[~estimated]
        print(f"{name}: start E {path[0, 0]:.0f} N {path[0, 1]:.0f}, bearing {bearing:.0f}, "
              f"{distance[-1]:.0f} m, {np.nanmean(heights[:10]):.1f} -> "
              f"{np.nanmean(heights[-20:]):.1f} m (rise {rise:.1f}), estimated "
              f"{estimated.mean():.0%}, minus USGS: first 50 m {np.nanmedian(gap[:100]):+.1f}, "
              f"overall {np.nanmedian(gap):+.1f}")
    ax.legend(loc="lower left", markerscale=3)

    bottom = min(min(np.nanmin(p[3]), np.nanmin(p[4])) for p in profiles) - 1
    top = max(max(np.nanmax(p[3]), np.nanmax(p[4])) for p in profiles) + 1.5
    first = None
    for index, (name, color, distance, heights, usgs, estimated, bearing) in enumerate(profiles):
        panel = fig.add_subplot(grid[index, 1], sharex=first, sharey=first)
        first = first or panel
        panel.fill_between(distance, bottom, heights, color=color, alpha=0.10, lw=0)
        panel.fill_between(distance, bottom, top, where=estimated, color="0.6", alpha=0.35, lw=0,
                           label="Gap filled (estimated)")
        panel.plot(distance, usgs, color="0.45", lw=1.1, ls="--", label="USGS terrain")
        panel.plot(distance, heights, color=color, lw=1.6, label="Drone surface")
        panel.set(xlim=(0, longest), ylim=(bottom, top), ylabel="Elevation (m)")
        panel.set_title(f"{name}: shoreline to uphill edge, bearing {bearing:.0f}°", loc="left",
                        color=color, fontweight="bold")
        panel.grid(alpha=0.3)
        if index == 0:
            panel.legend(loc="lower right", fontsize=9, ncol=3)
    panel.set_xlabel("Distance from shoreline (m)")
    fig.canvas.draw()
    box = panel.get_window_extent()
    exaggeration = (box.height / (top - bottom)) / (box.width / longest)
    panel.text(0.99, 0.05, f"Vertical exaggeration {exaggeration:.0f}x", transform=panel.transAxes,
               ha="right", fontsize=9)

    fig.savefig(products / "topo_transects.png", dpi=200, bbox_inches="tight")
    with open(products / "topo_transects.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["transect", "distance_m", "easting_m", "northing_m", "elevation_m",
                         "estimated", "usgs_elevation_m"])
        writer.writerows(rows)
    print(products / "topo_transects.png")


if __name__ == "__main__":
    main()

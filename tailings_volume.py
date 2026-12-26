#!/usr/bin/env python3
"""
Volume of the gravel tailings along the shoreline.

Usage: python tailings_volume.py [run folder]     (default: ~/DroneDEM_runs/full)

Two volumes are given for each zone:
  above water   everything between the water level and the surface
  above ground  only what stands above a smooth surface joining the zone's edges

The drone heights sag towards the river, so their smooth difference from the USGS lidar is
removed first. The same volumes from the lidar alone (flown in 2022) serve as a check.

Writes products/tailings_volume.png and .csv, and results/tailings_zones.geojson, which can be
edited in QGIS: if it exists it is used instead of the outlines below.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib_config  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy.ndimage import gaussian_filter, median_filter

from surface_products import interpolate_gaps

CELL = 0.5
WATER = 1113.65      # flat level of the river and ponds in the USGS lidar, NAVD88
SHORE = 0.05         # cells this close to the water level count as water

# Traced from the orthomosaic and lidar shading. River-side edges run into the water on purpose.
ZONES = {
    "North ridges": [
        (433262, 5176645), (433305, 5176645), (433308, 5176545), (433325, 5176510),
        (433345, 5176460), (433385, 5176402), (433405, 5176378), (433435, 5176310),
        (433452, 5176285), (433475, 5176220), (433500, 5176150), (433512, 5176100),
        (433376, 5176100), (433352, 5176190), (433330, 5176250), (433303, 5176300),
        (433280, 5176350), (433253, 5176410), (433225, 5176490), (433220, 5176560)],
    "Diggings": [
        (433376, 5176100), (433512, 5176100), (433545, 5176085), (433575, 5176055),
        (433612, 5176037), (433645, 5176032), (433668, 5175990), (433700, 5175932),
        (433710, 5175905), (433670, 5175870), (433650, 5175830), (433625, 5175765),
        (433590, 5175715), (433545, 5175775), (433500, 5175840), (433485, 5175890),
        (433455, 5175915), (433425, 5175960), (433402, 5176000), (433390, 5176050)],
    "South piles": [
        (433710, 5175905), (433760, 5175900), (433800, 5175870), (433835, 5175830),
        (433855, 5175780), (433870, 5175720), (433900, 5175660), (433920, 5175610),
        (433950, 5175595), (433985, 5175610), (434005, 5175590), (434015, 5175540),
        (434060, 5175500), (434080, 5175480), (434108, 5175480), (434105, 5175430),
        (434062, 5175370), (434030, 5175410), (433950, 5175450), (433900, 5175490),
        (433845, 5175540), (433830, 5175500), (433800, 5175500), (433740, 5175560),
        (433680, 5175620), (433640, 5175670), (433590, 5175715), (433625, 5175765),
        (433650, 5175830), (433670, 5175870)],
    "Southeast strip": [
        (434112, 5175440), (434150, 5175420), (434200, 5175390), (434250, 5175350),
        (434300, 5175320), (434325, 5175295), (434345, 5175260), (434362, 5175240),
        (434358, 5175205), (434340, 5175170), (434300, 5175140), (434300, 5175240),
        (434230, 5175280), (434175, 5175335), (434105, 5175370)],
}
# The photos produced a false peak on this pond
FALSE_PEAK = [(433675, 5175830), (433745, 5175830), (433745, 5175875), (433675, 5175875)]


def load_zones(path, crs):
    if not path.exists():
        shapes = [{"type": "Feature", "properties": {"name": name},
                   "geometry": {"type": "Polygon", "coordinates": [[*p, p[0]]]}}
                  for name, p in ZONES.items()]
        path.write_text(json.dumps({
            "type": "FeatureCollection", "features": shapes,
            "crs": {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{crs.to_epsg()}"}}}))
    return {f["properties"]["name"]: f["geometry"]
            for f in json.loads(path.read_text())["features"]}


def smooth_bias(gap, usable, sigma):
    """Broad difference between two surfaces, ignoring places where the ground itself changed."""
    good = usable & np.isfinite(gap) & (np.abs(gap) < 4)
    for limit in (1.5, 0.8, 0.5):
        weight = gaussian_filter(good.astype("float64"), sigma)
        bias = gaussian_filter(np.where(good, gap, 0.0), sigma) / np.maximum(weight, 1e-9)
        good = usable & np.isfinite(gap) & (np.abs(gap - bias) < limit)
    weight = gaussian_filter(good.astype("float64"), sigma)
    return gaussian_filter(np.where(good, gap, 0.0), sigma) / np.maximum(weight, 1e-9), good


def main():
    run = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "DroneDEM_runs/full"
    results, products = run / "results", run / "products"
    with rasterio.open(results / "dsm_filled.tif") as src:
        crs = src.crs
    zones = load_zones(results / "tailings_zones.geojson", crs)
    corners = np.vstack([np.array(g["coordinates"][0]) for g in zones.values()])
    west, south = np.floor(corners.min(0) - 60)
    east, north = np.ceil(corners.max(0) + 60)
    shape = (int((north - south) / CELL), int((east - west) / CELL))
    grid = from_origin(west, north, CELL, CELL)

    def load(name, band=1, method=Resampling.average):
        out = np.full(shape, np.nan, "float32")
        with rasterio.open(results / name) as src:
            reproject(rasterio.band(src, band), out, dst_transform=grid, dst_crs=crs,
                      dst_nodata=np.nan, resampling=method)
        return out

    def inside(geometry):
        return geometry_mask([geometry], shape, grid, invert=True)

    drone = load("dsm_filled.tif")
    measured = np.isfinite(load("dsm.tif"))
    usgs = load("usgs_terrain.tif", method=Resampling.bilinear)
    rgb = np.nan_to_num(np.dstack([load("orthomosaic.tif", b) for b in (1, 2, 3)]))
    green = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / (rgb.sum(2) + 1)

    water = usgs < WATER + SHORE
    bias, stable = smooth_bias(drone - usgs, measured & ~water, 25 / CELL)
    surface = drone - bias
    # Trees and the false peak are replaced by the lidar ground; so are cells without photos
    tree = (surface - usgs > 1.0) & (median_filter(green, 5) > 0.04)
    swap = tree | ~np.isfinite(surface) | inside({"type": "Polygon",
                                                 "coordinates": [[*FALSE_PEAK, FALSE_PEAK[0]]]})
    surface = np.where(swap, usgs, surface)
    # Water has no volume, unless gravel has clearly been put there since the lidar
    surface = np.where(water & (surface < WATER + 1.0), WATER, surface)

    # Ground surface joining the edges of all zones together, worked out on 1 m cells
    whole = np.any([inside(g) for g in zones.values()], axis=0)
    small = usgs[:shape[0] // 2 * 2, :shape[1] // 2 * 2].reshape(shape[0] // 2, 2, shape[1] // 2, 2).mean((1, 3))
    small = np.maximum(median_filter(small, 5), WATER)
    gaps = whole[::2, ::2][:small.shape[0], :small.shape[1]]
    ground = np.kron(interpolate_gaps(small, gaps), np.ones((2, 2)))
    ground = np.pad(ground, ((0, shape[0] - ground.shape[0]), (0, shape[1] - ground.shape[1])), "edge")

    area = CELL * CELL
    rows = []
    for name, geometry in zones.items():
        m = inside(geometry)
        land = m & (surface > WATER + SHORE)
        change = (surface - usgs)[m]
        rows.append({
            "zone": name, "land_ha": land.sum() * area / 1e4,
            "above_water_m3": np.maximum(surface - WATER, 0)[m].sum() * area,
            "above_ground_m3": np.maximum(surface - ground, 0)[m].sum() * area,
            "lidar_above_water_m3": np.maximum(usgs - WATER, 0)[m].sum() * area,
            "lidar_above_ground_m3": np.maximum(usgs - ground, 0)[m].sum() * area,
            "mean_height_m": (surface - WATER)[land].mean(),
            "highest_m": np.percentile((surface - WATER)[land], 99.5),
            "raised_since_lidar_m3": change[change > 0.5].sum() * area,
            "lowered_since_lidar_m3": -change[change < -0.5].sum() * area,
            "not_from_photos": (swap | ~measured)[m & ~water].mean(),
            "mean_bias_removed_m": bias[m & ~water].mean(),
            "leftover_spread_m": 1.4826 * np.nanmedian(np.abs((surface - usgs)[m & ~water]))})
    keys = list(rows[0])
    sums = {k: sum(r[k] for r in rows) for k in keys if k.endswith(("m3", "ha"))}
    with open(products / "tailings_volume.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows + [{"zone": "Total", **sums}]:
            f.write(",".join("" if k not in r else r[k] if k == "zone" else f"{r[k]:.2f}"
                             for k in keys) + "\n")
    for r in rows + [{"zone": "Total", **sums}]:
        print("  ".join(f"{k}={v if isinstance(v, str) else format(v, ',.2f')}" for k, v in r.items()))
    print(f"trees swapped in zones: {(tree & whole).sum() * area:,.0f} m2; "
          f"10 cm height error = {sums['land_ha'] * 1e3:,.0f} m3")

    extent = (west, east, south, north)
    fig, axes = plt.subplots(1, 3, figsize=(30, 14), sharex=True, sharey=True, constrained_layout=True)
    axes[0].imshow(np.where(rgb.sum(2, keepdims=True) > 0, rgb / 255, 1), extent=extent)
    axes[0].set_title("Tailings zones, volume above water")
    for ax, data, options, title, label in (
            (axes[1], np.where(whole & (surface > WATER + SHORE), surface - WATER, np.nan),
             dict(cmap="viridis", vmin=0, vmax=9), "Height above the water", "Height (m)"),
            (axes[2], np.where(whole & ~water, surface - usgs, np.nan),
             dict(cmap="RdBu_r", vmin=-3, vmax=3), "Change since the 2022 lidar", "Change (m)")):
        shade = matplotlib.colors.LightSource(315, 40).hillshade(
            np.nan_to_num(usgs, nan=WATER), vert_exag=2, dx=CELL, dy=CELL)
        ax.imshow(shade, cmap="gray", vmin=-0.5, vmax=1.1, extent=extent)
        image = ax.imshow(data, extent=extent, **options)
        fig.colorbar(image, ax=ax, shrink=0.6, label=label)
        ax.set_title(title)
    for ax in axes:
        for (name, geometry), row in zip(zones.items(), rows):
            line = np.array(geometry["coordinates"][0])
            ax.plot(*line.T, color="red" if ax is axes[0] else "black", lw=1.5)
            if ax is axes[0]:
                ax.annotate(f"{name}\nabout {round(row['above_water_m3'], -4):,.0f} m³",
                            (min(line[:, 0].max(), east - 330), line[:, 1].max()), xytext=(12, 0),
                            textcoords="offset points", va="center",
                            bbox=dict(boxstyle="round", fc="white", alpha=0.85))
        ax.set_xlabel("Easting (m)")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.set(xlim=(west, east), ylim=(south, north))
        ax.xaxis.set_major_locator(plt.MultipleLocator(300))
    axes[0].set_ylabel("Northing (m)")
    fig.savefig(products / "tailings_volume.png", dpi=130)


if __name__ == "__main__":
    main()

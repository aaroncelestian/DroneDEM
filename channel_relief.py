#!/usr/bin/env python3
"""
Full-resolution colour images of the DEM, made for spotting subtle old river channels.

Usage: python channel_relief.py [run folder] [scale in metres] [--bare]
       (defaults: ~/DroneDEM_runs/full and 60)

--bare uses the 50 cm bare-ground DEM (plants and objects filtered out) instead of the 10 cm
surface, and writes to products/bare_ground.

Writes to <run folder>/products/fullres:
  channel_relief.tif/.jpg   height above or below the surrounding ground, slope removed
  elevation_color.tif/.jpg  plain elevation
  channel_relief_m.tif      the slope-removed heights in metres, for GIS
  channel_relief_overview.png   both datasets side by side with a colour scale
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib_config  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap
from PIL import Image
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter, map_coordinates

from surface_products import _coarse, _nearest_fill, _terrain_at, write_dem

# Relief colours: teal = lower than the surroundings, brown = higher. The scale is stretched
# around zero, so a 5 cm trace shows without 2 m banks turning solid. The darkest ends of the
# colour map are cut off because shading cannot be seen in them.
RELIEF_MAP = LinearSegmentedColormap.from_list(
    "relief", plt.get_cmap("BrBG_r")(np.linspace(0.10, 0.90, 256)))
RELIEF_NORM = AsinhNorm(linear_width=0.15, vmin=-2.0, vmax=2.0, clip=True)
HEIGHT_MAP = plt.get_cmap("viridis")


def local_trend(z, sigma):
    """Fit a tilted plane around every cell, weighted by distance; return its height there.

    A plain average would be biased along the edges of sloping ground, where one side is empty.
    """
    known = np.isfinite(z)
    weight = known.astype("float64")
    value = np.where(known, z - np.nanmean(z), 0.0)
    rows, cols = np.indices(z.shape, dtype="float64")
    y, x = (rows - rows.mean()) / sigma, (cols - cols.mean()) / sigma

    def blur(a):
        return gaussian_filter(a, sigma, truncate=3.0, mode="constant")

    s0 = blur(weight)
    sx, sy = blur(weight * x), blur(weight * y)
    sxx, sxy, syy = blur(weight * x * x), blur(weight * x * y), blur(weight * y * y)
    t0, tx, ty = blur(value), blur(value * x), blur(value * y)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my, mt = sx / s0, sy / s0, t0 / s0
        cxx, cxy, cyy = sxx / s0 - mx * mx, sxy / s0 - mx * my, syy / s0 - my * my
        cxt, cyt = tx / s0 - mx * mt, ty / s0 - my * mt
        det = cxx * cyy - cxy * cxy
        slope_x = (cxt * cyy - cyt * cxy) / det
        slope_y = (cyt * cxx - cxt * cxy) / det
        trend = mt + slope_x * (x - mx) + slope_y * (y - my)
    return np.where(known, trend + np.nanmean(z), np.nan)


def soft_light(z, cell, exaggeration=7.0):
    """Hillshade averaged over six light directions, so no channel hides along the light."""
    dy, dx = np.gradient(z, cell)
    dx, dy = dx * exaggeration, -dy * exaggeration
    length = np.sqrt(1 + dx * dx + dy * dy)
    total = np.zeros_like(z)
    for azimuth in np.radians(np.arange(0, 360, 60) + 15):
        across = np.cos(np.radians(40))
        light = (np.sin(np.radians(40)) - across * (np.sin(azimuth) * dx + np.cos(azimuth) * dy))
        # Uphill light from the northwest counts double, which keeps hollows looking hollow
        total += np.clip(light / length, 0, 1) * (3.0 if azimuth > np.radians(300) else 1.0)
    return total / 8


def brightness(shade):
    """Turn shading into a multiplier in which flat ground keeps its map colour."""
    return np.clip(1.0 + 1.6 * (shade / np.sin(np.radians(40)) - 1.0), 0.35, 1.25)[..., None]


def build_relief(run, scale=60.0, bare=False, log=print):
    """Write slope-removed relief maps for a finished reconstruction run."""
    run = Path(run).expanduser()
    out = run / "products" / ("bare_ground" if bare else "fullres")
    source = "dtm" if bare else "dsm"
    filled = run / "results" / f"{source}_filled.tif"
    if not filled.exists():
        raise FileNotFoundError(f"No filled {source.upper()} in {run}; reconstruct the survey first.")
    out.mkdir(parents=True, exist_ok=True)
    with rasterio.open(run / "results" / f"{source}_filled.tif") as src:
        dem = src.read(1, masked=True).astype("float32").filled(np.nan)
        cell, bounds, crs = src.res[0], src.bounds, src.crs
    with rasterio.open(run / "results" / f"{source}.tif") as src:
        guess = src.read(1, masked=True).filled(np.nan)
    guess = ~np.isfinite(guess) & np.isfinite(dem)
    factor = round(1.0 / cell)
    small = _coarse(dem, factor)
    trend = local_trend(small, scale / (factor * cell))
    trend_full = _nearest_fill(trend).astype("float32")
    low, high = np.nanpercentile(small, [1, 99])

    height, width = dem.shape
    relief_rgb = np.empty((height, width, 3), "uint8")
    height_rgb = np.empty((height, width, 3), "uint8")
    relief = np.empty((height, width), "float32")
    block, pad = 1000, 40
    for top in range(0, height, block):
        a, b = max(0, top - pad), min(height, top + block + pad)
        part = dem[a:b]
        known = np.isfinite(part)
        cut = slice(top - a, top - a + min(block, height - top))
        solid = _nearest_fill(part) if known.any() else np.zeros_like(part)
        # Light smoothing: 50 cm for the shading, 60 cm for the colour
        shade = soft_light(gaussian_filter(solid, 0.5 / cell), cell)[cut]
        smooth = gaussian_filter(solid, 0.6 / cell)[cut]
        rows, cols = np.mgrid[top:top + smooth.shape[0], 0:width]
        base = map_coordinates(trend_full, [(rows + 0.5) / factor - 0.5,
                                            (cols + 0.5) / factor - 0.5], order=1, mode="nearest")
        gap = smooth - base
        known = known[cut]
        light = brightness(shade)
        pale = guess[top:top + block][..., None]
        for target, cmap, value in ((relief_rgb, RELIEF_MAP, RELIEF_NORM(gap)),
                                    (height_rgb, HEIGHT_MAP, (smooth - low) / (high - low))):
            rgb = np.clip(cmap(np.clip(value, 0, 1))[..., :3] * light, 0, 1)
            rgb = np.where(pale, 0.7 * rgb + 0.3, rgb)  # estimated cells are washed out
            rgb[~known] = 1
            target[top:top + block] = (rgb * 255).astype("uint8")
        relief[top:top + block] = np.where(known, gap, np.nan)

    Image.MAX_IMAGE_PIXELS = None
    for name, rgb in (("channel_relief", relief_rgb), ("elevation_color", height_rgb)):
        with rasterio.open(out / f"{name}.tif", "w", driver="GTiff", width=width, height=height,
                           count=3, dtype="uint8", crs=crs, photometric="rgb", tiled=True,
                           transform=from_origin(bounds.left, bounds.top, cell, cell),
                           compress="deflate", predictor=2, BIGTIFF="IF_SAFER",
                           num_threads="all_cpus") as dst:
            dst.write(rgb.transpose(2, 0, 1))
            dst.build_overviews([2, 4, 8, 16, 32], rasterio.enums.Resampling.average)
        Image.fromarray(rgb).save(out / f"{name}.jpg", quality=95, subsampling=0)
    write_dem(out / "channel_relief_m.tif", relief, bounds.left, bounds.top, cell, crs)

    # Side by side with the reference terrain: what shows in both is unlikely to be a processing artefact
    x = bounds.left + (np.arange(small.shape[1]) + 0.5) * factor * cell
    y = bounds.top - (np.arange(small.shape[0]) + 0.5) * factor * cell
    gx, gy = np.meshgrid(x, y)
    terrain = next((run / "results" / name for name in
                    ("reference_terrain.tif", "usgs_terrain.tif")
                    if (run / "results" / name).exists()), None)
    if terrain is None:
        raise FileNotFoundError(f"No reference terrain in {run / 'results'}")
    usgs = _terrain_at(terrain, gx.ravel(), gy.ravel())
    usgs = np.where(np.isfinite(small), usgs.reshape(gx.shape), np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(22, 11.5), sharex=True, sharey=True)
    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    for ax, z, title in zip(axes, (small, usgs),
                            ("Drone, bare ground" if bare else "Drone survey", "Reference terrain")):
        gap = z - local_trend(z, scale / (factor * cell))
        shade = soft_light(_nearest_fill(z), factor * cell)
        rgb = np.clip(RELIEF_MAP(RELIEF_NORM(gap))[..., :3] * brightness(shade), 0, 1)
        rgb[~np.isfinite(z)] = 1
        ax.imshow(rgb, extent=extent)
        ax.set(title=title, xlabel="Easting (m)")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Northing (m)")
    fig.colorbar(plt.cm.ScalarMappable(RELIEF_NORM, RELIEF_MAP), ax=axes,
                 shrink=0.7, pad=0.02, extend="both",
                 ticks=[-2, -1, -0.5, -0.2, 0, 0.2, 0.5, 1, 2], format="%g",
                 label=f"Height relative to the surrounding ~{scale:.0f} m (m)")
    fig.savefig(out / "channel_relief_overview.png", dpi=200, bbox_inches="tight")
    log(f"{width} x {height} px at {cell * 100:.0f} cm")
    for path in sorted(out.iterdir()):
        log(f"{path.stat().st_size / 1e6:7.0f} MB  {path}")
    return out


def main():
    bare = "--bare" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--bare"]
    run = Path(args[0]).expanduser() if args else Path.home() / "DroneDEM_runs/full"
    scale = float(args[1]) if len(args) > 1 else 60.0
    build_relief(run, scale=scale, bare=bare)


if __name__ == "__main__":
    main()

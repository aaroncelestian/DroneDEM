#!/usr/bin/env python3
"""
Map of gold assays, terrain and the drilling plan, with suggested changes.

Usage: python gold_targets.py [run folder]     (default: ~/DroneDEM_runs/full)

Assays and sample coordinates: Celestian, Initial Dig Documents v4 (Tables 3 and A1).
Drill holes: the "Revised Drill Hole Field Map" (ED numbers), an exact 100 m grid read to about
3 m. Drilled and planned holes follow the hand-marked copy of 25 December 2026.

Writes products/gold_targets.png and products/drill_holes.csv.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib_config  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from rasterio.warp import transform

from channel_relief import RELIEF_MAP, RELIEF_NORM, brightness, local_trend, soft_light
from pit_map import add_grid, read, scale_bar

CRS = "EPSG:32612"
BELOW = 0.0015  # drawn value for results under the 0.003 g/t detection limit
SAMPLES = {  # name: latitude, longitude, fire assay in g/t (None = no result in the report)
    "NFM1": (46.737361, -111.868903, BELOW), "NFM2": (46.737804, -111.868973, 0.003),
    "NFE1": (46.733551, -111.865041, None), "NFE2": (46.734009, -111.865655, None),
    "NFE3": (46.734359, -111.866151, 0.049), "NF0": (46.732685, -111.865125, 0.159),
    "NF1": (46.733123, -111.865708, BELOW), "NF2": (46.733302, -111.866251, BELOW),
    "NF3": (46.733551, -111.866645, 0.008), "NF4": (46.733634, -111.867170, 0.003),
    "NF5": (46.733870, -111.867608, BELOW), "NF6": (46.734103, -111.867996, BELOW),
    "NT1": (46.732601, -111.868785, 0.064), "NT2": (46.732794, -111.869043, 0.013),
    "NT3": (46.733127, -111.869233, 0.188), "NT4": (46.733420, -111.869400, 0.059),
    "BDR1": (46.738003, -111.866057, 0.004), "BDR2": (46.735892, -111.858368, 3.48),
    "P3 / NE2": (46.736728, -111.866894, 40.0)}
# ED numbers run northeast along each row, starting from ED-001; rows step northwest
ROW_LENGTHS = (8, 8, 7, 6, 6, 5, 5, 4, 3)
START, ALONG, ACROSS = (434020.8, 5175788.4), (75.65, 65.36), (-64.29, 76.40)
DEQ_ROWS = (1, 2, 4, 7, 11, 16, 22, 29, 37, 45, 50)  # first DH number of each east-west row
DRILLED = {1, 2, 3, 6, 7, 8, 21, 22, 23, 33, 34, 35}
NEXT, FINAL = {43, 44, 45}, {51, 52}
SUGGESTED = {37, 24}
LOWER_BEDROCK = 1102.0  # Berg and Landry (MBMG Bulletin 136): lowest terrace, 3,615 ft


def main():
    run = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "DroneDEM_runs/full"
    bounds = (433380, 5175700, 434620, 5176620)
    wide = (433080, 5175400, 434900, 5176730)
    z = read(run / "results" / "usgs_terrain.tif", wide, 1.0)
    relief = z - local_trend(z, 60)
    known = np.isfinite(z)
    rgb = RELIEF_MAP(RELIEF_NORM(np.where(known, relief, 0)))[..., :3]
    rgb = np.clip(rgb * brightness(soft_light(np.where(known, z, np.nanmedian(z)), 1.0)), 0, 1)
    rgb = 0.35 + 0.65 * rgb
    rgb[~known] = 1

    holes = {}
    for row, count in enumerate(ROW_LENGTHS):
        for k in range(count):
            level = row + k
            holes[len(holes) + 1] = (DEQ_ROWS[level] + k - max(0, level - 8),
                                     START[0] + ALONG[0] * k + ACROSS[0] * row,
                                     START[1] + ALONG[1] * k + ACROSS[1] * row)
    fig, ax = plt.subplots(figsize=(18, 13.5))
    ax.imshow(rgb, extent=(wide[0], wide[2], wide[1], wide[3]), zorder=1)
    add_grid(ax, bounds, CRS, 0.002, 3)
    white = [withStroke(linewidth=3, foreground="white")]

    with open(run / "products" / "drill_holes.csv", "w") as f:
        f.write("hole,deq_hole,status,latitude,longitude,easting_m,northing_m,ground_m,"
                "feet_to_1102m_bedrock\n")
        for n, (deq, x, y) in holes.items():
            row, col = int(wide[3] - y), int(x - wide[0])
            ground = float(np.nanmean(z[row - 2:row + 3, col - 2:col + 3]))
            (lon,), (lat,) = transform(CRS, "EPSG:4326", [x], [y])
            status, color = (("drilled", "green") if n in DRILLED else ("next", "blue") if n in NEXT
                             else ("final", "blue") if n in FINAL
                             else ("suggested", "darkorange") if n in SUGGESTED else ("", "0.35"))
            f.write(f"ED-{n:03d},DH-{deq:02d},{status},{lat:.5f},{lon:.5f},{x:.0f},{y:.0f},"
                    f"{ground:.1f},{(ground - LOWER_BEDROCK) / 0.3048:.0f}\n")
            open_box = status not in ("", "drilled")
            ax.plot(x, y, "s", ms=15 if open_box else 11 if status else 6, color=color,
                    mfc="none" if open_box else color, mew=2.5 if open_box else 1, zorder=3)
            ax.annotate(f"ED-{n:03d}", (x, y), xytext=(0, 13 if status else 8),
                        textcoords="offset points", ha="center", color=color, path_effects=white,
                        weight="bold" if status else "normal", fontsize=11 if status else 8,
                        zorder=6)

    lat, lon, gold = zip(*SAMPLES.values())
    xs, ys = transform("EPSG:4326", CRS, lon, lat)
    has = np.array([g is not None for g in gold])
    xs, ys = np.array(xs), np.array(ys)
    ax.scatter(xs[~has], ys[~has], s=130, facecolor="white", edgecolor="black", zorder=4)
    dots = ax.scatter(xs[has], ys[has], c=[g for g in gold if g is not None], s=190, cmap="plasma",
                      norm=LogNorm(0.001, 50), edgecolor="black", linewidth=1.2, zorder=5)
    for name, x, y, g in zip(SAMPLES, xs, ys, gold):
        value = "no result" if g is None else "<0.003" if g == BELOW else f"{g:g}"
        side = -1 if name in ("NF1", "NF2", "NF4", "NF5", "NF6", "NT1", "NT2", "NT3",
                              "NT4") else 1
        ax.annotate(f"{name}: {value}", (x, y), xytext=(11 * side, -3), textcoords="offset points",
                    ha="left" if side > 0 else "right", va="center", fontsize=11, zorder=7,
                    weight="bold" if g and g > 1 else "normal", path_effects=white)
    fig.colorbar(dots, ax=ax, shrink=0.6, pad=0.02, label="Gold (g/t)", format="%g")
    ax.legend(handles=[
        Line2D([], [], marker="s", ls="", ms=11, color="green", label="Drilled (crossed out)"),
        Line2D([], [], marker="s", ls="", ms=13, mfc="none", mec="blue", mew=2.5,
               label="Planned: next and final"),
        Line2D([], [], marker="s", ls="", ms=13, mfc="none", mec="darkorange", mew=2.5,
               label="Suggested change"),
        Line2D([], [], marker="s", ls="", ms=6, color="0.35", label="Other permitted holes"),
        Line2D([], [], marker="o", ls="", ms=11, mfc="white", mec="black",
               label="Sampled, no fire assay in report")], loc="lower right", framealpha=0.95)
    scale_bar(ax, bounds, 200)
    ax.set_title("Drilling plan, gold assays and terrain\n"
                 "Background: ground lower (teal) or higher (brown) than its surroundings")
    fig.savefig(run / "products" / "gold_targets.png", dpi=170)


if __name__ == "__main__":
    main()

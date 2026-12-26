#!/usr/bin/env python3
"""Location map for the Eldorado Bar drone survey."""

from __future__ import annotations

import json
import sys
import urllib.request
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import matplotlib_config  # noqa: E402, F401

STATES = "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json"
TOPO = ("https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/"
        "MapServer/export")
NAIP = ("https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/"
        "ImageServer/exportImage")
SITE = (-111.863372, 46.736064)
HELENA = (-112.0391, 46.5891)
HAUSER = (-111.8160, 46.6801)


def download(url, dest=None):
    with urllib.request.urlopen(url, timeout=90) as reply:
        data = reply.read()
    if dest is not None:
        dest.write_bytes(data)
    return data


def montana_ring(path):
    data = json.loads(path.read_text())
    for feature in data["features"]:
        if feature["properties"]["name"] == "Montana":
            geom = feature["geometry"]
            if geom["type"] == "Polygon":
                return np.array(geom["coordinates"][0])
            return np.array(geom["coordinates"][0][0])
    raise RuntimeError("Montana was not in the state file")


def fetch_basemap(service, bounds, size, path, image_server=False):
    west, south, east, north = bounds
    query = (f"{service}?bbox={west},{south},{east},{north}&bboxSR=4326"
             f"&imageSR=4326&size={size[0]},{size[1]}&format=png&f=image")
    download(query, path)
    return np.array(Image.open(path).convert("RGB"))


def survey_outline():
    dsm = Path.home() / "DroneDEM_runs/full/results/dsm.tif"
    with rasterio.open(dsm) as src:
        bounds = src.bounds
        mask = src.read(1, masked=True)
        valid = ~np.ma.getmaskarray(mask)
    rows, cols = np.nonzero(valid)
    step = max(1, len(rows) // 4000)
    xs = bounds.left + (cols[::step] + 0.5) * (bounds.right - bounds.left) / valid.shape[1]
    ys = bounds.top - (rows[::step] + 0.5) * (bounds.top - bounds.bottom) / valid.shape[0]
    to_ll = Transformer.from_crs("EPSG:32612", "EPSG:4326", always_xy=True)
    lon, lat = to_ll.transform(xs, ys)
    corners_x = [bounds.left, bounds.right, bounds.right, bounds.left, bounds.left]
    corners_y = [bounds.bottom, bounds.bottom, bounds.top, bounds.top, bounds.bottom]
    clon, clat = to_ll.transform(corners_x, corners_y)
    return np.column_stack([lon, lat]), np.column_stack([clon, clat])


def main():
    figures = HERE / "figures"
    cache = HERE / "cache"
    figures.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)

    states = cache / "us-states.json"
    if not states.exists():
        download(STATES, states)
    montana = montana_ring(states)
    cloud, box = survey_outline()

    regional_bounds = (-112.08, 46.60, -111.68, 46.84)
    local_bounds = (-111.90, 46.715, -111.83, 46.755)
    regional = fetch_basemap(TOPO, regional_bounds, (1400, 900), cache / "hauser_regional.png")
    local = fetch_basemap(NAIP, local_bounds, (1200, 900), cache / "eldorado_local.png")

    fig = plt.figure(figsize=(11.2, 8.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1, 1.15],
                            wspace=0.18, hspace=0.22)

    ax0 = fig.add_subplot(grid[0, 0])
    ax0.fill(montana[:, 0], montana[:, 1], color="#d9c7a3", zorder=1)
    ax0.plot(montana[:, 0], montana[:, 1], color="0.25", lw=0.8, zorder=2)
    ax0.plot(*SITE, "o", color="#c0392b", ms=7, zorder=3)
    ax0.annotate("Eldorado Bar", SITE, xytext=(8, 8), textcoords="offset points",
                 fontsize=9, color="#c0392b")
    ax0.set(xlim=(-116.2, -103.9), ylim=(44.3, 49.1), xlabel="Longitude",
            ylabel="Latitude", title="Montana")
    ax0.set_aspect(1 / np.cos(np.radians(46.7)))
    ax0.grid(alpha=0.25)

    ax1 = fig.add_subplot(grid[0, 1])
    ax1.imshow(regional, extent=(regional_bounds[0], regional_bounds[2],
                                 regional_bounds[1], regional_bounds[3]),
               origin="upper")
    ax1.plot(box[:, 0], box[:, 1], color="#f1c40f", lw=2.4)
    ax1.plot(*HELENA, "o", color="white", ms=5, mec="black")
    ax1.annotate("Helena", HELENA, xytext=(8, 6), textcoords="offset points",
                 color="black", fontsize=9)
    ax1.annotate("Hauser Lake", HAUSER, xytext=(6, 6), textcoords="offset points",
                 color="black", fontsize=9)
    ax1.annotate("Eldorado Bar", SITE, xytext=(6, 8), textcoords="offset points",
                 color="#c0392b", fontsize=9, fontweight="bold")
    ax1.set(xlabel="Longitude", ylabel="Latitude", title="Hauser Lake and Eldorado Bar")
    ax1.set_xticks([-112.05, -111.95, -111.85, -111.75])
    ax1.ticklabel_format(useOffset=False, style="plain")
    ax1.grid(False)

    ax2 = fig.add_subplot(grid[1, :])
    ax2.imshow(local, extent=(local_bounds[0], local_bounds[2],
                              local_bounds[1], local_bounds[3]),
               origin="upper")
    ax2.plot(box[:, 0], box[:, 1], color="#f1c40f", lw=2.0, label="Survey extent")
    ax2.set(xlabel="Longitude", ylabel="Latitude",
            title="Drone survey on Eldorado Bar")
    ax2.set_xticks([-111.89, -111.87, -111.85, -111.83])
    ax2.ticklabel_format(useOffset=False, style="plain")
    ax2.grid(False)
    ax2.legend(loc="lower right", frameon=True, fontsize=9)
    scale_deg = 1000 / (111_320 * np.cos(np.radians(46.736)))
    x0, y0 = -111.848, 46.7185
    ax2.plot([x0, x0 + scale_deg], [y0, y0], color="white", lw=4, solid_capstyle="butt")
    ax2.plot([x0, x0 + scale_deg], [y0, y0], color="black", lw=2, solid_capstyle="butt")
    ax2.text(x0 + scale_deg / 2, y0 + 0.0012, "1 km", ha="center", va="bottom",
             fontsize=9, color="black",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1.5))

    out = figures / "fig01_location.png"
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main()

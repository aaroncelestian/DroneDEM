#!/usr/bin/env python3
"""Copy survey maps out of a run folder as pictures and GIS files."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

PREVIEW = "preview"
PICTURE = "picture"
GIS = "gis"
KINDS = (PREVIEW, PICTURE, GIS)


def _existing(path: Path | None) -> Path | None:
    if path is None:
        return None
    path = Path(path)
    return path if path.exists() else None


def _item(key, label, preview=None, picture=None, gis=None, render=None):
    gis_paths = [Path(path) for path in (gis or []) if Path(path).exists()]
    preview = _existing(preview)
    picture = _existing(picture)
    if preview is None and picture is None and not gis_paths and render is None:
        return None
    return {
        "key": key,
        "label": label,
        "preview": preview,
        "picture": picture,
        "gis": gis_paths,
        "render": render,
    }


def catalog(project: Path) -> list[dict]:
    """Maps that can be exported from a finished run."""
    project = Path(project)
    products = project / "products"
    results = project / "results"
    items = []

    def add(item):
        if item is not None:
            items.append(item)

    dsm = results / "dsm_filled.tif"
    if not dsm.exists():
        dsm = results / "dsm.tif"
    dtm = results / "dtm_filled.tif"
    if not dtm.exists():
        dtm = results / "dtm.tif"
    ortho = results / "orthomosaic.tif"

    add(_item("surface_hillshade", "Surface hillshade",
              preview=products / "dsm_filled_hillshade.png"
              if (products / "dsm_filled_hillshade.png").exists()
              else products / "dsm_hillshade.png",
              picture=products / "dsm_filled_picture.png",
              gis=[dsm],
              render={"kind": "dem", "source": dsm} if dsm.exists() else None))
    add(_item("bare_hillshade", "Bare-ground hillshade",
              preview=products / "dtm_filled_hillshade.png"
              if (products / "dtm_filled_hillshade.png").exists()
              else products / "dtm_hillshade.png",
              picture=products / "dtm_filled_picture.png",
              gis=[dtm],
              render={"kind": "dem", "source": dtm} if dtm.exists() else None))
    add(_item("surface_picture", "Surface picture",
              preview=products / "dsm_filled_picture.png",
              picture=products / "dsm_filled_picture.png",
              gis=[dsm],
              render={"kind": "dem", "source": dsm} if dsm.exists() else None))
    add(_item("bare_picture", "Bare-ground picture",
              preview=products / "dtm_filled_picture.png",
              picture=products / "dtm_filled_picture.png",
              gis=[dtm],
              render={"kind": "dem", "source": dtm} if dtm.exists() else None))
    add(_item("orthomosaic", "Orthomosaic",
              preview=products / "orthomosaic.png",
              gis=[ortho],
              render={"kind": "ortho", "source": ortho} if ortho.exists() else None))
    cleaned = results / "orthomosaic_clean.tif"
    if cleaned.exists():
        add(_item("orthomosaic_clean", "Cleaned orthomosaic",
                  preview=products / "orthomosaic_clean.png",
                  gis=[cleaned],
                  render={"kind": "ortho", "source": cleaned}))
    add(_item("coverage", "Coverage", preview=products / "coverage.png"))
    add(_item("lidar_hillshade", "Lidar hillshade",
              preview=products / "lidar_hillshade.png",
              picture=products / "lidar_hillshade.png",
              gis=[results / "usgs_terrain.tif"],
              render={"kind": "dem", "source": results / "usgs_terrain.tif"}
              if (results / "usgs_terrain.tif").exists() else None))
    add(_item("dtm_minus_terrain", "DTM minus reference terrain",
              preview=products / "dtm_minus_terrain.png"
              if (products / "dtm_minus_terrain.png").exists()
              else products / "dtm_minus_usgs.png",
              gis=[results / "dtm.tif", results / "usgs_terrain.tif"]))
    add(_item("photo_placement", "Photo placement",
              preview=products / "photo_placement.png"))
    add(_item("relief", "Relief overview",
              preview=products / "fullres" / "channel_relief_overview.png",
              picture=products / "fullres" / "channel_relief_overview.png"))
    add(_item("bare_relief", "Bare-ground relief",
              preview=products / "bare_ground" / "channel_relief_overview.png",
              picture=products / "bare_ground" / "channel_relief_overview.png"))
    add(_item("topo", "Topographic map",
              preview=products / "topo_map.png",
              picture=products / "topo_map.png",
              gis=[products / "topo_map.pdf", products / "contours.geojson", dtm]))
    add(_item("profiles", "Elevation profiles",
              preview=products / "topo_transects.png",
              gis=[products / "topo_transects.csv"]))
    add(_item("pits", "Feature map",
              preview=products / "dem_pits_latlong.png",
              gis=[products / "pits_latlong.csv"]))
    add(_item("pit_closeup", "Feature close-up",
              preview=products / "dem_pits_closeup.png"))
    add(_item("detail_regions", "High-resolution areas",
              preview=products / "detail_regions.png"))

    for path in sorted(products.glob("detail_*_hillshade.png")):
        name = path.name[len("detail_"):-len("_hillshade.png")]
        folder = results / "detail" / name
        source = folder / "dsm_filled.tif"
        if not source.exists():
            source = folder / "dsm.tif"
        add(_item(f"detail_{name}_surface", f"{name} high-resolution surface",
                  preview=path, gis=[source],
                  render={"kind": "dem", "source": source} if source.exists() else None))
    for path in sorted(products.glob("detail_*_orthomosaic.png")):
        name = path.name[len("detail_"):-len("_orthomosaic.png")]
        source = results / "detail" / name / "orthomosaic.tif"
        add(_item(f"detail_{name}_ortho", f"{name} high-resolution orthomosaic",
                  preview=path, gis=[source],
                  render={"kind": "ortho", "source": source} if source.exists() else None))
    return items


def _safe_name(label: str) -> str:
    keep = []
    for char in label:
        keep.append(char if char.isalnum() or char in "-_" else "_")
    name = "".join(keep).strip("_")
    while "__" in name:
        name = name.replace("__", "_")
    return name or "map"


def _copy(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def _hillshade_rgb(data, pixel, low=None, scale=None):
    from matplotlib.colors import LightSource

    empty = np.ma.getmaskarray(data) if np.ma.isMaskedArray(data) else ~np.isfinite(data)
    values = np.ma.compressed(data) if np.ma.isMaskedArray(data) else data[np.isfinite(data)]
    if low is None or scale is None:
        if values.size == 0:
            raise ValueError("This DEM has no valid heights to export.")
        low, high = np.percentile(values, [1, 99])
        scale = high - low if high > low else 1.0
    filled = data.filled(low) if np.ma.isMaskedArray(data) else np.where(np.isfinite(data), data, low)
    shade = LightSource(azdeg=315, altdeg=45).hillshade(filled, vert_exag=2, dx=pixel, dy=pixel)
    import matplotlib.pyplot as plt
    color = plt.get_cmap("terrain")(np.clip((filled - low) / scale, 0, 1) * 0.9)[..., :3]
    rgb = np.clip(color * (0.35 + 0.9 * shade[..., None]), 0, 1)
    rgb[empty] = 1
    return (rgb * 255).astype("uint8")


def _png_profile(width, height):
    return {"driver": "PNG", "width": width, "height": height, "count": 3, "dtype": "uint8"}


def write_dem_picture(source: Path, target: Path, log=print) -> Path:
    """Write a full-resolution colour hillshade PNG from a DEM GeoTIFF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib_config  # noqa: F401
    import rasterio
    from rasterio.windows import Window

    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(source) as src:
        log(f"Rendering {source.name} at {src.width} × {src.height}")
        sample = src.read(1, masked=True, out_shape=(
            max(1, src.height // 8), max(1, src.width // 8)))
        values = sample.compressed()
        if values.size == 0:
            raise ValueError("This DEM has no valid heights to export.")
        low, high = np.percentile(values, [1, 99])
        scale = high - low if high > low else 1.0
        pixel = src.res[0]
        tile = 1024
        pad = 2
        with rasterio.open(target, "w", **_png_profile(src.width, src.height)) as dst:
            for row in range(0, src.height, tile):
                for col in range(0, src.width, tile):
                    height = min(tile, src.height - row)
                    width = min(tile, src.width - col)
                    r0 = max(0, row - pad)
                    c0 = max(0, col - pad)
                    r1 = min(src.height, row + height + pad)
                    c1 = min(src.width, col + width + pad)
                    data = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), masked=True)
                    rgb = _hillshade_rgb(data, pixel, low=low, scale=scale)
                    top = row - r0
                    left = col - c0
                    patch = rgb[top:top + height, left:left + width]
                    dst.write(np.transpose(patch, (2, 0, 1)),
                              window=Window(col, row, width, height))
    return target


def write_ortho_picture(source: Path, target: Path, log=print) -> Path:
    """Write a full-resolution PNG of an orthomosaic GeoTIFF."""
    import rasterio
    from rasterio.windows import Window

    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(source) as src:
        log(f"Writing {source.name} at {src.width} × {src.height}")
        tile = 1024
        with rasterio.open(target, "w", **_png_profile(src.width, src.height)) as dst:
            for row in range(0, src.height, tile):
                for col in range(0, src.width, tile):
                    height = min(tile, src.height - row)
                    width = min(tile, src.width - col)
                    window = Window(col, row, width, height)
                    rgb = src.read([1, 2, 3], window=window)
                    if rgb.dtype != np.uint8:
                        rgb = np.clip(rgb, 0, 255).astype("uint8")
                    mask = src.dataset_mask(window=window)
                    rgb = rgb.copy()
                    rgb[:, mask == 0] = 255
                    dst.write(rgb, window=window)
    return target


def export_maps(project: Path, destination: Path, keys=None, kinds=None, log=print) -> list[Path]:
    """Copy the chosen maps into `destination`. Returns the files written."""
    project = Path(project)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    kinds = tuple(kinds or KINDS)
    unknown = [kind for kind in kinds if kind not in KINDS]
    if unknown:
        raise ValueError(f"Unknown export kind: {', '.join(unknown)}")
    items = catalog(project)
    if keys is not None:
        wanted = set(keys)
        items = [item for item in items if item["key"] in wanted]
    if not items:
        raise ValueError("No maps are available to export from this run.")

    written = []
    copied_gis = set()
    for item in items:
        stem = _safe_name(item["label"])
        if PREVIEW in kinds and item["preview"] is not None:
            path = _copy(item["preview"], destination / f"{stem}_preview{item['preview'].suffix}")
            written.append(path)
            log(f"Wrote {path.name}")
        if GIS in kinds:
            for source in item["gis"]:
                source = Path(source).resolve()
                if source in copied_gis:
                    continue
                copied_gis.add(source)
                path = _copy(source, destination / source.name)
                written.append(path)
                log(f"Wrote {path.name}")
        if PICTURE in kinds:
            target = destination / f"{stem}.png"
            if item["picture"] is not None:
                written.append(_copy(item["picture"], target))
                log(f"Wrote {target.name}")
            elif item["render"] is not None:
                source = Path(item["render"]["source"])
                if item["render"]["kind"] == "dem":
                    written.append(write_dem_picture(source, target, log=log))
                else:
                    written.append(write_ortho_picture(source, target, log=log))
            elif item["preview"] is not None and PREVIEW not in kinds:
                written.append(_copy(item["preview"], destination / f"{stem}{item['preview'].suffix}"))
                log(f"Wrote {stem}{item['preview'].suffix}")
    if not written:
        raise ValueError("Nothing was written. Choose at least one export kind that these maps have.")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="finished reconstruction run folder")
    parser.add_argument("--out", type=Path, required=True, help="folder to write the exported maps")
    parser.add_argument("--kind", action="append", choices=KINDS,
                        help="preview, picture or gis; repeat to combine. Default: all three")
    parser.add_argument("--map", action="append", dest="maps",
                        help="map key to export; repeat to combine. Default: every map")
    args = parser.parse_args()
    written = export_maps(args.run, args.out, keys=args.maps, kinds=args.kind)
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Rebuild highlighted map areas as a higher-resolution point cloud, DEM and orthomosaic.

The survey cameras stay fixed. Only the photos that see the highlighted ground are
matched again, at the chosen point-cloud quality.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds

REGIONS_FILE = "products/detail_regions.json"
MIN_PHOTOS = 6
MARGIN_M = 40.0


def regions_path(project: Path) -> Path:
    return Path(project) / REGIONS_FILE


def load_regions(project: Path) -> dict:
    path = regions_path(project)
    if not path.exists():
        return {"quality": "ultra", "dem_cm": 3, "ortho_cm": 3, "regions": []}
    data = json.loads(path.read_text())
    data.setdefault("quality", "ultra")
    data.setdefault("dem_cm", 3)
    data.setdefault("ortho_cm", 3)
    data.setdefault("regions", [])
    return data


def save_regions(project: Path, data: dict) -> Path:
    path = regions_path(project)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=1))
    return path


def normalize_region(region: dict) -> dict:
    west, east = sorted((float(region["west"]), float(region["east"])))
    south, north = sorted((float(region["south"]), float(region["north"])))
    if east - west < 2 or north - south < 2:
        raise ValueError("A highlighted area needs to be at least 2 m on each side.")
    name = str(region.get("name") or "R1")
    return {"name": name, "west": west, "south": south, "east": east, "north": north}


def camera_footprint(camera: dict, ground_z: float) -> np.ndarray:
    """Ground corners of one photo, in the same local metres as the camera."""
    rotation = np.asarray(camera["rotation"], dtype="float64")
    centre = np.asarray(camera["center"], dtype="float64")
    fx, fy, cx, cy = camera["k"]
    width, height = camera["size"]
    corners = []
    for u, v in ((0, 0), (width, 0), (width, height), (0, height)):
        ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        ray_world = rotation.T @ ray_cam
        if abs(ray_world[2]) < 1e-8:
            continue
        scale = (ground_z - centre[2]) / ray_world[2]
        if scale <= 0:
            continue
        corners.append(centre[:2] + scale * ray_world[:2])
    return np.asarray(corners, dtype="float64")


def _boxes_overlap(a, b) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def photos_seeing_region(cameras: dict, offset, ground_z: float, region: dict,
                         margin: float = MARGIN_M) -> list[str]:
    """Photo names whose ground footprint overlaps the highlighted area."""
    region = normalize_region(region)
    target = (region["west"] - offset[0] - margin, region["south"] - offset[1] - margin,
              region["east"] - offset[0] + margin, region["north"] - offset[1] + margin)
    names = []
    for name, camera in cameras.items():
        footprint = camera_footprint(camera, ground_z)
        if len(footprint) < 3:
            continue
        box = (footprint[:, 0].min(), footprint[:, 1].min(),
               footprint[:, 0].max(), footprint[:, 1].max())
        if _boxes_overlap(box, target):
            names.append(name)
    return names


def photos_seeing_regions(cameras: dict, offset, ground_z: float, regions: list[dict],
                          margin: float = MARGIN_M) -> list[str]:
    names = []
    seen = set()
    for region in regions:
        for name in photos_seeing_region(cameras, offset, ground_z, region, margin):
            if name not in seen:
                seen.add(name)
                names.append(name)
    return names


def write_subset_model(project: Path, names: list[str], work: Path, log=print) -> Path:
    """Write a COLMAP undistorted model that contains only the selected photos."""
    import subprocess
    import sys

    project, work = Path(project), Path(work)
    work.parent.mkdir(parents=True, exist_ok=True)
    names_path = work.parent / "subset_photos.json"
    names_path.write_text(json.dumps(list(names)))
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("detail_subset.py")),
         str(project), str(names_path), str(work)],
        capture_output=True, text=True)
    if result.stdout:
        log(result.stdout.strip())
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "Could not write the photo subset.")
    return work


def crop_raster(source: Path, target: Path, west, south, east, north) -> Path:
    """Write the part of a GeoTIFF that covers the highlighted area."""
    with rasterio.open(source) as src:
        window = from_bounds(west, south, east, north, src.transform)
        window = window.round_offsets().round_lengths()
        data = src.read(window=window)
        transform = src.window_transform(window)
        profile = src.profile.copy()
        profile.update(height=data.shape[-2], width=data.shape[-1], transform=transform)
        target.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(target, "w", **profile) as dst:
            dst.write(data)
    return target


def _preview_hillshade(source: Path, target: Path, title: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib_config  # noqa: F401
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource

    with rasterio.open(source) as src:
        data = src.read(1, masked=True)
        bounds = src.bounds
        pixel = src.res[0]
    filled = data.filled(np.ma.median(data))
    shade = LightSource(azdeg=315, altdeg=45).hillshade(filled, dx=pixel, dy=pixel)
    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    low, high = np.percentile(data.compressed(), [1, 99])
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(shade, cmap="gray", extent=extent, vmin=0, vmax=1)
    tint = ax.imshow(data, cmap="terrain", extent=extent, alpha=0.45, vmin=low, vmax=high)
    fig.colorbar(tint, ax=ax, label="Elevation (m)", shrink=0.8)
    ax.set(title=title, xlabel="Easting (m)", ylabel="Northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.grid(False)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def _preview_ortho(source: Path, target: Path, title: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib_config  # noqa: F401
    import matplotlib.pyplot as plt

    with rasterio.open(source) as src:
        rgb = np.transpose(src.read([1, 2, 3]), (1, 2, 0))
        bounds = src.bounds
        mask = src.dataset_mask()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(np.dstack([rgb, mask]),
              extent=(bounds.left, bounds.right, bounds.bottom, bounds.top))
    ax.set(title=title, xlabel="Easting (m)", ylabel="Northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.grid(False)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def write_region_overview(project: Path, regions: list[dict], log=print) -> Path | None:
    """Draw the highlighted areas on the survey orthomosaic or hillshade."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib_config  # noqa: F401
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    project = Path(project)
    source = project / "results" / "orthomosaic.tif"
    if not source.exists():
        source = project / "results" / "dsm_filled.tif"
    if not source.exists():
        return None
    with rasterio.open(source) as src:
        factor = max(1, round(max(src.width, src.height) / 1800))
        shape = (max(1, src.height // factor), max(1, src.width // factor))
        bounds = src.bounds
        if src.count >= 3:
            rgb = np.transpose(src.read([1, 2, 3], out_shape=(3, *shape)), (1, 2, 0))
        else:
            band = src.read(1, out_shape=shape, masked=True)
            rgb = plt.get_cmap("terrain")(plt.Normalize()(band.filled(np.nan)))[..., :3]
            rgb = (rgb * 255).astype(np.uint8)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(rgb, extent=(bounds.left, bounds.right, bounds.bottom, bounds.top))
    for region in regions:
        region = normalize_region(region)
        ax.add_patch(Rectangle((region["west"], region["south"]),
                               region["east"] - region["west"],
                               region["north"] - region["south"],
                               fill=False, edgecolor="#f1c40f", linewidth=2))
        ax.text(region["west"], region["north"], f"  {region['name']}",
                color="#f1c40f", fontsize=10, fontweight="bold", va="bottom")
    ax.set(title=f"High-resolution areas: {project.name}",
           xlabel="Easting (m)", ylabel="Northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.grid(False)
    out = project / "products" / "detail_regions.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log(str(out))
    return out


def rebuild_detail(project: Path, options: dict | None = None, log=print,
                   progress=lambda value, stage: None,
                   should_stop=lambda: False) -> dict:
    """Densify the highlighted areas and write fine DEM and orthomosaic patches."""
    import reconstruction_runner as runner
    import surface_products

    project = Path(project).resolve()
    saved = load_regions(project)
    options = {**saved, **(options or {})}
    quality = options.get("quality") or "ultra"
    if quality not in runner.QUALITY_LEVELS:
        raise runner.ReconstructionError(f"Unknown point-cloud kind: {quality}")
    suggested = runner.suggested_resolution(quality)
    dem_cm = int(options.get("dem_cm") or suggested["dem_cm"])
    ortho_cm = int(options.get("ortho_cm") or suggested["ortho_cm"])
    regions = [normalize_region(region) for region in saved.get("regions", [])]
    if not regions:
        raise runner.ReconstructionError("Highlight at least one area on the map first.")
    if not (project / "cameras.json").exists():
        raise runner.ReconstructionError("Build the survey before rebuilding highlighted areas.")

    runner.engine_status()
    model = json.loads((project / "cameras.json").read_text())
    cameras = model["cameras"]
    offset = model["offset"]
    names = photos_seeing_regions(cameras, offset, model["ground_z"], regions)
    log(f"{len(names)} photos see the {len(regions)} highlighted area(s)")
    if len(names) < MIN_PHOTOS:
        raise runner.ReconstructionError(
            f"Only {len(names)} photos see the highlighted areas. Draw a larger box.")

    work = project / "detail" / "work"
    dense = project / "detail" / "dense"
    progress(5, "Preparing highlighted photos")
    write_subset_model(project, names, work / "undistorted", log=log)
    if should_stop():
        raise runner.ReconstructionError("Stopped.")

    shutil.rmtree(dense, ignore_errors=True)
    dense.mkdir(parents=True)
    log_path = project / "detail" / "log.txt"
    openmvs = runner.find_openmvs_bin()
    progress(15, "Importing highlighted photos")
    runner._stream([openmvs / runner.openmvs_tool_name("InterfaceCOLMAP"), "-w", dense,
                    "-i", work / "undistorted", "-o", dense / "scene.mvs",
                    "--image-folder", work / "undistorted" / "images"],
                   log_path, lambda t: None, should_stop)

    def line(text):
        log("  " + text)

    progress(25, f"Dense cloud ({runner.quality_label(quality)})")
    runner._stream([openmvs / runner.openmvs_tool_name("DensifyPointCloud"), "-w", dense,
                    "-i", dense / "scene.mvs", "-o", dense / "scene_dense.mvs",
                    "--resolution-level", runner.QUALITY_LEVELS[quality]],
                   log_path, line, should_stop)
    ply = dense / "scene_dense.ply"
    if not ply.exists():
        raise runner.ReconstructionError(f"The detail cloud was not written. See {log_path}")

    subset = {name: cameras[name] for name in names if name in cameras}
    results = project / "results" / "detail"
    products = project / "products"
    results.mkdir(parents=True, exist_ok=True)
    written = []
    checks = {}
    dtm_cell = max(dem_cm / 100, 0.10)
    for index, region in enumerate(regions, 1):
        progress(55 + int(40 * (index - 1) / len(regions)), f"Gridding {region['name']}")
        folder = results / region["name"]
        folder.mkdir(exist_ok=True)
        raw_dsm = folder / "dsm_full.tif"
        raw_dtm = folder / "dtm_full.tif"
        surface_products.make_dems(
            ply, subset, offset, model["crs"], model["ground_z"],
            raw_dsm, raw_dtm, dem_cm / 100, log=log, dtm_cell=dtm_cell,
            bounds=(region["west"] - offset[0] - 10, region["south"] - offset[1] - 10,
                    region["east"] - offset[0] + 10, region["north"] - offset[1] + 10))
        dsm = crop_raster(raw_dsm, folder / "dsm.tif",
                          region["west"], region["south"], region["east"], region["north"])
        dtm = crop_raster(raw_dtm, folder / "dtm.tif",
                          region["west"], region["south"], region["east"], region["north"])
        raw_dsm.unlink(missing_ok=True)
        raw_dtm.unlink(missing_ok=True)
        surface_products.fill_dem(dsm, folder / "dsm_filled.tif", folder / "dsm_filled_cells.tif",
                                  terrain_reference(project), log=log)
        surface_products.fill_dem(dtm, folder / "dtm_filled.tif", None,
                                  terrain_reference(project), log=log)
        ortho = folder / "orthomosaic.tif"
        surface_products.make_orthomosaic(
            project / "undistorted" / "images", cameras, offset,
            folder / "dsm_filled.tif", ortho, ortho_cm / 100, log=log,
            should_stop=should_stop)
        written.append(_preview_hillshade(
            folder / "dsm_filled.tif", products / f"detail_{region['name']}_hillshade.png",
            f"{region['name']} surface, {dem_cm} cm"))
        written.append(_preview_ortho(
            ortho, products / f"detail_{region['name']}_orthomosaic.png",
            f"{region['name']} orthomosaic, {ortho_cm} cm"))
        try:
            checks[region["name"]] = runner.check_detail(project, folder, model=model)
            log(runner.detail_summary(checks[region["name"]]))
        except Exception as error:  # The maps are still usable without the check.
            (folder / "check.json").unlink(missing_ok=True)
            log(f"WARNING: could not check {region['name']}: {error}")

    overview = write_region_overview(project, regions, log=log)
    if overview:
        written.append(overview)
    save_regions(project, {"quality": quality, "dem_cm": dem_cm, "ortho_cm": ortho_cm,
                           "regions": regions, "photos": names})
    survey_check = project / "check.json"
    if survey_check.exists():
        saved_check = json.loads(survey_check.read_text())
        saved_check["detail"] = {
            folder.name: json.loads((folder / "check.json").read_text())
            for folder in runner.detail_folders(project) if (folder / "check.json").exists()}
        survey_check.write_text(json.dumps(saved_check, indent=1))
    progress(100, "Highlighted areas rebuilt")
    return {"quality": quality, "photos": len(names), "regions": [r["name"] for r in regions],
            "maps": [str(path) for path in written], "checks": checks}


def terrain_reference(project: Path):
    import reconstruction_runner as runner
    return runner.terrain_reference(project)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--quality", default=None)
    parser.add_argument("--dem-cm", type=int)
    parser.add_argument("--ortho-cm", type=int)
    args = parser.parse_args()
    given = {"quality": args.quality, "dem_cm": args.dem_cm, "ortho_cm": args.ortho_cm}
    print(json.dumps(rebuild_detail(args.project, {k: v for k, v in given.items() if v is not None}),
                     indent=1))

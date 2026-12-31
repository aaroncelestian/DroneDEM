#!/usr/bin/env python3
"""
Solve camera positions with COLMAP. Started by reconstruction_runner.py as its own process.

It must not import pandas: pandas and pycolmap can each load a copy of the gflags library,
and the process aborts when both are present.

Usage: python colmap_worker.py <project folder>

Reads  <project>/cameras_in.json   photo names, positions in local meters, lens
Writes <project>/sfm/              COLMAP database and model
       <project>/cameras.json      solved cameras and quality figures
       <project>/undistorted/      undistorted photos and model for OpenMVS
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pycolmap


def step(name):
    print(f"[STEP] {name}", flush=True)


def extract(project, settings):
    """Find and match features. Only this slow part is reused between runs."""
    database = project / "sfm" / "database.db"
    done = project / "sfm" / "features_done.json"
    names = [p["name"] for p in settings["photos"]]
    recipe = {k: settings[k] for k in ("feature_image_size", "max_features",
                                       "match_distance", "match_neighbors")}
    recipe["camera_mode"] = settings.get("camera_mode", "single")
    recipe["photos"] = names
    if done.exists() and json.loads(done.read_text()) == recipe:
        print("Reusing features and matches from the last run", flush=True)
        write_priors(database, settings)
        return database
    shutil.rmtree(project / "sfm", ignore_errors=True)
    database.parent.mkdir(parents=True)

    step("features")
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "OPENCV"
    features = pycolmap.FeatureExtractionOptions()
    features.max_image_size = settings["feature_image_size"]
    features.sift.max_num_features = settings["max_features"]
    mode = (pycolmap.CameraMode.AUTO if settings.get("camera_mode") == "auto"
            else pycolmap.CameraMode.SINGLE)
    pycolmap.extract_features(database, project / "images", image_names=names,
                              camera_mode=mode,
                              reader_options=reader, extraction_options=features)
    write_priors(database, settings)

    step("matching")
    pairing = pycolmap.SpatialPairingOptions()
    pairing.max_distance = settings["match_distance"]
    pairing.max_num_neighbors = settings["match_neighbors"]
    pycolmap.match_spatial(database, pairing_options=pairing)
    done.write_text(json.dumps(recipe))
    return database


def write_priors(database, settings):
    """Store the camera positions in local meters, and the calibrated lens if there is one."""
    positions = {p["name"]: p for p in settings["photos"]}
    db = pycolmap.Database.open(database)
    names_by_id = {image.image_id: image.name for image in db.read_all_images()}
    priors = db.read_all_pose_priors()
    if len(priors) != len(positions):
        raise RuntimeError(f"Only {len(priors)} of {len(positions)} images have GPS in their EXIF")
    for prior in priors:
        photo = positions[names_by_id[prior.corr_data_id.id]]
        prior.position = np.array(photo["position"], dtype=float)
        prior.position_covariance = np.diag(np.square(photo["sigma"]).astype(float))
        prior.coordinate_system = pycolmap.PosePriorCoordinateSystem.CARTESIAN
        db.update_pose_prior(prior)
    if settings.get("lens"):
        for camera in db.read_all_cameras():
            camera.params = np.array(settings["lens"], dtype=float)
            camera.has_prior_focal_length = True
            db.update_camera(camera)
    db.close()


def solve(project, database, settings):
    """Place the photos with the lens held fixed, then adjust everything together.

    Over flat ground, focal length looks like flying height and lens distortion looks like
    a domed surface. Freeing them lowers the pixel error while bending the terrain, so a
    calibrated lens is kept as it is.
    """
    model_dir = project / "sfm" / "models"
    done = project / "sfm" / "mapping_done.json"
    if done.exists() and json.loads(done.read_text()) == settings:
        print("Reusing the placed images from the last run", flush=True)
        folders = [f for f in model_dir.iterdir() if (f / "images.bin").exists()]
        models = {f.name: pycolmap.Reconstruction(f) for f in folders}
        return finish(project, database, models, settings)

    step("mapping")
    done.unlink(missing_ok=True)
    shutil.rmtree(model_dir, ignore_errors=True)
    model_dir.mkdir()
    options = pycolmap.IncrementalPipelineOptions()
    options.use_prior_position = True
    options.use_robust_loss_on_prior_position = True
    refine = bool(settings.get("refine_camera", not settings.get("lens")))
    options.ba_refine_focal_length = refine
    options.ba_refine_extra_params = refine
    options.mapper.abs_pose_refine_focal_length = refine
    options.mapper.abs_pose_refine_extra_params = refine
    placed = {"count": 2}  # the first pair is placed together

    def on_photo():
        placed["count"] += 1
        print(f"[PLACED] {placed['count']}", flush=True)

    models = pycolmap.incremental_mapping(database, project / "images", model_dir, options,
                                          next_image_callback=on_photo)
    if not models:
        raise RuntimeError("COLMAP could not place the cameras")
    done.write_text(json.dumps(settings))
    return finish(project, database, models, settings)


def finish(project, database, models, settings):
    """Adjust the largest model as a whole."""
    models = sorted(models.values(), key=lambda m: m.num_reg_images(), reverse=True)

    db = pycolmap.Database.open(database)
    priors = db.read_all_pose_priors()
    db.close()
    if settings.get("terrain") and settings.get("lens"):
        step("terrain")
        tie_to_terrain(models[0], priors, project / settings["terrain"], settings["offset"])
    else:
        step("refine")
        refine(models[0], priors, refine_distortion=bool(
            settings.get("refine_camera", not settings.get("lens"))))
    return models


def refine(model, priors, rounds=3, refine_distortion=False, firm=False):
    """Adjust cameras and points together, with the position priors holding scale and height."""
    placed = {i for i, image in model.images.items() if image.has_pose}
    priors = [p for p in priors if p.corr_data_id.id in placed]
    for number in range(1, rounds + 1):
        options = pycolmap.BundleAdjustmentOptions()
        options.print_summary = False
        # Focal length and height above ground cannot be separated over flat ground, and GPS
        # only fixes the cameras, not the ground. Freeing the focal length shrinks both.
        options.refine_focal_length = False
        options.refine_principal_point = False
        options.refine_extra_params = refine_distortion
        options.ceres.loss_function_type = pycolmap.LossFunctionType.SOFT_L1
        options.ceres.solver_options.function_tolerance = 1e-6
        prior_options = pycolmap.PosePriorBundleAdjustmentOptions()
        # Raw GPS can hold outliers. Terrain-corrected heights must not be treated as such.
        prior_options.ceres.prior_position_loss_function_type = (
            pycolmap.LossFunctionType.TRIVIAL if firm else pycolmap.LossFunctionType.CAUCHY)
        config = pycolmap.BundleAdjustmentConfig()
        for image_id in placed:
            config.add_image(image_id)
        pycolmap.create_pose_prior_bundle_adjuster(
            options, prior_options, config, priors, model).solve()
        removed = pycolmap.ObservationManager(model).filter_all_points3D(3.0, 1.5)
        model.update_point_3d_errors()
        print(f"Refinement {number}/{rounds}: {model.compute_mean_reprojection_error():.3f} px, "
              f"{removed} poor observations removed", flush=True)


def tie_to_terrain(model, priors, terrain, offset, rounds=6):
    """Use known terrain as ground control for the camera heights.

    The barometer drifts by meters, and a large block of straight-down photos can bend by
    tens of meters with almost no effect on pixel error. The photos do measure height above
    ground well, so the smooth part of the gap to known terrain is taken out of the model,
    each camera is tied to known ground plus its measured height, and the model is adjusted.
    One value per camera leaves detail smaller than a photo's footprint to the photos.
    """
    import rasterio
    from scipy.ndimage import map_coordinates

    with rasterio.open(terrain) as src:
        heights = src.read(1).astype("float64")
        to_pixel = ~src.transform
    heights[heights < -1000] = np.nan
    by_image = {p.corr_data_id.id: p for p in priors}

    def measure():
        """Median gap between model ground and known ground under each camera."""
        ids = np.array(list(model.points3D.keys()))
        xyz = np.array([model.points3D[i].xyz for i in ids])
        col, row = to_pixel * (xyz[:, 0] + offset[0], xyz[:, 1] + offset[1])
        gap = xyz[:, 2] + offset[2] - map_coordinates(heights, [row - 0.5, col - 0.5],
                                                      order=1, cval=np.nan)
        gap_of = dict(zip(ids.tolist(), gap))
        gaps = {}
        for image_id, image in model.images.items():
            if image.has_pose and image_id in by_image:
                seen = np.array([gap_of[p.point3D_id] for p in image.get_observation_points2D()])
                seen = seen[np.isfinite(seen)]
                if len(seen) >= 30:
                    gaps[image_id] = float(np.median(seen))
        return gaps

    for number in range(1, rounds + 1):
        gaps = measure()
        size = np.abs(list(gaps.values()))
        print(f"Terrain round {number}/{rounds}: cameras off by {np.median(size):.2f} m "
              f"(median), {np.percentile(size, 95):.2f} m (95th percentile)", flush=True)
        worst = np.percentile(size, 95)
        if worst < 0.15 or (number > 2 and worst > 0.9 * previous):
            break
        previous = worst
        straighten(model, gaps)
        gaps = measure()
        for image_id, gap in gaps.items():
            prior = by_image[image_id]
            position = np.array(prior.position)
            position[2] = model.images[image_id].projection_center()[2] - gap
            prior.position = position
            prior.position_covariance = np.diag([4.0, 4.0, 0.09])
        refine(model, priors, rounds=1, firm=True)


def straighten(model, gaps, cell=20.0):
    """Lower or raise cameras and points by a smooth surface fitted to the gaps."""
    from scipy.interpolate import RBFInterpolator
    from scipy.ndimage import map_coordinates

    ids = list(gaps)
    where = np.array([model.images[i].projection_center()[:2] for i in ids])
    values = np.array([gaps[i] for i in ids])
    # Beyond the outermost cameras the nearest camera's value is used
    low = where.min(axis=0)
    count = np.ceil((where.max(axis=0) - low) / cell).astype(int) + 1
    gx, gy = np.meshgrid(low[0] + np.arange(count[0]) * cell, low[1] + np.arange(count[1]) * cell)
    nodes = np.column_stack([gx.ravel(), gy.ravel()])
    surface = RBFInterpolator(where / 100, values, neighbors=min(40, len(ids)), smoothing=1.0,
                              kernel="linear")(nodes / 100).reshape(gx.shape)

    def shift(xy):
        spot = (np.atleast_2d(xy) - low) / cell
        return map_coordinates(surface, [spot[:, 1], spot[:, 0]], order=1, mode="nearest")

    points = list(model.points3D.values())
    xyz = np.array([p.xyz for p in points])
    xyz[:, 2] -= shift(xyz[:, :2])
    for point, position in zip(points, xyz):
        point.xyz = position
    for image in model.images.values():
        if image.has_pose:
            pose = image.cam_from_world()
            center = image.projection_center()
            center[2] -= shift(center[:2])[0]
            turn = pose.rotation
            image.frame.set_cam_from_world(
                image.camera_id, pycolmap.Rigid3d(turn, -(turn.matrix() @ center)))


def export(project, models, settings):
    best = models[0]
    best_dir = project / "sfm" / "best"
    shutil.rmtree(best_dir, ignore_errors=True)
    best_dir.mkdir()
    best.write(best_dir)

    step("undistort")
    undistorted = project / "undistorted"
    shutil.rmtree(undistorted, ignore_errors=True)
    names = [image.name for image in best.images.values() if image.has_pose]
    pycolmap.undistort_images(undistorted, best_dir, project / "images", image_names=names,
                              jpeg_quality=95)

    flat = pycolmap.Reconstruction(undistorted / "sparse")
    cameras = {}
    for image in flat.images.values():
        if not image.has_pose:
            continue
        camera = flat.cameras[image.camera_id]
        fx, fy, cx, cy = camera.params
        pose = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
        cameras[image.name] = {
            "rotation": pose.rotation.matrix().tolist(),
            "center": image.projection_center().tolist(),
            "k": [fx, fy, cx, cy], "size": [camera.width, camera.height]}
    points = np.array([p.xyz for p in best.points3D.values()])
    result = {
        "offset": settings["offset"], "crs": settings["crs"], "cameras": cameras,
        "separate_models": len(models),
        "reprojection_error_px": best.compute_mean_reprojection_error(),
        "points": best.num_points3D(),
        "track_length": best.compute_mean_track_length(),
        "ground_z": float(np.median(points[:, 2])),
        "lens": {"model": "OPENCV",
                 "params": [float(v) for v in next(iter(best.cameras.values())).params]}}
    (project / "cameras.json").write_text(json.dumps(result))
    print(f"Placed {len(cameras)} images, error {result['reprojection_error_px']:.2f} px, "
          f"{result['points']} points", flush=True)


def main():
    project = Path(sys.argv[1])
    settings = json.loads((project / "cameras_in.json").read_text())
    pycolmap.logging.minloglevel = 1  # warnings and errors only
    pycolmap.logging.logtostderr = True
    database = extract(project, settings)
    export(project, solve(project, database, settings), settings)


if __name__ == "__main__":
    main()

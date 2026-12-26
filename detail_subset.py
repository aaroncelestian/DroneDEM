#!/usr/bin/env python3
"""Write a COLMAP undistorted model that contains only the selected photos.

This stays in its own process: pycolmap and pandas each load gflags, and importing
both in one process aborts.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pycolmap

MIN_PHOTOS = 6


def write_subset_model(project: Path, names: list[str], work: Path) -> int:
    project, work = Path(project), Path(work)
    source = project / "undistorted"
    sparse = work / "sparse"
    images = work / "images"
    shutil.rmtree(work, ignore_errors=True)
    sparse.mkdir(parents=True)
    images.mkdir()

    reconstruction = pycolmap.Reconstruction()
    reconstruction.read(str(source / "sparse"))
    keep = set(names)
    dropped = 0
    for image_id in list(reconstruction.reg_image_ids()):
        image = reconstruction.image(image_id)
        if image.name not in keep:
            reconstruction.deregister_frame(image.frame_id)
            dropped += 1
    kept = [reconstruction.image(image_id).name for image_id in reconstruction.reg_image_ids()]
    if len(kept) < MIN_PHOTOS:
        raise RuntimeError(f"Only {len(kept)} placed photos see the highlighted areas.")
    reconstruction.write_binary(str(sparse))
    for name in kept:
        src = source / "images" / name
        if not src.exists():
            raise FileNotFoundError(f"Undistorted photo is missing: {name}")
        (images / name).symlink_to(src.resolve())
    print(f"Subset model: {len(kept)} photos kept, {dropped} left out", flush=True)
    return len(kept)


def main() -> int:
    project, names_path, work = map(Path, sys.argv[1:4])
    names = json.loads(names_path.read_text())
    write_subset_model(project, names, work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

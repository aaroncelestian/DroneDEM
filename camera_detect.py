#!/usr/bin/env python3
"""Read camera make, model, focal length and sensor size from drone photos."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from photo_files import find_photos

# DJI writes the sensor model, not the aircraft name.
KNOWN_CAMERAS = {
    "FC8482": {
        "name": "DJI Mini 4 Pro",
        "sensor_width_mm": 9.7,
        "sensor_height_mm": 7.3,
        "focal_length_mm": 6.72,
        "preset": "DJI Mini 4 Pro",
    },
}

SKIP_FOLDERS = {"flight_analysis", "products", "results", "metadata", "outputs"}


def _as_float(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (tuple, list)) and value:
        value = value[0]
    text = str(value).strip()
    if "/" in text:
        num, den = text.split("/", 1)
        try:
            return float(num) / float(den) if float(den) else None
        except ValueError:
            return None
    try:
        return float(text)
    except ValueError:
        return None


def candidate_photos(folder) -> list[Path]:
    """Original survey photos, skipping later mosaics and product folders."""
    photos = []
    for path in find_photos(folder):
        if any(part in SKIP_FOLDERS for part in path.parts):
            continue
        photos.append(path)
    originals = [path for path in photos if path.name.upper().startswith("DJI_")]
    photos = originals or photos
    photos.sort(key=lambda path: (0 if path.suffix.lower() != ".jpg" else 1, path.name))
    return photos


def detect_from_photo(path) -> dict:
    """Return camera fields from one photo."""
    from dng_metadata_extractor import DroneMetadataExtractor

    path = Path(path)
    extractor = DroneMetadataExtractor(path.parent, "unused.csv")
    metadata = extractor.process_single_image(path) or {}
    model = str(metadata.get("camera_model") or "").strip()
    make = str(metadata.get("camera_make") or "").strip()
    known = KNOWN_CAMERAS.get(model, {})
    focal = _as_float(metadata.get("focal_length_mm")) or known.get("focal_length_mm")
    focal_35 = _as_float(metadata.get("focal_length_35mm"))
    width = metadata.get("image_width")
    height = metadata.get("image_height")
    sensor_width = known.get("sensor_width_mm")
    sensor_height = known.get("sensor_height_mm")
    if sensor_width is None and focal and focal_35:
        sensor_width = 36.0 * focal / focal_35
        if width and height:
            sensor_height = sensor_width * float(height) / float(width)
    return {
        "path": str(path),
        "make": make,
        "model": model,
        "name": known.get("name") or " ".join(part for part in (make, model) if part) or "Unknown camera",
        "preset": known.get("preset"),
        "focal_length_mm": focal,
        "sensor_width_mm": sensor_width,
        "sensor_height_mm": sensor_height,
        "image_width": width,
        "image_height": height,
    }


def detect_from_folder(folder) -> dict | None:
    photos = candidate_photos(folder)
    for path in photos[:8]:
        try:
            detected = detect_from_photo(path)
        except Exception:
            continue
        if detected.get("model") or detected.get("focal_length_mm"):
            return detected
    return None


def detect_from_csv(csv_path) -> dict | None:
    """Prefer a photo listed in the metadata table, then the table itself."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return None
    table = pd.read_csv(csv_path)
    if "filepath" in table.columns:
        for value in table["filepath"].dropna().astype(str):
            path = Path(value)
            if path.is_file():
                try:
                    return detect_from_photo(path)
                except Exception:
                    break
    if table.empty:
        return None
    row = table.iloc[0]
    model = str(row["camera_model"]).strip() if "camera_model" in table.columns and pd.notna(row.get("camera_model")) else ""
    make = str(row["camera_make"]).strip() if "camera_make" in table.columns and pd.notna(row.get("camera_make")) else ""
    known = KNOWN_CAMERAS.get(model, {})
    return {
        "path": str(csv_path),
        "make": make,
        "model": model,
        "name": known.get("name") or " ".join(part for part in (make, model) if part) or "Unknown camera",
        "preset": known.get("preset"),
        "focal_length_mm": _as_float(row.get("focal_length_mm")) or known.get("focal_length_mm"),
        "sensor_width_mm": known.get("sensor_width_mm") or _as_float(row.get("sensor_width_mm")),
        "sensor_height_mm": known.get("sensor_height_mm") or _as_float(row.get("sensor_height_mm")),
        "image_width": row.get("image_width"),
        "image_height": row.get("image_height"),
    }

#!/usr/bin/env python3
"""Find drone photos and give each one a unique name."""

from __future__ import annotations

from pathlib import Path

PHOTO_SUFFIXES = {
    ".dng", ".jpg", ".jpeg", ".tif", ".tiff",
    ".cr2", ".cr3", ".nef", ".arw", ".orf", ".rw2", ".raf",
}
RAW_SUFFIXES = PHOTO_SUFFIXES - {".jpg", ".jpeg", ".tif", ".tiff"}


def find_photos(folder) -> list[Path]:
    """Return photo files in a folder and its subfolders, skipping hidden paths."""
    folder = Path(folder)
    photos = []
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        if any(part.startswith(".") or part == "__MACOSX" for part in path.parts):
            continue
        if path.suffix.lower() in PHOTO_SUFFIXES:
            photos.append(path)
    return sorted(photos)


def unique_names(paths, suffix=".JPG") -> list[str]:
    """Stable unique output names, even when two folders share a filename."""
    used = set()
    names = []
    for path in map(Path, paths):
        name = path.stem + suffix
        if name in used:
            name = f"{path.parent.name}_{path.stem}{suffix}"
        number = 2
        stem = Path(name).stem
        while name in used:
            name = f"{stem}_{number}{suffix}"
            number += 1
        used.add(name)
        names.append(name)
    return names

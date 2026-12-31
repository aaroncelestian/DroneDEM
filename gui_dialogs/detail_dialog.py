#!/usr/bin/env python3
"""Let the user highlight map areas for a higher-resolution reconstruction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from PySide6.QtCore import Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QMessageBox, QPushButton, QSpinBox,
                               QVBoxLayout)

import reconstruction_runner as runner
from detail_rebuild import load_regions, normalize_region, save_regions, write_region_overview
from gui_dialogs.transect_dialog import _hillshade
from gui_support import BUTTON_SPACING, ZoomPanView, make_primary


def _ortho_image(path, max_width=1200):
    with rasterio.open(path) as src:
        factor = max(1, round(src.width / max_width))
        shape = (max(1, src.height // factor), max(1, src.width // factor))
        rgb = np.transpose(src.read([1, 2, 3], out_shape=(3, *shape)), (1, 2, 0))
        mask = src.dataset_mask(out_shape=shape)
        bounds = src.bounds
    rgb = np.ascontiguousarray(np.where(mask[..., None] > 0, rgb, 255).astype(np.uint8))
    return rgb, (bounds.left, bounds.right, bounds.bottom, bounds.top)


class RegionMap(ZoomPanView):
    """Survey map that reports map coordinates for each click."""

    map_clicked = Signal(float, float)

    def __init__(self):
        super().__init__(clickable=True, placeholder="Open a finished run to highlight areas.")
        self.setMinimumSize(640, 480)
        self.base = None
        self.extent = None
        self.regions = []
        self.pending = None
        self.clicked.connect(self._on_image_click)

    def load_run(self, run):
        run = Path(run)
        ortho = run / "results" / "orthomosaic.tif"
        dsm = run / "results" / "dsm_filled.tif"
        if ortho.exists():
            image, extent = _ortho_image(ortho)
        elif dsm.exists():
            image, extent = _hillshade(dsm)
        else:
            self.show_message("Build the DEM before highlighting areas.")
            return
        height, width = image.shape[:2]
        qimage = QImage(image.data, width, height, width * 3, QImage.Format_RGB888).copy()
        self.base = QPixmap.fromImage(qimage)
        self.extent = extent
        self.redraw(fit=True)

    def set_regions(self, regions, pending=None):
        self.regions = list(regions)
        self.pending = pending
        self.redraw()

    def redraw(self, fit=False):
        if self.base is None:
            return
        pixmap = QPixmap(self.base)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#f1c40f"), 3))
        for region in self.regions:
            x0, y0 = self._to_pixel((region["west"], region["north"]), pixmap)
            x1, y1 = self._to_pixel((region["east"], region["south"]), pixmap)
            painter.drawRect(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
            painter.drawText(min(x0, x1) + 6, min(y0, y1) + 16, region["name"])
        if self.pending is not None:
            painter.setBrush(QColor("#f1c40f"))
            point = self._to_pixel(self.pending, pixmap)
            painter.drawEllipse(point[0] - 5, point[1] - 5, 10, 10)
        painter.end()
        self.set_pixmap(pixmap, fit=fit)

    def _to_pixel(self, xy, pixmap):
        left, right, bottom, top = self.extent
        x = (xy[0] - left) / (right - left) * pixmap.width()
        y = (top - xy[1]) / (top - bottom) * pixmap.height()
        return int(x), int(y)

    def _to_map(self, x, y):
        size = self.image_size()
        left, right, bottom, top = self.extent
        easting = left + x / size[0] * (right - left)
        northing = top - y / size[1] * (top - bottom)
        return easting, northing

    def _on_image_click(self, x, y):
        if self.extent is None or self.image_size() is None:
            return
        self.map_clicked.emit(*self._to_map(x, y))


class DetailDialog(QDialog):
    """Collect highlighted rectangles, then save or rebuild them."""

    def __init__(self, run, parent=None):
        super().__init__(parent)
        self.run = Path(run)
        self.regions = []
        self.pending = None
        self.rebuild = False
        self.setWindowTitle("High-resolution areas")
        self.resize(1100, 760)
        layout = QVBoxLayout(self)
        self.hint = QLabel(
            "Click one corner of an area, then click the opposite corner. "
            "Scroll to zoom and drag to pan.")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)

        row = QHBoxLayout()
        row.addWidget(QLabel("Point cloud:"))
        self.quality = QComboBox()
        for key, info in runner.QUALITY_INFO.items():
            self.quality.addItem(info["label"], key)
        self.quality.setCurrentIndex(self.quality.findData("ultra"))
        self.quality.currentIndexChanged.connect(self.apply_quality)
        row.addWidget(self.quality)
        row.addWidget(QLabel("DEM:"))
        self.dem_spin = QSpinBox()
        self.dem_spin.setRange(2, 200)
        self.dem_spin.setSuffix(" cm")
        row.addWidget(self.dem_spin)
        row.addWidget(QLabel("Ortho:"))
        self.ortho_spin = QSpinBox()
        self.ortho_spin.setRange(2, 200)
        self.ortho_spin.setSuffix(" cm")
        row.addWidget(self.ortho_spin)
        row.addWidget(QLabel("Name:"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("R1")
        row.addWidget(self.name_edit)
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self.remove_selected)
        layout.addLayout(row)

        body = QHBoxLayout()
        self.canvas = RegionMap()
        self.canvas.map_clicked.connect(self.on_click)
        body.addWidget(self.canvas, 1)
        self.list = QListWidget()
        self.list.setMinimumWidth(220)
        side = QVBoxLayout()
        side.setSpacing(BUTTON_SPACING)
        side.addWidget(self.list, 1)
        side.addWidget(remove)
        body.addLayout(side)
        layout.addLayout(body, 1)

        buttons = QHBoxLayout()
        buttons.setSpacing(BUTTON_SPACING)
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        save = QPushButton("Save areas")
        save.clicked.connect(self.save_only)
        rebuild = make_primary(QPushButton("Rebuild highlighted areas"))
        rebuild.clicked.connect(self.save_and_rebuild)
        rebuild.setDefault(True)
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        buttons.addWidget(rebuild)
        layout.addLayout(buttons)
        self.load_saved()
        self.canvas.load_run(self.run)
        self.canvas.set_regions(self.regions, self.pending)

    def apply_quality(self):
        suggested = runner.suggested_resolution(self.quality.currentData())
        self.dem_spin.setValue(suggested["dem_cm"])
        self.ortho_spin.setValue(suggested["ortho_cm"])

    def load_saved(self):
        saved = load_regions(self.run)
        self.regions = saved.get("regions", [])
        index = self.quality.findData(saved.get("quality", "ultra"))
        if index >= 0:
            self.quality.setCurrentIndex(index)
        if saved.get("dem_cm"):
            self.dem_spin.setValue(int(saved["dem_cm"]))
        if saved.get("ortho_cm"):
            self.ortho_spin.setValue(int(saved["ortho_cm"]))
        self.refresh_list()

    def refresh_list(self):
        self.list.clear()
        for region in self.regions:
            self.list.addItem(
                f"{region['name']}: {region['east'] - region['west']:.0f} × "
                f"{region['north'] - region['south']:.0f} m")
        self.canvas.set_regions(self.regions, self.pending)
        if not self.name_edit.text().strip():
            self.name_edit.setPlaceholderText(f"R{len(self.regions) + 1}")

    def on_click(self, easting, northing):
        if self.pending is None:
            self.pending = [easting, northing]
            self.hint.setText("Click the opposite corner of the area.")
            self.canvas.set_regions(self.regions, self.pending)
            return
        name = self.name_edit.text().strip() or f"R{len(self.regions) + 1}"
        try:
            region = normalize_region({
                "name": name,
                "west": self.pending[0], "south": self.pending[1],
                "east": easting, "north": northing,
            })
        except ValueError as error:
            QMessageBox.warning(self, "High-resolution areas", str(error))
            self.pending = None
            self.canvas.set_regions(self.regions, self.pending)
            return
        self.regions.append(region)
        self.pending = None
        self.name_edit.clear()
        self.hint.setText("Click the first corner of the next area, or rebuild these areas.")
        self.refresh_list()

    def remove_selected(self):
        row = self.list.currentRow()
        if row < 0:
            return
        del self.regions[row]
        self.refresh_list()

    def current_data(self):
        return {
            "quality": self.quality.currentData(),
            "dem_cm": self.dem_spin.value(),
            "ortho_cm": self.ortho_spin.value(),
            "regions": self.regions,
        }

    def save_only(self):
        if not self._save():
            return
        self.rebuild = False
        self.accept()

    def save_and_rebuild(self):
        if not self._save():
            return
        self.rebuild = True
        self.accept()

    def _save(self):
        if not self.regions:
            QMessageBox.warning(self, "High-resolution areas",
                                "Click two corners on the map to highlight an area.")
            return False
        save_regions(self.run, self.current_data())
        write_region_overview(self.run, self.regions)
        return True

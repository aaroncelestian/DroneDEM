#!/usr/bin/env python3
"""Import USGS lidar for comparison with a finished drone survey."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QVBoxLayout)

from gui_support import match_fields, BUTTON_SPACING, make_primary
from import_lidar import import_lidar, lidar_info


class LidarWorker(QThread):
    """Imports or downloads lidar off the GUI thread."""

    log_message = Signal(str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, run, source=None, download=False):
        super().__init__()
        self.folder = Path(run)
        self.source = Path(source) if source else None
        self.download = download

    def run(self):
        try:
            result = import_lidar(
                self.folder, source=self.source, download=self.download,
                log=self.log_message.emit)
            self.finished_ok.emit(result)
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)


class LidarDialog(QDialog):
    """Choose a lidar DEM, or download USGS 3DEP, then compare it with the drone map."""

    def __init__(self, run, parent=None):
        super().__init__(parent)
        self.run = Path(run)
        self.worker = None
        self.result = None
        self.setWindowTitle("Import lidar")
        self.resize(560, 280)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Import a USGS lidar DEM to compare with this drone survey. "
            "The comparison maps and check numbers are updated. "
            "The drone DEM itself is not rebuilt.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.current = QLabel(self._current_text())
        self.current.setWordWrap(True)
        layout.addWidget(self.current)

        row = QHBoxLayout()
        row.addWidget(QLabel("Lidar DEM:"))
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("GeoTIFF, or a folder of USGS tiles")
        row.addWidget(self.path_edit, 1)
        file_btn = QPushButton("File")
        file_btn.clicked.connect(self.browse_file)
        folder_btn = QPushButton("Folder")
        folder_btn.clicked.connect(self.browse_folder)
        row.addWidget(file_btn)
        row.addWidget(folder_btn)
        match_fields(self.path_edit, file_btn, folder_btn)
        layout.addLayout(row)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        buttons = QHBoxLayout()
        buttons.setSpacing(BUTTON_SPACING)
        self.download_btn = QPushButton("Download USGS 3DEP")
        self.download_btn.setToolTip("Download the current USGS 3DEP elevation for this survey.")
        self.download_btn.clicked.connect(self.start_download)
        self.import_btn = make_primary(QPushButton("Import"))
        self.import_btn.clicked.connect(self.start_import)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        buttons.addWidget(self.download_btn)
        buttons.addStretch()
        buttons.addWidget(close_btn)
        buttons.addWidget(self.import_btn)
        layout.addLayout(buttons)

    def _current_text(self):
        info = lidar_info(self.run)
        if not info.get("path"):
            return "No lidar is stored for this run yet."
        return (f"Current lidar: {info['cell_m']} m cells, "
                f"{info['elevation_min_m']} to {info['elevation_max_m']} m, "
                f"{info['crs']}")

    def browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select a lidar DEM", self.path_edit.text(),
            "Elevation maps (*.tif *.tiff *.img);;All files (*)")
        if path:
            self.path_edit.setText(path)

    def browse_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Select a folder of lidar tiles")
        if path:
            self.path_edit.setText(path)

    def start_import(self):
        path = self.path_edit.text().strip()
        if not path:
            QMessageBox.warning(self, "Import lidar", "Choose a lidar GeoTIFF or a folder of tiles.")
            return
        self._start(source=path, download=False)

    def start_download(self):
        self._start(source=None, download=True)

    def _start(self, source, download):
        self.import_btn.setEnabled(False)
        self.download_btn.setEnabled(False)
        self.status.setText("Downloading USGS 3DEP..." if download else "Importing lidar...")
        self.worker = LidarWorker(self.run, source=source, download=download)
        self.worker.log_message.connect(self.status.setText)
        self.worker.finished_ok.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def on_done(self, result):
        self.result = result
        self.current.setText(self._current_text())
        self.import_btn.setEnabled(True)
        self.download_btn.setEnabled(True)
        check = (result.get("check") or {}).get("against_usgs") or {}
        if check:
            self.status.setText(
                f"Lidar imported. Drone minus lidar: median {check['median_m']} m, "
                f"spread {check['spread_m']} m.")
        else:
            self.status.setText("Lidar imported. Comparison maps are ready.")
        self.accept()

    def on_failed(self, message):
        self.import_btn.setEnabled(True)
        self.download_btn.setEnabled(True)
        self.status.setText(message.splitlines()[0])
        QMessageBox.critical(self, "Import lidar failed", message)

    def reject(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "Import lidar", "Wait for the import to finish.")
            return
        super().reject()

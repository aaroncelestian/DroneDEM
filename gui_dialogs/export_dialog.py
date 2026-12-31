#!/usr/bin/env python3
"""Choose maps and write them out of a finished run."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QVBoxLayout)

from gui_support import match_fields, BUTTON_SPACING, make_primary
from map_export import GIS, PICTURE, PREVIEW, catalog, export_maps


class ExportWorker(QThread):
    """Copies or renders the chosen maps off the GUI thread."""

    log_message = Signal(str)
    finished_ok = Signal(list)
    failed = Signal(str)

    def __init__(self, run, destination, keys, kinds):
        super().__init__()
        self.folder = Path(run)
        self.destination = Path(destination)
        self.keys = list(keys)
        self.kinds = list(kinds)

    def run(self):
        try:
            written = export_maps(
                self.folder, self.destination, keys=self.keys, kinds=self.kinds,
                log=self.log_message.emit)
            self.finished_ok.emit([str(path) for path in written])
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)


class ExportDialog(QDialog):
    """Pick maps, picture kinds and a folder, then export."""

    def __init__(self, run, parent=None, current_label=None):
        super().__init__(parent)
        self.run = Path(run)
        self.worker = None
        self.written = []
        self.setWindowTitle("Export maps")
        self.resize(560, 620)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Write maps from this run to a folder you choose. Preview pictures are the "
            "maps shown in this tab. Full-resolution pictures come from the GeoTIFF. "
            "GIS files keep the map coordinates. A full-resolution ortho picture "
            "can be large.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.list = QListWidget()
        self.items = catalog(self.run)
        current_row = 0
        for index, item in enumerate(self.items):
            row = QListWidgetItem(item["label"])
            row.setFlags(row.flags() | Qt.ItemIsUserCheckable)
            row.setCheckState(Qt.Checked)
            row.setData(Qt.UserRole, item["key"])
            self.list.addItem(row)
            if current_label and item["label"] == current_label:
                current_row = index
        if self.items:
            self.list.setCurrentRow(current_row)
        layout.addWidget(self.list, 1)

        pick = QHBoxLayout()
        pick.setSpacing(BUTTON_SPACING)
        all_btn = QPushButton("Select all")
        all_btn.clicked.connect(lambda: self._set_all(True))
        none_btn = QPushButton("Select none")
        none_btn.clicked.connect(lambda: self._set_all(False))
        current_btn = QPushButton("This map only")
        current_btn.clicked.connect(self._this_map_only)
        pick.addWidget(all_btn)
        pick.addWidget(none_btn)
        pick.addWidget(current_btn)
        pick.addStretch()
        layout.addLayout(pick)

        self.preview_box = QCheckBox("Preview pictures")
        self.preview_box.setChecked(True)
        self.preview_box.setToolTip("The maps shown in the Maps tab.")
        self.picture_box = QCheckBox("Full-resolution pictures")
        self.picture_box.setChecked(True)
        self.picture_box.setToolTip("A PNG at the GeoTIFF pixel size, for viewing.")
        self.gis_box = QCheckBox("GIS files")
        self.gis_box.setChecked(True)
        self.gis_box.setToolTip("GeoTIFF, PDF, GeoJSON or CSV files with map coordinates.")
        layout.addWidget(self.preview_box)
        layout.addWidget(self.picture_box)
        layout.addWidget(self.gis_box)

        dest = QHBoxLayout()
        dest.addWidget(QLabel("Save to:"))
        self.dest_edit = QLineEdit()
        default = Path.home() / "Desktop" / f"{self.run.name}_maps"
        self.dest_edit.setText(str(default))
        dest.addWidget(self.dest_edit, 1)
        browse = QPushButton("Browse")
        browse.clicked.connect(self.browse)
        dest.addWidget(browse)
        match_fields(self.dest_edit, browse)
        layout.addLayout(dest)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        buttons = QHBoxLayout()
        buttons.setSpacing(BUTTON_SPACING)
        buttons.addStretch()
        self.export_btn = make_primary(QPushButton("Export"))
        self.export_btn.clicked.connect(self.start_export)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        buttons.addWidget(close_btn)
        buttons.addWidget(self.export_btn)
        layout.addLayout(buttons)

        if not self.items:
            self.export_btn.setEnabled(False)
            self.status.setText("No maps are ready to export from this run.")

    def _set_all(self, checked):
        state = Qt.Checked if checked else Qt.Unchecked
        for row in range(self.list.count()):
            self.list.item(row).setCheckState(state)

    def _this_map_only(self):
        current = self.list.currentRow()
        for row in range(self.list.count()):
            self.list.item(row).setCheckState(Qt.Checked if row == current else Qt.Unchecked)

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, "Export maps to", self.dest_edit.text())
        if path:
            self.dest_edit.setText(path)

    def selected_keys(self):
        keys = []
        for row in range(self.list.count()):
            item = self.list.item(row)
            if item.checkState() == Qt.Checked:
                keys.append(item.data(Qt.UserRole))
        return keys

    def selected_kinds(self):
        kinds = []
        if self.preview_box.isChecked():
            kinds.append(PREVIEW)
        if self.picture_box.isChecked():
            kinds.append(PICTURE)
        if self.gis_box.isChecked():
            kinds.append(GIS)
        return kinds

    def start_export(self):
        keys = self.selected_keys()
        kinds = self.selected_kinds()
        destination = Path(self.dest_edit.text().strip()).expanduser()
        if not keys:
            QMessageBox.warning(self, "Export maps", "Choose at least one map.")
            return
        if not kinds:
            QMessageBox.warning(self, "Export maps", "Choose preview pictures, full-resolution pictures, or GIS files.")
            return
        if not str(destination):
            QMessageBox.warning(self, "Export maps", "Choose a folder to save the maps.")
            return
        self.export_btn.setEnabled(False)
        self.status.setText(f"Exporting to {destination}...")
        self.worker = ExportWorker(self.run, destination, keys, kinds)
        self.worker.log_message.connect(self.status.setText)
        self.worker.finished_ok.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def on_done(self, written):
        self.written = written
        self.export_btn.setEnabled(True)
        self.status.setText(f"Wrote {len(written)} files to {self.dest_edit.text().strip()}")
        QMessageBox.information(
            self, "Export maps",
            f"Wrote {len(written)} files to:\n{self.dest_edit.text().strip()}")
        self.accept()

    def on_failed(self, message):
        self.export_btn.setEnabled(True)
        self.status.setText(message.splitlines()[0])
        QMessageBox.critical(self, "Export maps failed", message)

    def reject(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "Export maps", "Wait for the export to finish.")
            return
        super().reject()

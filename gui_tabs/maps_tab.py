#!/usr/bin/env python3
"""Maps Tab - view reconstruction results and make terrain products."""

import csv
import json
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QMessageBox, QPushButton, QSpinBox, QSplitter,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QTextEdit,
                               QVBoxLayout, QWidget)

sys.path.append(str(Path(__file__).parent.parent))
import reconstruction_runner as runner
from channel_relief import build_relief
from gui_support import ZoomPanView, existing_run, run_slug


CHECKLIST = (
    "No project or run is loaded. Work through the tabs in this order:\n"
    "1. Project — create or open a project and choose the photo folder\n"
    "2. Photos — extract GPS and camera metadata\n"
    "3. Flight — check coverage\n"
    "4. Build — make the DEM and orthomosaic\n"
    "5. Maps — review the results"
)


class ReliefWorker(QThread):
    """Builds slope-removed relief maps from a finished DEM."""

    log_message = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, run, bare=False, scale=60.0):
        super().__init__()
        self.run = Path(run)
        self.bare = bare
        self.scale = scale

    def run(self):
        try:
            out = build_relief(self.run, scale=self.scale, bare=self.bare, log=self.log_message.emit)
            self.finished_ok.emit(str(out))
        except Exception as error:
            self.failed.emit(str(error))


def _flatten(value, prefix=""):
    rows = []
    if isinstance(value, dict):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(_flatten(item, name))
    elif isinstance(value, list):
        if value and all(not isinstance(item, (dict, list)) for item in value):
            rows.append((prefix, ", ".join(str(item) for item in value)))
        else:
            for index, item in enumerate(value):
                rows.extend(_flatten(item, f"{prefix}[{index}]"))
    else:
        rows.append((prefix, "" if value is None else str(value)))
    return rows


def load_table(path):
    """Return headers and rows for a CSV, JSON or log file."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            rows = list(reader)
        if not rows:
            return [], []
        return rows[0], rows[1:]
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if path.name == "steps.json" and isinstance(data, dict):
            rows = [[name, str(info.get("minutes", ""))] for name, info in data.items()]
            return ["Step", "Minutes"], rows
        if path.name == "cameras_in.json" and isinstance(data, dict):
            photos = data.get("photos") or []
            if photos and isinstance(photos[0], dict):
                headers = list(photos[0].keys())
                rows = [[str(photo.get(key, "")) for key in headers] for photo in photos]
                return headers, rows
        pairs = _flatten(data)
        return ["Field", "Value"], [[key, value] for key, value in pairs]
    text = path.read_text(encoding="utf-8", errors="replace")
    return None, text


class MapsTab(QWidget):
    """Browse maps from a finished run and make relief products."""

    log_message = Signal(str)
    progress_updated = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.worker = None
        self.items = []
        self.watching = False
        self._shown = None
        self._shown_mtime = None
        self.init_ui()
        self.watch_timer = QTimer(self)
        self.watch_timer.setInterval(2000)
        self.watch_timer.timeout.connect(self.refresh_live)

    def init_ui(self):
        layout = QVBoxLayout(self)
        header = QLabel("Maps")
        header.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(header)
        description = QLabel(
            "Review the maps from a finished run. Relief maps remove the broad slope so "
            "small landforms stand out. Use the bare-ground relief for terrain shape. "
            "Scroll to zoom and drag to pan. Tables stay usable while a build is running.")
        description.setWordWrap(True)
        layout.addWidget(description)

        row = QHBoxLayout()
        row.addWidget(QLabel("Run folder:"))
        self.run_edit = QLineEdit()
        self.run_edit.editingFinished.connect(self.reload_maps)
        row.addWidget(self.run_edit, 1)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self.browse_run)
        row.addWidget(browse)
        layout.addLayout(row)

        controls = QHBoxLayout()
        self.relief_btn = QPushButton("Make surface relief maps")
        self.relief_btn.clicked.connect(lambda: self.make_relief(False))
        self.bare_btn = QPushButton("Make bare-ground relief maps")
        self.bare_btn.clicked.connect(lambda: self.make_relief(True))
        self.profile_btn = QPushButton("Add elevation profiles")
        self.profile_btn.clicked.connect(self.add_profiles)
        self.pit_btn = QPushButton("Place pits")
        self.pit_btn.clicked.connect(self.add_pits)
        self.open_btn = QPushButton("Open run folder")
        self.open_btn.clicked.connect(self.open_run)
        for button in (self.relief_btn, self.bare_btn, self.profile_btn, self.pit_btn, self.open_btn):
            button.setMinimumHeight(36)
            controls.addWidget(button)
        controls.addStretch()
        layout.addLayout(controls)

        scale_row = QHBoxLayout()
        scale_row.addWidget(QLabel("Relief scale:"))
        self.relief_scale = QSpinBox()
        self.relief_scale.setRange(10, 500)
        self.relief_scale.setValue(60)
        self.relief_scale.setSuffix(" m")
        self.relief_scale.setToolTip("Distance used to remove the broad slope from the relief maps.")
        scale_row.addWidget(self.relief_scale)
        scale_row.addStretch()
        layout.addLayout(scale_row)

        self.status_label = QLabel(CHECKLIST)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        splitter = QSplitter(Qt.Horizontal)
        self.map_list = QListWidget()
        self.map_list.currentRowChanged.connect(self.show_item)
        splitter.addWidget(self.map_list)
        self.stack = QStackedWidget()
        self.preview = ZoomPanView(placeholder="Maps appear here")
        self.table = QTableWidget()
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.stack.addWidget(self.preview)
        self.stack.addWidget(self.table)
        self.stack.addWidget(self.log_view)
        splitter.addWidget(self.stack)
        splitter.setSizes([240, 700])
        layout.addWidget(splitter, 1)

    def run_folder(self):
        return Path(self.run_edit.text().strip()).expanduser()

    def browse_run(self):
        path = QFileDialog.getExistingDirectory(self, "Select a reconstruction run")
        if path:
            self.run_edit.setText(path)
            self.reload_maps()

    def clear_maps(self):
        self.stop_watch()
        self.run_edit.clear()
        self.reload_maps()

    def project_run(self):
        """Find the finished run that belongs to the open project."""
        if not (self.main_window and hasattr(self.main_window, "project_tab")):
            return None
        tab = self.main_window.project_tab
        config = tab.get_project_config()
        project_path = tab.get_current_project_path()
        candidates = []
        saved = config.get("run_folder")
        if saved:
            candidates.append(Path(saved).expanduser())
        if project_path and self.main_window.settings:
            remembered = self.main_window.settings.value(f"last_run/{project_path}")
            if remembered:
                candidates.append(Path(str(remembered)).expanduser())
        name = config.get("name")
        named = existing_run(runner.RUNS_DIR, name)
        if named:
            candidates.append(named)
        if project_path:
            candidates.append(Path(project_path))
            candidates.append(runner.RUNS_DIR / run_slug(Path(project_path).name))
        for folder in candidates:
            if folder.is_dir() and (runner.product_maps(folder) or runner.product_tables(folder)):
                return folder
        return None

    def remember_run(self, folder):
        if not (self.main_window and hasattr(self.main_window, "project_tab")):
            return
        project_path = self.main_window.project_tab.get_current_project_path()
        if not project_path:
            return
        self.main_window.settings.setValue(f"last_run/{project_path}", str(folder))
        self.main_window.project_tab.set_run_folder(folder)

    def load_project_settings(self):
        found = self.project_run()
        if found:
            self.run_edit.setText(str(found))
            self.reload_maps()
        else:
            self.clear_maps()

    def show_run(self, project):
        self.stop_watch()
        self.run_edit.setText(str(project))
        self.reload_maps()
        if self.main_window and hasattr(self.main_window, "tab_widget"):
            self.main_window.tab_widget.setCurrentWidget(self)

    def watch_run(self, project):
        """Follow a run while it is still building, without leaving the current tab."""
        self.watching = True
        self.run_edit.setText(str(project))
        self.reload_maps(keep_view=True)
        self.watch_timer.start()

    def refresh_live(self, project=None):
        if project:
            self.run_edit.setText(str(project))
        if self.watching or (project and Path(project) == self.run_folder()):
            self.reload_maps(keep_view=True)

    def stop_watch(self):
        self.watching = False
        self.watch_timer.stop()

    def reload_maps(self, keep_view=False):
        folder = self.run_folder()
        previous = None
        if keep_view and 0 <= self.map_list.currentRow() < len(self.items):
            previous = self.items[self.map_list.currentRow()][1]
        self.map_list.blockSignals(True)
        self.map_list.clear()
        maps = runner.product_maps(folder) if folder.is_dir() else []
        tables = runner.product_tables(folder) if folder.is_dir() else []
        self.items = [("map", label, path) for label, path in maps]
        self.items.extend(("table", label, path) for label, path in tables)
        for kind, label, _ in self.items:
            prefix = "Map" if kind == "map" else "Table"
            self.map_list.addItem(f"{prefix}: {label}")
        self.map_list.blockSignals(False)
        ready = bool(self.items)
        self.relief_btn.setEnabled((folder / "results" / "dsm_filled.tif").exists())
        self.bare_btn.setEnabled((folder / "results" / "dtm_filled.tif").exists())
        surface_ready = ((folder / "results" / "dsm_filled.tif").exists()
                         or (folder / "results" / "dtm_filled.tif").exists())
        self.profile_btn.setEnabled(surface_ready)
        self.pit_btn.setEnabled(surface_ready)
        self.open_btn.setEnabled(folder.is_dir())
        if ready:
            extra = " Build is still running; new files appear here as they are written." if self.watching else ""
            self.status_label.setText(
                f"{len(maps)} maps and {len(tables)} tables in {folder}.{extra}")
            row = 0
            if previous:
                for index, (_, label, _) in enumerate(self.items):
                    if label == previous:
                        row = index
                        break
            self.map_list.setCurrentRow(row)
            self.show_item(row, keep_view=keep_view)
            if maps:
                self.remember_run(folder)
        elif folder.is_dir():
            self.preview.show_message("No maps yet. Build the DEM, or open a finished run.")
            self.stack.setCurrentWidget(self.preview)
            if self.watching:
                self.status_label.setText(
                    f"Build in progress in {folder}. Maps and tables appear here as they are written.")
            else:
                self.status_label.setText(f"No preview maps in {folder}")
        else:
            self.preview.show_message("Maps appear here")
            self.stack.setCurrentWidget(self.preview)
            self.status_label.setText(CHECKLIST)

    def show_item(self, row, keep_view=False):
        if row < 0 or row >= len(self.items):
            return
        kind, _, path = self.items[row]
        mtime = path.stat().st_mtime if path.exists() else None
        same = keep_view and self._shown == path and self._shown_mtime == mtime
        if same:
            return
        previous_path = self._shown
        self._shown = path
        self._shown_mtime = mtime
        if kind == "map":
            pixmap = QPixmap(str(path))
            if pixmap.isNull():
                self.preview.show_message(f"Could not open {path.name}")
            else:
                fit = (not keep_view) or previous_path != path or self.preview.image_size() is None
                self.preview.set_pixmap(pixmap, fit=fit)
            self.stack.setCurrentWidget(self.preview)
            return
        headers, content = load_table(path)
        if headers is None:
            self.log_view.setPlainText(content)
            scrollbar = self.log_view.verticalScrollBar()
            if not keep_view:
                scrollbar.setValue(scrollbar.maximum())
            self.stack.setCurrentWidget(self.log_view)
            return
        self.table.setSortingEnabled(False)
        self.table.clear()
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(content))
        for row_index, values in enumerate(content):
            for column, value in enumerate(values):
                self.table.setItem(row_index, column, QTableWidgetItem(str(value)))
        self.table.resizeColumnsToContents()
        self.table.setSortingEnabled(True)
        self.stack.setCurrentWidget(self.table)

    def make_relief(self, bare):
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        self.relief_btn.setEnabled(False)
        self.bare_btn.setEnabled(False)
        kind = "bare-ground" if bare else "surface"
        self.status_label.setText(f"Making {kind} relief maps...")
        self.progress_updated.emit(10, f"Making {kind} relief maps")
        self.worker = ReliefWorker(folder, bare=bare, scale=float(self.relief_scale.value()))
        self.worker.log_message.connect(self.log_message.emit)
        self.worker.finished_ok.connect(self.on_relief_done)
        self.worker.failed.connect(self.on_relief_failed)
        self.worker.start()

    def on_relief_done(self, _out):
        self.progress_updated.emit(-1, "")
        self.reload_maps()
        self.status_label.setText("Relief maps are ready.")
        self.log_message.emit("Relief maps finished")

    def on_relief_failed(self, message):
        self.progress_updated.emit(-1, "")
        self.reload_maps()
        self.status_label.setText(message.splitlines()[0])
        QMessageBox.critical(self, "Relief maps failed", message)

    def add_profiles(self):
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        from gui_dialogs.transect_dialog import TransectDialog
        dialog = TransectDialog(folder, self)
        if dialog.exec():
            self.reload_maps()
            for row, (_, label, _) in enumerate(self.items):
                if label == "Elevation profiles":
                    self.map_list.setCurrentRow(row)
                    break
            self.status_label.setText("Elevation profiles are ready.")
            self.log_message.emit("Elevation profiles finished")

    def add_pits(self):
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        from gui_dialogs.pit_dialog import PitDialog
        dialog = PitDialog(folder, self)
        if dialog.exec():
            self.reload_maps()
            for row, (_, label, _) in enumerate(self.items):
                if label == "Pit map":
                    self.map_list.setCurrentRow(row)
                    break
            self.status_label.setText("Pit map is ready.")
            self.log_message.emit("Pit map finished")

    def open_run(self):
        folder = self.run_folder()
        if folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def shutdown(self):
        self.stop_watch()
        if self.worker and self.worker.isRunning():
            self.worker.wait(60000)

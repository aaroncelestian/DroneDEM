#!/usr/bin/env python3
"""Maps Tab - view reconstruction results and make terrain products."""

import csv
import json
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox, QPushButton, QSpinBox, QSplitter,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QTextEdit,
                               QVBoxLayout, QWidget)

sys.path.append(str(Path(__file__).parent.parent))
import reconstruction_runner as runner
from channel_relief import build_relief
from gui_support import ZoomPanView, existing_run, run_slug
from topo_map import build_topo_map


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
        self.folder = Path(run)
        self.bare = bare
        self.scale = scale

    def run(self):
        try:
            out = build_relief(self.folder, scale=self.scale, bare=self.bare, log=self.log_message.emit)
            self.finished_ok.emit(str(out))
        except Exception as error:
            self.failed.emit(str(error))


class DetailWorker(QThread):
    """Rebuilds highlighted areas at a finer point-cloud quality."""

    log_message = Signal(str)
    progress_updated = Signal(int, str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, run, options):
        super().__init__()
        self.folder = Path(run)
        self.options = options
        self.should_stop = False

    def stop(self):
        self.should_stop = True

    def run(self):
        try:
            from detail_rebuild import rebuild_detail
            result = rebuild_detail(
                self.folder, self.options, log=self.log_message.emit,
                progress=self.progress_updated.emit,
                should_stop=lambda: self.should_stop)
            self.finished_ok.emit(result)
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)


class TopoWorker(QThread):
    """Draws a contour map from a finished DEM."""

    log_message = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, run, interval=None, feet=False):
        super().__init__()
        self.folder = Path(run)
        self.interval = interval
        self.feet = feet

    def run(self):
        try:
            out = build_topo_map(self.folder, self.interval, self.feet, log=self.log_message.emit)
            self.finished_ok.emit(str(out))
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)


class FlythroughWorker(QThread):
    """Renders fly-through videos of the orthomosaic and DEM."""

    log_message = Signal(str)
    progress_updated = Signal(int, str)
    finished_ok = Signal(list)
    stopped = Signal()
    failed = Signal(str)

    def __init__(self, run):
        super().__init__()
        self.folder = Path(run)
        self.should_stop = False

    def stop(self):
        self.should_stop = True

    def run(self):
        try:
            from flythrough import Stopped, build_flythrough
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)
            return
        try:
            written = build_flythrough(self.folder, log=self.log_message.emit,
                                       progress=self.progress_updated.emit,
                                       should_stop=lambda: self.should_stop)
            self.finished_ok.emit([str(path) for path in written])
        except Stopped:
            self.stopped.emit()
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)


class OrthoCleanWorker(QThread):
    """Evens out and fills gaps in the orthomosaic."""

    log_message = Signal(str)
    progress_updated = Signal(int, str)
    finished_ok = Signal(str)
    stopped = Signal()
    failed = Signal(str)

    def __init__(self, run, options):
        super().__init__()
        self.folder = Path(run)
        self.options = options
        self.should_stop = False

    def stop(self):
        self.should_stop = True

    def run(self):
        try:
            from ortho_clean import Stopped, clean_orthomosaic
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)
            return
        try:
            out = clean_orthomosaic(self.folder, **self.options, log=self.log_message.emit,
                                    progress=self.progress_updated.emit,
                                    should_stop=lambda: self.should_stop)
            self.finished_ok.emit(str(out))
        except Stopped:
            self.stopped.emit()
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)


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
            "Highlight areas that need a finer point cloud. "
            "Import lidar to compare a USGS DEM with this survey. "
            "Export maps to save preview pictures, full-resolution pictures and GIS files. "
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
        self.relief_btn = QPushButton("Relief")
        self.relief_btn.setToolTip("Make surface relief maps that remove the broad slope.")
        self.relief_btn.clicked.connect(lambda: self.make_relief(False))
        self.bare_btn = QPushButton("Bare relief")
        self.bare_btn.setToolTip("Make bare-ground relief maps for terrain shape.")
        self.bare_btn.clicked.connect(lambda: self.make_relief(True))
        self.topo_btn = QPushButton("Topo")
        self.topo_btn.setToolTip("Make a contour map of the bare ground, as a picture, PDF and GIS file.")
        self.topo_btn.clicked.connect(self.make_topo)
        self.profile_btn = QPushButton("Profiles")
        self.profile_btn.setToolTip("Add elevation profiles on the finished map.")
        self.profile_btn.clicked.connect(self.add_profiles)
        self.pit_btn = QPushButton("Feature")
        self.pit_btn.setToolTip("Place features such as pits and trenches on the map.")
        self.pit_btn.clicked.connect(self.add_pits)
        self.detail_btn = QPushButton("High-res")
        self.detail_btn.setToolTip(
            "Draw areas on the map and rebuild those patches at a finer point-cloud quality.")
        self.detail_btn.clicked.connect(self.add_detail)
        self.lidar_btn = QPushButton("Lidar")
        self.lidar_btn.setToolTip(
            "Import a USGS lidar DEM, or download 3DEP, and compare it with this survey.")
        self.lidar_btn.clicked.connect(self.import_lidar)
        self.clean_btn = QPushButton("Clean ortho")
        self.clean_btn.setToolTip(
            "Even out the brightness and colour seams between photos in the orthomosaic "
            "and fill its gaps.")
        self.clean_btn.clicked.connect(self.clean_ortho)
        self.fly_btn = QPushButton("Fly-through")
        self.fly_btn.setToolTip(
            "Make 3D fly-through videos of the orthomosaic and the DEM. "
            "The camera path and height exaggeration are chosen for you.")
        self.fly_btn.clicked.connect(self.make_flythrough)
        self.export_btn = QPushButton("Export")
        self.export_btn.setToolTip(
            "Save preview pictures, full-resolution pictures and GIS files to a folder.")
        self.export_btn.clicked.connect(self.export_maps)
        self.open_btn = QPushButton("Folder")
        self.open_btn.setToolTip("Open the current run folder.")
        self.open_btn.clicked.connect(self.open_run)
        for button in (self.relief_btn, self.bare_btn, self.topo_btn, self.profile_btn, self.pit_btn,
                       self.detail_btn, self.lidar_btn, self.clean_btn, self.fly_btn, self.export_btn, self.open_btn):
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
        scale_row.addSpacing(20)
        scale_row.addWidget(QLabel("Contour interval:"))
        self.contour_interval = QDoubleSpinBox()
        self.contour_interval.setRange(0, 500)
        self.contour_interval.setDecimals(2)
        self.contour_interval.setSpecialValueText("Auto")
        self.contour_interval.setToolTip("Height between contour lines. Auto suits the relief.")
        scale_row.addWidget(self.contour_interval)
        self.contour_unit = QComboBox()
        self.contour_unit.addItems(["metres", "feet"])
        scale_row.addWidget(self.contour_unit)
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
        self.video_page = QWidget()
        video_layout = QVBoxLayout(self.video_page)
        video_layout.setContentsMargins(0, 0, 0, 0)
        self.video_still = ZoomPanView(placeholder="Fly-through preview")
        video_layout.addWidget(self.video_still, 1)
        self.play_btn = QPushButton("Play video")
        self.play_btn.setMinimumHeight(36)
        self.play_btn.clicked.connect(self.play_video)
        video_layout.addWidget(self.play_btn, 0, Qt.AlignLeft)
        self.stack.addWidget(self.video_page)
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
        videos = runner.product_videos(folder) if folder.is_dir() else []
        self.items = [("map", label, path) for label, path in maps]
        self.items.extend(("video", label, path) for label, path in videos)
        self.items.extend(("table", label, path) for label, path in tables)
        for kind, label, _ in self.items:
            self.map_list.addItem(f"{kind.capitalize()}: {label}")
        self.map_list.blockSignals(False)
        ready = bool(self.items)
        self.relief_btn.setEnabled((folder / "results" / "dsm_filled.tif").exists())
        self.bare_btn.setEnabled((folder / "results" / "dtm_filled.tif").exists())
        surface_ready = ((folder / "results" / "dsm_filled.tif").exists()
                         or (folder / "results" / "dtm_filled.tif").exists())
        self.topo_btn.setEnabled(surface_ready)
        self.profile_btn.setEnabled(surface_ready)
        self.pit_btn.setEnabled(surface_ready)
        self.detail_btn.setEnabled(surface_ready)
        self.lidar_btn.setEnabled(surface_ready)
        flying = isinstance(self.worker, FlythroughWorker) and self.worker.isRunning()
        has_dem = any((folder / "results" / name).exists()
                      for name in ("dsm_filled.tif", "dtm_filled.tif", "dsm.tif", "dtm.tif"))
        self.fly_btn.setEnabled(not self.worker.should_stop if flying else has_dem)
        cleaning = isinstance(self.worker, OrthoCleanWorker) and self.worker.isRunning()
        self.clean_btn.setEnabled(not self.worker.should_stop if cleaning
                                  else (folder / "results" / "orthomosaic.tif").exists())
        self.export_btn.setEnabled(ready)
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
        if kind == "video":
            self.stack.setCurrentWidget(self.video_page)
            pixmap = QPixmap(str(path.with_suffix(".jpg")))
            if pixmap.isNull():
                self.video_still.show_message(path.name)
            else:
                self.video_still.set_pixmap(pixmap, fit=True)
            self.play_btn.setToolTip(f"Open {path.name} in your video player.")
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

    def busy(self):
        """Only one map is made at a time."""
        if self.worker and self.worker.isRunning():
            self.status_label.setText("Another map is still being made. Try again when it finishes.")
            return True
        return False

    def make_relief(self, bare):
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        if self.busy():
            return
        self.relief_btn.setEnabled(False)
        self.bare_btn.setEnabled(False)
        self.topo_btn.setEnabled(False)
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

    def make_topo(self):
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        if self.busy():
            return
        for button in (self.relief_btn, self.bare_btn, self.topo_btn):
            button.setEnabled(False)
        self.status_label.setText("Making the topographic map...")
        self.progress_updated.emit(10, "Making the topographic map")
        self.worker = TopoWorker(folder, self.contour_interval.value() or None,
                                 self.contour_unit.currentText() == "feet")
        self.worker.log_message.connect(self.log_message.emit)
        self.worker.finished_ok.connect(self.on_topo_done)
        self.worker.failed.connect(self.on_topo_failed)
        self.worker.start()

    def on_topo_done(self, out):
        self.progress_updated.emit(-1, "")
        self.reload_maps()
        for row, (_, label, _) in enumerate(self.items):
            if label == "Topographic map":
                self.map_list.setCurrentRow(row)
                break
        self.status_label.setText(
            f"Topographic map is ready. A PDF and contour lines for GIS are in {Path(out).parent}")
        self.log_message.emit("Topographic map finished")

    def on_topo_failed(self, message):
        self.progress_updated.emit(-1, "")
        self.reload_maps()
        self.status_label.setText(message.splitlines()[0])
        QMessageBox.critical(self, "Topographic map failed", message)

    def clean_ortho(self):
        if isinstance(self.worker, OrthoCleanWorker) and self.worker.isRunning():
            self.worker.stop()
            self.clean_btn.setEnabled(False)
            self.status_label.setText("Stopping the orthomosaic clean-up...")
            return
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        if self.busy():
            return
        from gui_dialogs.ortho_clean_dialog import OrthoCleanDialog
        from ortho_clean import Photos
        dialog = OrthoCleanDialog(self, has_photos=Photos.present(folder))
        if not dialog.exec():
            return
        self.clean_btn.setText("Stop clean-up")
        self.status_label.setText("Cleaning up the orthomosaic...")
        self.progress_updated.emit(1, "Cleaning up the orthomosaic")
        self.worker = OrthoCleanWorker(folder, dialog.options())
        self.worker.log_message.connect(self.log_message.emit)
        self.worker.progress_updated.connect(self.on_work_progress)
        self.worker.finished_ok.connect(self.on_clean_done)
        self.worker.stopped.connect(self.on_clean_stopped)
        self.worker.failed.connect(self.on_clean_failed)
        self.worker.start()

    def _end_clean(self):
        self.worker.wait()
        self.clean_btn.setText("Clean ortho")
        self.progress_updated.emit(-1, "")
        self.reload_maps()

    def on_clean_done(self, _out):
        self._end_clean()
        for row, (_, label, _) in enumerate(self.items):
            if label == "Cleaned orthomosaic":
                self.map_list.setCurrentRow(row)
                break
        self.status_label.setText(
            "Cleaned orthomosaic is ready. The full-resolution file is results/orthomosaic_clean.tif.")
        self.log_message.emit("Orthomosaic clean-up finished")

    def on_clean_stopped(self):
        self._end_clean()
        self.status_label.setText("Orthomosaic clean-up stopped.")
        self.log_message.emit("Orthomosaic clean-up stopped")

    def on_clean_failed(self, message):
        self._end_clean()
        self.status_label.setText(message.splitlines()[0])
        QMessageBox.critical(self, "Orthomosaic clean-up failed", message)

    def make_flythrough(self):
        if isinstance(self.worker, FlythroughWorker) and self.worker.isRunning():
            self.worker.stop()
            self.fly_btn.setEnabled(False)
            self.status_label.setText("Stopping the fly-through...")
            return
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        if self.busy():
            return
        self.fly_btn.setText("Stop fly-through")
        self.status_label.setText("Making fly-through videos...")
        self.progress_updated.emit(1, "Making fly-through videos")
        self.worker = FlythroughWorker(folder)
        self.worker.log_message.connect(self.log_message.emit)
        self.worker.progress_updated.connect(self.on_work_progress)
        self.worker.finished_ok.connect(self.on_flythrough_done)
        self.worker.stopped.connect(self.on_flythrough_stopped)
        self.worker.failed.connect(self.on_flythrough_failed)
        self.worker.start()

    def on_work_progress(self, percent, text):
        self.progress_updated.emit(percent, text)
        if not getattr(self.worker, "should_stop", False):
            self.status_label.setText(f"{text}... {percent}%")

    def _end_flythrough(self):
        self.worker.wait()
        self.fly_btn.setText("Fly-through")
        self.progress_updated.emit(-1, "")
        self.reload_maps()

    def on_flythrough_done(self, written):
        self._end_flythrough()
        for row, (kind, _, _) in enumerate(self.items):
            if kind == "video":
                self.map_list.setCurrentRow(row)
                break
        folder = Path(written[0]).parent if written else self.run_folder() / "products"
        self.status_label.setText(f"Fly-through videos are ready in {folder}")
        self.log_message.emit("Fly-through finished")

    def on_flythrough_stopped(self):
        self._end_flythrough()
        self.status_label.setText("Fly-through stopped.")
        self.log_message.emit("Fly-through stopped")

    def on_flythrough_failed(self, message):
        self._end_flythrough()
        self.status_label.setText(message.splitlines()[0])
        QMessageBox.critical(self, "Fly-through failed", message)

    def play_video(self):
        row = self.map_list.currentRow()
        if 0 <= row < len(self.items) and self.items[row][0] == "video":
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.items[row][2])))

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

    def add_detail(self):
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        if self.busy():
            return
        from gui_dialogs.detail_dialog import DetailDialog
        dialog = DetailDialog(folder, self)
        if not dialog.exec():
            return
        self.reload_maps()
        if not dialog.rebuild:
            self.status_label.setText("High-resolution areas are saved.")
            self.log_message.emit("High-resolution areas saved")
            return
        self.detail_btn.setEnabled(False)
        self.status_label.setText("Rebuilding the highlighted areas...")
        self.progress_updated.emit(5, "Rebuilding highlighted areas")
        self.worker = DetailWorker(folder, dialog.current_data())
        self.worker.log_message.connect(self.log_message.emit)
        self.worker.progress_updated.connect(self.progress_updated.emit)
        self.worker.finished_ok.connect(self.on_detail_done)
        self.worker.failed.connect(self.on_detail_failed)
        self.worker.start()

    def on_detail_done(self, _result):
        self.progress_updated.emit(-1, "")
        self.reload_maps()
        for row, (_, label, _) in enumerate(self.items):
            if label == "High-resolution areas":
                self.map_list.setCurrentRow(row)
                break
        self.status_label.setText("Highlighted areas are rebuilt at higher resolution.")
        self.log_message.emit("High-resolution rebuild finished")

    def on_detail_failed(self, message):
        self.progress_updated.emit(-1, "")
        self.reload_maps()
        self.status_label.setText(message.splitlines()[0])
        QMessageBox.critical(self, "High-resolution rebuild failed", message)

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

    def import_lidar(self):
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        if self.busy():
            return
        from gui_dialogs.lidar_dialog import LidarDialog
        dialog = LidarDialog(folder, self)
        if dialog.exec() and dialog.result:
            self.reload_maps()
            for row, (_, label, _) in enumerate(self.items):
                if label == "DTM minus reference terrain":
                    self.map_list.setCurrentRow(row)
                    break
            self.status_label.setText("Lidar imported. The comparison map is updated.")
            self.log_message.emit("Lidar imported")

    def export_maps(self):
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        from gui_dialogs.export_dialog import ExportDialog
        current = None
        row = self.map_list.currentRow()
        if 0 <= row < len(self.items) and self.items[row][0] == "map":
            current = self.items[row][1]
        dialog = ExportDialog(folder, self, current_label=current)
        if dialog.exec() and dialog.written:
            self.status_label.setText(
                f"Exported {len(dialog.written)} files to {dialog.dest_edit.text().strip()}")
            self.log_message.emit(f"Exported maps to {dialog.dest_edit.text().strip()}")

    def open_run(self):
        folder = self.run_folder()
        if folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def shutdown(self):
        self.stop_watch()
        if self.worker and self.worker.isRunning():
            if hasattr(self.worker, "stop"):
                self.worker.stop()
            self.worker.wait(60000)

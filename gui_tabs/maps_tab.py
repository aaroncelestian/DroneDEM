#!/usr/bin/env python3
"""Maps Tab - view reconstruction results and make terrain products."""

import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QPixmap
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QMessageBox, QPushButton, QScrollArea, QSplitter,
                               QVBoxLayout, QWidget)

sys.path.append(str(Path(__file__).parent.parent))
import reconstruction_runner as runner
from channel_relief import build_relief
from gui_support import existing_run, run_slug


class ReliefWorker(QThread):
    """Builds slope-removed relief maps from a finished DEM."""

    log_message = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, run, bare=False):
        super().__init__()
        self.run = Path(run)
        self.bare = bare

    def run(self):
        try:
            out = build_relief(self.run, bare=self.bare, log=self.log_message.emit)
            self.finished_ok.emit(str(out))
        except Exception as error:
            self.failed.emit(str(error))


class MapsTab(QWidget):
    """Browse maps from a finished run and make relief products."""

    log_message = Signal(str)
    progress_updated = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.worker = None
        self.maps = []
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        header = QLabel("Maps")
        header.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(header)
        description = QLabel(
            "Review the maps from a finished run. Relief maps remove the broad slope so "
            "small landforms stand out. Use the bare-ground relief for terrain shape.")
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
        self.open_btn = QPushButton("Open run folder")
        self.open_btn.clicked.connect(self.open_run)
        for button in (self.relief_btn, self.bare_btn, self.open_btn):
            button.setMinimumHeight(36)
            controls.addWidget(button)
        controls.addStretch()
        layout.addLayout(controls)

        self.status_label = QLabel("Choose a finished run folder.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        splitter = QSplitter(Qt.Horizontal)
        self.map_list = QListWidget()
        self.map_list.currentRowChanged.connect(self.show_map)
        splitter.addWidget(self.map_list)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.preview = QLabel("Maps appear here")
        self.preview.setAlignment(Qt.AlignCenter)
        scroll.setWidget(self.preview)
        splitter.addWidget(scroll)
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
        self.run_edit.clear()
        self.preview.clear()
        self.preview.setText("Maps appear here")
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
            if folder.is_dir() and runner.product_maps(folder):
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
        self.run_edit.setText(str(project))
        self.reload_maps()
        if self.main_window and hasattr(self.main_window, "tab_widget"):
            self.main_window.tab_widget.setCurrentWidget(self)

    def reload_maps(self):
        folder = self.run_folder()
        self.map_list.clear()
        self.maps = runner.product_maps(folder) if folder.is_dir() else []
        for label, _ in self.maps:
            self.map_list.addItem(label)
        ready = bool(self.maps)
        self.relief_btn.setEnabled((folder / "results" / "dsm_filled.tif").exists())
        self.bare_btn.setEnabled((folder / "results" / "dtm_filled.tif").exists())
        self.open_btn.setEnabled(folder.is_dir())
        if ready:
            self.status_label.setText(f"{len(self.maps)} maps in {folder}")
            self.map_list.setCurrentRow(0)
            self.remember_run(folder)
        elif folder.is_dir():
            self.preview.setText("No maps yet. Build the DEM, or open a finished run.")
            self.status_label.setText(f"No preview maps in {folder}")
        else:
            self.preview.setText("Maps appear here")
            self.status_label.setText("Choose a finished run folder.")

    def show_map(self, row):
        if row < 0 or row >= len(self.maps):
            return
        path = self.maps[row][1]
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            self.preview.setText(f"Could not open {path.name}")
            return
        self.preview.setPixmap(pixmap.scaled(1100, 850, Qt.KeepAspectRatio,
                                             Qt.SmoothTransformation))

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
        self.worker = ReliefWorker(folder, bare=bare)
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

    def open_run(self):
        folder = self.run_folder()
        if folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def shutdown(self):
        if self.worker and self.worker.isRunning():
            self.worker.wait(60000)

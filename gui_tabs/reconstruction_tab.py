#!/usr/bin/env python3
"""
Reconstruction Tab - turns the photos into a DSM, DTM and orthomosaic
"""

import json
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout,
                               QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                               QMessageBox, QProgressBar, QPushButton, QSpinBox, QTextEdit,
                               QVBoxLayout, QWidget)

sys.path.append(str(Path(__file__).parent.parent))
import reconstruction_runner as runner
from gui_support import KeepAwake, run_slug


class ReconstructionWorker(QThread):
    """Prepares the photos, runs COLMAP and OpenMVS, then checks and maps the results"""

    progress_updated = Signal(int, str)
    log_message = Signal(str)
    processing_completed = Signal(str, dict)  # project folder, check results
    processing_failed = Signal(str)

    def __init__(self, metadata_csv, selection, project, options, camera=None):
        super().__init__()
        self.metadata_csv = metadata_csv
        self.selection = selection
        self.project = Path(project)
        self.options = options
        self.camera = camera
        self.should_stop = False

    def stop(self):
        self.should_stop = True

    def run(self):
        awake = KeepAwake()
        try:
            awake.start()
            runner.engine_status()  # fail before spending time on the photos
            survey = runner.load_metadata(self.metadata_csv)
            photos = runner.select_photos(survey, self.selection)
            self.log_message.emit(f"Selected {len(photos)} photos from {self.metadata_csv}")
            runner.prepare_project(
                photos, self.project, survey, log=self.log_message.emit,
                should_stop=lambda: self.should_stop,
                progress=lambda done, total: self.progress_updated.emit(
                    int(10 * done / total), f"Preparing photos {done}/{total}"),
                camera=self.camera)
            runner.run_reconstruction(
                self.project, self.options, log=self.log_message.emit,
                progress=lambda value, stage: self.progress_updated.emit(
                    10 + int(value * 0.85), stage),
                should_stop=lambda: self.should_stop)
            self.progress_updated.emit(96, "Checking results")
            result = runner.check_results(self.project)
            runner.make_products(self.project)
            self.progress_updated.emit(100, "Reconstruction finished")
            self.processing_completed.emit(str(self.project), result)
        except Exception as error:  # shown to the user in full
            self.processing_failed.emit(str(error))
        finally:
            awake.stop()


class ReconstructionTab(QWidget):
    """Photos to DEM and orthomosaic with COLMAP and OpenMVS"""

    processing_completed = Signal(str)
    log_message = Signal(str)
    progress_updated = Signal(int, str)

    AREAS = [("All usable photos", "all"),
             ("Test block near the survey centre", "test")]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.worker = None
        self.init_ui()
        self.refresh_engine()
        self.refresh_existing()

    def init_ui(self):
        layout = QVBoxLayout(self)

        header = QLabel("Build the map")
        header.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(header)
        description = QLabel(
            "Turn the survey photos into a surface model, a bare-ground model and an "
            "orthomosaic. Start with a test block if you want a short check, then build "
            "the full survey. Finished steps are reused if you stop and start again.")
        description.setWordWrap(True)
        layout.addWidget(description)

        self.engine_label = QLabel()
        self.engine_label.setWordWrap(True)
        layout.addWidget(self.engine_label)

        inputs = QGroupBox("Input and Output")
        grid = QGridLayout(inputs)
        self.metadata_edit = QLineEdit()
        self.metadata_edit.setPlaceholderText("CSV from the Photos tab")
        if runner.DEFAULT_METADATA.exists():
            self.metadata_edit.setText(str(runner.DEFAULT_METADATA))
        self.runs_edit = QLineEdit(str(runner.RUNS_DIR))
        self.name_edit = QLineEdit("survey")
        for row, (label, edit, browse) in enumerate([
                ("Metadata CSV:", self.metadata_edit, self.browse_metadata),
                ("Runs folder:", self.runs_edit, self.browse_runs)]):
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(edit, row, 1)
            button = QPushButton("Browse...")
            button.clicked.connect(browse)
            grid.addWidget(button, row, 2)
        grid.addWidget(QLabel("Run name:"), 2, 0)
        grid.addWidget(self.name_edit, 2, 1)
        self.runs_edit.setToolTip("Keep this outside Dropbox; runs can take many GB")
        self.runs_edit.textChanged.connect(self.refresh_existing)
        self.name_edit.textChanged.connect(self.refresh_existing)
        layout.addWidget(inputs)

        settings = QGroupBox("Settings")
        grid = QGridLayout(settings)
        self.area_combo = QComboBox()
        for text, key in self.AREAS:
            self.area_combo.addItem(text, key)
        self.quality_combo = QComboBox()
        self.quality_combo.addItems(list(runner.QUALITY_LEVELS))
        self.quality_combo.setCurrentText(runner.DEFAULT_OPTIONS["quality"])
        self.dem_spin = self._spin(2, 200, runner.DEFAULT_OPTIONS["dem_cm"])
        self.ortho_spin = self._spin(2, 200, runner.DEFAULT_OPTIONS["ortho_cm"])
        self.min_height_spin = self._spin(0, 400, 5)
        self.nadir_check = QCheckBox("Use only downward-looking photos when gimbal pitch is known")
        self.nadir_check.setChecked(True)
        fields = [("Photos:", self.area_combo), ("Point cloud quality:", self.quality_combo),
                  ("DEM resolution (cm):", self.dem_spin),
                  ("Orthomosaic resolution (cm):", self.ortho_spin),
                  ("Minimum height (m):", self.min_height_spin)]
        for index, (label, widget) in enumerate(fields):
            grid.addWidget(QLabel(label), index // 2, (index % 2) * 2)
            grid.addWidget(widget, index // 2, (index % 2) * 2 + 1)
        grid.addWidget(self.nadir_check, 3, 0, 1, 4)
        layout.addWidget(settings)

        camera = QGroupBox("Camera")
        grid = QGridLayout(camera)
        self.camera_combo = QComboBox()
        self.camera_combo.currentTextChanged.connect(self.apply_camera_preset)
        self.sensor_spin = self._dspin(1.0, 70.0, 9.7, 2)
        self.focal_spin = self._dspin(0.1, 400.0, 6.72, 2)
        self.k1_spin = self._dspin(-2.0, 2.0, 0.0, 4)
        self.k2_spin = self._dspin(-2.0, 2.0, 0.0, 4)
        self.p1_spin = self._dspin(-1.0, 1.0, 0.0, 4)
        self.p2_spin = self._dspin(-1.0, 1.0, 0.0, 4)
        self.hold_camera = QCheckBox("Keep these camera values fixed while solving")
        self.hold_camera.setChecked(True)
        self.hold_camera.setToolTip(
            "On flat ground, letting the solver change focal length or distortion can dome the surface.")
        save_camera = QPushButton("Save camera...")
        save_camera.clicked.connect(self.save_camera)
        fields = [("Camera:", self.camera_combo),
                  ("Sensor width (mm):", self.sensor_spin),
                  ("Focal length (mm):", self.focal_spin),
                  ("k1:", self.k1_spin), ("k2:", self.k2_spin),
                  ("p1:", self.p1_spin), ("p2:", self.p2_spin)]
        for index, (label, widget) in enumerate(fields):
            grid.addWidget(QLabel(label), index // 2, (index % 2) * 2)
            grid.addWidget(widget, index // 2, (index % 2) * 2 + 1)
        grid.addWidget(self.hold_camera, 4, 0, 1, 3)
        grid.addWidget(save_camera, 4, 3)
        layout.addWidget(camera)
        self.reload_cameras()

        controls = QHBoxLayout()
        self.start_btn = QPushButton("Build DEM and Orthomosaic")
        self.start_btn.clicked.connect(self.start_processing)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)
        self.view_btn = QPushButton("Open Run Folder")
        self.view_btn.clicked.connect(self.view_results)
        for button in (self.start_btn, self.stop_btn, self.view_btn):
            button.setMinimumHeight(40)
            controls.addWidget(button)
        controls.addStretch()
        layout.addLayout(controls)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        self.status_label = QLabel("Ready")
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status_label)

        self.check_view = QTextEdit()
        self.check_view.setReadOnly(True)
        self.check_view.setPlaceholderText("Check results appear here after a run.")
        self.check_view.setMaximumHeight(160)
        layout.addWidget(self.check_view)
        layout.addStretch()

    @staticmethod
    def _spin(low, high, value):
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setValue(value)
        return spin

    @staticmethod
    def _dspin(low, high, value, decimals):
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setSingleStep(0.01 if decimals > 2 else 0.1)
        spin.setValue(value)
        return spin

    def reload_cameras(self):
        current = self.camera_combo.currentText()
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        self.camera_combo.addItems(list(runner.load_user_cameras()))
        self.camera_combo.addItem("Custom")
        index = self.camera_combo.findText(current)
        self.camera_combo.setCurrentIndex(index if index >= 0 else 0)
        self.camera_combo.blockSignals(False)
        self.apply_camera_preset(self.camera_combo.currentText())

    def apply_camera_preset(self, name):
        cameras = runner.load_user_cameras()
        camera = cameras.get(name, {"mode": "custom"})
        custom = name != "Estimate from photos"
        for widget in (self.sensor_spin, self.focal_spin, self.k1_spin, self.k2_spin,
                       self.p1_spin, self.p2_spin, self.hold_camera):
            widget.setEnabled(custom)
        if name == "Estimate from photos":
            return
        if camera.get("sensor_width_mm"):
            self.sensor_spin.setValue(float(camera["sensor_width_mm"]))
        if camera.get("focal_length_mm"):
            self.focal_spin.setValue(float(camera["focal_length_mm"]))
        for key, widget in (("k1", self.k1_spin), ("k2", self.k2_spin),
                            ("p1", self.p1_spin), ("p2", self.p2_spin)):
            if key in camera:
                widget.setValue(float(camera[key]))
        self.hold_camera.setChecked(camera.get("mode", "fixed") != "refine")

    def current_camera(self):
        name = self.camera_combo.currentText()
        if name == "Estimate from photos":
            return {"name": name, "mode": "estimate"}
        preset = runner.load_user_cameras().get(name, {})
        camera = {
            "name": name,
            "mode": "fixed" if self.hold_camera.isChecked() else "refine",
            "sensor_width_mm": self.sensor_spin.value(),
            "focal_length_mm": self.focal_spin.value(),
            "k1": self.k1_spin.value(), "k2": self.k2_spin.value(),
            "p1": self.p1_spin.value(), "p2": self.p2_spin.value(),
        }
        if (name == "DJI Mini 4 Pro" and preset.get("lens")
                and abs(self.sensor_spin.value() - 9.7) < 1e-6
                and abs(self.focal_spin.value() - 6.72) < 1e-6):
            camera.update({k: preset[k] for k in ("lens", "image_width", "image_height") if k in preset})
        return camera

    def save_camera(self):
        name, ok = QInputDialog.getText(self, "Save camera", "Camera name:")
        if not ok:
            return
        try:
            runner.save_user_camera(name, self.current_camera())
        except runner.ReconstructionError as error:
            QMessageBox.warning(self, "Camera", str(error))
            return
        self.reload_cameras()
        self.camera_combo.setCurrentText(name.strip())
        self.log_message.emit(f"Saved camera {name.strip()}")

    def browse_metadata(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Metadata CSV", "",
                                              "CSV Files (*.csv)")
        if path:
            self.metadata_edit.setText(path)

    def browse_runs(self):
        path = QFileDialog.getExistingDirectory(self, "Select Runs Folder")
        if path:
            self.runs_edit.setText(path)

    def project_folder(self):
        return Path(self.runs_edit.text().strip()).expanduser() / run_slug(self.name_edit.text())

    def on_metadata_available(self, csv_path):
        self.metadata_edit.setText(csv_path)

    def load_project_settings(self):
        if not (self.main_window and hasattr(self.main_window, "project_tab")):
            return
        project_path = self.main_window.project_tab.get_current_project_path()
        config = self.main_window.project_tab.get_project_config()
        if not project_path:
            return
        csv_path = Path(project_path) / "metadata" / "image_metadata.csv"
        if csv_path.exists():
            self.metadata_edit.setText(str(csv_path))
        if config.get("name"):
            self.name_edit.setText(run_slug(config["name"]))
        self.refresh_existing()

    def refresh_engine(self):
        try:
            runner.engine_status()
            self.engine_label.setText("COLMAP and OpenMVS are ready.")
        except runner.ReconstructionError as error:
            self.engine_label.setText(str(error))

    def refresh_existing(self, *_):
        folder = self.project_folder()
        self.view_btn.setEnabled(folder.is_dir())
        check = folder / "check.json"
        if check.exists() and not (self.worker and self.worker.isRunning()):
            try:
                result = json.loads(check.read_text())
                self.check_view.setPlainText(runner.check_summary(result))
                self.status_label.setText(f"Loaded existing run: {folder.name}")
            except (OSError, json.JSONDecodeError, KeyError):
                pass

    def start_processing(self):
        metadata = Path(self.metadata_edit.text().strip())
        if not metadata.is_file():
            QMessageBox.warning(self, "Input Error", "Select a valid metadata CSV file")
            return
        try:
            survey = runner.load_metadata(metadata)
            selection = runner.survey_selection(survey, self.area_combo.currentData())
            selection.min_height = float(self.min_height_spin.value())
            selection.nadir_only = self.nadir_check.isChecked()
        except runner.ReconstructionError as error:
            QMessageBox.warning(self, "Input Error", str(error))
            return
        options = {"quality": self.quality_combo.currentText(),
                   "dem_cm": self.dem_spin.value(), "ortho_cm": self.ortho_spin.value()}

        self.worker = ReconstructionWorker(
            metadata, selection, self.project_folder(), options, camera=self.current_camera())
        self.worker.progress_updated.connect(self.on_progress)
        self.worker.log_message.connect(self.log_message.emit)
        self.worker.processing_completed.connect(self.on_completed)
        self.worker.processing_failed.connect(self.on_failed)
        self._set_running(True)
        self.worker.start()
        self.log_message.emit("Started reconstruction")

    def stop_processing(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.stop_btn.setEnabled(False)
            self.status_label.setText("Stopping...")

    def shutdown(self):
        """Stop the run before the window closes, so no process is left behind"""
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(60000)

    def _set_running(self, running):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.area_combo.setEnabled(not running)
        self.runs_edit.setEnabled(not running)
        self.name_edit.setEnabled(not running)
        self.progress_bar.setVisible(running)
        if running:
            self.progress_bar.setValue(0)
            self.status_label.setText("Starting...")
        self.view_btn.setEnabled(self.project_folder().is_dir())

    def on_progress(self, value, message):
        self.progress_bar.setValue(value)
        self.status_label.setText(message)
        self.progress_updated.emit(value, message)

    def on_completed(self, project, result):
        self._set_running(False)
        self.progress_updated.emit(-1, "")
        summary = runner.check_summary(result)
        self.status_label.setText(summary.splitlines()[0])
        self.check_view.setPlainText(summary)
        self.log_message.emit(summary)
        if self.main_window and hasattr(self.main_window, "project_tab"):
            self.main_window.project_tab.update_processing_status(
                "reconstructed", result["passes_numeric_checks"])
        self.processing_completed.emit(project)

    def on_failed(self, message):
        self._set_running(False)
        self.progress_updated.emit(-1, "")
        first_line = message.splitlines()[0]
        self.status_label.setText(first_line)
        self.log_message.emit(message)
        if not (self.worker and self.worker.should_stop):
            QMessageBox.critical(self, "Reconstruction Failed", message)

    def view_results(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.project_folder())))

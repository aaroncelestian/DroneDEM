#!/usr/bin/env python3
"""
Reconstruction Tab - turns the photos into a DSM, DTM and orthomosaic
"""

import json
import sys
import time
from pathlib import Path

from PySide6.QtCore import QPointF, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (QColor, QDesktopServices, QFont, QPainter, QPen, QTextBlockFormat,
                           QTextCursor)
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QInputDialog,
                               QLabel, QLineEdit, QListView, QListWidget, QMessageBox,
                               QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
                               QTextEdit, QToolButton, QVBoxLayout, QWidget)

sys.path.append(str(Path(__file__).parent.parent))
import reconstruction_runner as runner
from gui_support import KeepAwake, run_slug


TAB_STYLE = """
QLabel { color: #2b333b; background: transparent; }
QLabel#sectionTitle { font-weight: 600; font-size: 14px; }
QLabel#muted, QLabel#fieldLabel { color: #6b747d; }
QLabel#fieldLabel { font-size: 12px; }
QLabel#statusText { font-weight: 600; }
QLabel#warning { color: #8a3b12; background: #fdf1e7; border: 1px solid #f0cfb4;
                 border-radius: 6px; padding: 8px 12px; }
QFrame#divider { background-color: #e3e6e9; border: none; }
QFrame#runPanel { background: #f6f7f8; border: 1px solid #e3e6e9; border-radius: 8px; }
QScrollArea#buildForm, QWidget#buildFormBody { background: transparent; border: none; }

QLineEdit, QAbstractSpinBox, QComboBox {
    border: 1px solid #c9ced3; border-radius: 5px; padding: 0 9px; min-height: 28px;
    background: white; color: #2b333b;
    selection-background-color: #2f6fb3; selection-color: white;
}
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus { border-color: #2f6fb3; }
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {
    background: #f4f5f6; color: #a0a6ac; border-color: #e0e3e6;
}
QComboBox { combobox-popup: 0; }
QComboBox::drop-down { border: none; width: 28px; }
QComboBox::down-arrow { image: none; width: 0; height: 0; }
QComboBox QAbstractItemView {
    background: white; color: #2b333b; border: 1px solid #c9ced3; outline: 0; padding: 4px;
    selection-background-color: #e3edf8; selection-color: #2b333b;
}
QComboBox QAbstractItemView::item { min-height: 26px; padding-left: 6px; }
QAbstractSpinBox { padding-right: 0; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {
    subcontrol-origin: border; width: 24px; border: none; background: transparent;
    margin-right: 2px;
}
QAbstractSpinBox::up-button { subcontrol-position: top right; margin-top: 2px; }
QAbstractSpinBox::down-button { subcontrol-position: bottom right; margin-bottom: 2px; }
QAbstractSpinBox::up-arrow, QAbstractSpinBox::down-arrow { image: none; width: 0; height: 0; }

QPushButton {
    background: #f4f5f6; color: #2b333b; border: 1px solid #c9ced3; border-radius: 5px;
    padding: 0 14px; min-height: 28px;
}
QPushButton:hover { background: #e9ecef; }
QPushButton:pressed { background: #dde1e5; }
QPushButton:disabled { color: #a0a6ac; border-color: #e0e3e6; }
QFrame#runPanel QPushButton { background: white; }
QFrame#runPanel QPushButton:hover { background: #e9ecef; }
QFrame#runPanel QPushButton#primaryButton {
    background: #2f6fb3; color: white; border: none; font-weight: 600; min-height: 38px;
}
QFrame#runPanel QPushButton#primaryButton:hover { background: #285f9a; }
QToolButton#flatToggle { border: none; background: transparent; color: #2b333b;
                         padding: 3px 0; font-size: 13px; }
QToolButton#flatToggle:hover { color: #2f6fb3; }

QListWidget#stepList { background: transparent; border: none; outline: 0; }
QListWidget#stepList::item { padding: 3px 0; }
QTextEdit#checkView { background: white; color: #2b333b; border: 1px solid #e0e3e6;
                      border-radius: 6px; padding: 6px; }
QFrame#runPanel QProgressBar { background: #e3e6e9; border: none; border-radius: 4px;
                               min-height: 8px; max-height: 8px; }
QFrame#runPanel QProgressBar::chunk { background: #2f6fb3; border-radius: 4px; }
"""

STEP_COLORS = {"✓": "#2e7d4f", "►": "#2f6fb3", "○": "#6b747d"}
LABEL_WIDTH = 150


def _label(text="", name="muted", wrap=False):
    label = QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


def _divider():
    line = QFrame()
    line.setObjectName("divider")
    line.setFixedHeight(1)
    return line


def _form(parent=None):
    grid = QGridLayout(parent) if parent is not None else QGridLayout()
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(10)
    grid.setVerticalSpacing(10)
    grid.setColumnMinimumWidth(0, LABEL_WIDTH)
    grid.setColumnStretch(1, 1)
    return grid


def _row(grid, text, widget, beside=None, short=False):
    """Add a labelled row to a form and return its label."""
    row = grid.rowCount() if grid.count() else 0
    label = QLabel(text)
    label.setBuddy(widget)
    label.setToolTip(widget.toolTip())
    grid.addWidget(label, row, 0)
    if short:
        grid.addWidget(widget, row, 1, 1, 2, Qt.AlignLeft)
    elif beside is None:
        grid.addWidget(widget, row, 1, 1, 2)
    else:
        grid.addWidget(widget, row, 1)
        grid.addWidget(beside, row, 2)
    return label


class _Toggle(QToolButton):
    """A flat button that shows or hides a group of controls."""

    def __init__(self, text):
        super().__init__()
        self.setObjectName("flatToggle")
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self._label = text
        self._refresh()
        self.toggled.connect(self._refresh)

    def _refresh(self, *_):
        self.setText(f"{'▾' if self.isChecked() else '▸'}  {self._label}")


def _disclosure(text, tip):
    """A toggle with a one-line summary, and the panel it opens."""
    toggle = _Toggle(text)
    toggle.setToolTip(tip)
    summary = _label()
    summary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    head = QHBoxLayout()
    head.setSpacing(12)
    head.addWidget(toggle)
    head.addWidget(summary, 1)
    head.addStretch(0)
    panel = QWidget()
    panel.hide()
    toggle.toggled.connect(panel.setVisible)
    toggle.toggled.connect(summary.setHidden)
    return head, toggle, summary, panel


def _chevron(painter, widget, x, y, size, up=False):
    color = QColor("#5b646d" if widget.isEnabled() else "#b8bec4")
    pen = QPen(color, 1.5)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    painter.setPen(pen)
    rise = size / 2 * (-1 if up else 1)
    painter.drawPolyline([QPointF(x - size, y - rise), QPointF(x, y + rise),
                          QPointF(x + size, y - rise)])


class _ScrollSafe:
    """Let the wheel scroll the form unless this field has focus."""

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _Combo(_ScrollSafe, QComboBox):
    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.StrongFocus)
        self.setView(QListView())
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(12)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        _chevron(painter, self, self.width() - 15, self.height() / 2, 4)


class _Steppers(_ScrollSafe):
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        x, middle = self.width() - 14, self.height() / 2
        _chevron(painter, self, x, middle - 5, 3, up=True)
        _chevron(painter, self, x, middle + 5, 3)


class _Spin(_Steppers, QSpinBox):
    pass


class _DoubleSpin(_Steppers, QDoubleSpinBox):
    pass


class ReconstructionWorker(QThread):
    """Prepares the photos, runs COLMAP and OpenMVS, then checks and maps the results"""

    progress_updated = Signal(int, str)
    log_message = Signal(str)
    products_updated = Signal(str)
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

    def publish_products(self, _step=""):
        try:
            runner.make_products(self.project)
        except Exception as error:
            self.log_message.emit(f"Could not refresh maps yet: {error}")
        self.products_updated.emit(str(self.project))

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
            self.publish_products("Preparing photos")
            runner.run_reconstruction(
                self.project, self.options, log=self.log_message.emit,
                progress=lambda value, stage: self.progress_updated.emit(
                    10 + int(value * 0.85), stage),
                should_stop=lambda: self.should_stop,
                on_step=self.publish_products)
            self.progress_updated.emit(96, "Checking results")
            result = runner.check_results(self.project)
            self.publish_products("Checking results")
            self.progress_updated.emit(100, "Reconstruction finished")
            self.processing_completed.emit(str(self.project), result)
        except Exception as error:  # shown to the user in full
            self.products_updated.emit(str(self.project))
            self.processing_failed.emit(str(error))
        finally:
            awake.stop()


class ReconstructionTab(QWidget):
    """Photos to DEM and orthomosaic with COLMAP and OpenMVS"""

    processing_completed = Signal(str)
    build_started = Signal(str)
    products_updated = Signal(str)
    build_stopped = Signal()
    log_message = Signal(str)
    progress_updated = Signal(int, str)

    AREAS = [("All usable photos", "all"),
             ("Test block near the survey centre", "test")]
    STEPS = ("Preparing photos", "Camera positions", "Point cloud", "Elevation models",
             "Gap filling", "Orthomosaic", "Checking results", "Maps")
    STEP_HEIGHT = 24

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.worker = None
        self.shown_folder = None
        self.started_at = None
        self.init_ui()
        self.apply_app_defaults()
        self.refresh_engine()
        self.refresh_existing()
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self.update_elapsed)

    def init_ui(self):
        # Styling sits on an inner widget so dialogs opened from this tab keep their own look.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page = QWidget()
        page.setStyleSheet(TAB_STYLE)
        outer.addWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        page.setMaximumWidth(1180)
        layout.setSpacing(16)

        heading = QVBoxLayout()
        heading.setSpacing(4)
        header = QLabel("Build the map")
        header.setFont(QFont("Arial", 16, QFont.Bold))
        heading.addWidget(header)
        heading.addWidget(_label(
            "Turn the survey photos into a surface model, a bare-ground model and an orthomosaic.",
            wrap=True))
        layout.addLayout(heading)

        self.engine_label = _label(name="warning", wrap=True)
        self.engine_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.engine_label.hide()
        layout.addWidget(self.engine_label)

        columns = QHBoxLayout()
        columns.setSpacing(24)
        layout.addLayout(columns, 1)

        scroll = QScrollArea()
        scroll.setObjectName("buildForm")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("buildFormBody")
        scroll.setWidget(body)
        scroll.viewport().setAutoFillBackground(False)
        body.setAutoFillBackground(False)
        self.form_scroll = scroll
        columns.addWidget(scroll, 3)

        left = QVBoxLayout(body)
        left.setContentsMargins(0, 0, 8, 0)
        left.setSpacing(12)

        self._build_run_fields(left)
        left.addSpacing(6)
        left.addWidget(_divider())
        left.addSpacing(6)
        self._build_settings(left)
        left.addSpacing(6)
        left.addWidget(_divider())
        left.addSpacing(6)
        self._build_camera(left)
        left.addStretch(1)

        holder = QWidget()
        holder.setMinimumWidth(290)
        holder.setMaximumWidth(420)
        self.panel_column = QVBoxLayout(holder)
        self.panel_column.setContentsMargins(0, 0, 0, 0)
        self.panel_column.addWidget(self._build_run_panel(), 1)
        self.panel_column.addStretch(0)
        self.show_checks("")
        columns.addWidget(holder, 2)
        self.reload_cameras()
        self.update_summaries()

    def _build_run_fields(self, left):
        left.addWidget(_label("Run", "sectionTitle"))
        grid = _form()
        self.metadata_edit = QLineEdit()
        self.metadata_edit.setPlaceholderText("CSV from the Photos tab")
        self.metadata_edit.textChanged.connect(self.metadata_edit.setToolTip)
        self.runs_edit = QLineEdit(str(runner.RUNS_DIR))
        self.runs_edit.setToolTip("Keep this outside Dropbox; runs can take many GB")
        self.name_edit = QLineEdit("survey")
        self.name_edit.setToolTip("Name of the folder this run is saved in.")
        for text, edit, browse in [("Metadata CSV", self.metadata_edit, self.browse_metadata),
                                   ("Run name", self.name_edit, None),
                                   ("Runs folder", self.runs_edit, self.browse_runs)]:
            button = None
            if browse:
                button = QPushButton("Browse...")
                button.clicked.connect(browse)
            _row(grid, text, edit, button)
        self.runs_edit.textChanged.connect(self.refresh_existing)
        self.name_edit.textChanged.connect(self.refresh_existing)
        left.addLayout(grid)

    def _build_settings(self, left):
        left.addWidget(_label("Settings", "sectionTitle"))
        grid = _form()
        self.area_combo = _Combo()
        for text, key in self.AREAS:
            self.area_combo.addItem(text, key)
        self.area_combo.setToolTip(
            "Start with a test block if you want a short check, then build the full survey.")
        self.quality_combo = _Combo()
        for key, info in runner.QUALITY_INFO.items():
            self.quality_combo.addItem(info["label"], key)
        self.quality_combo.setCurrentIndex(
            self.quality_combo.findData(runner.DEFAULT_OPTIONS["quality"]))
        self.quality_combo.setToolTip(
            "Low, medium and high scale the photos down before matching. "
            "Ultra uses the full photographs.")
        self.dem_spin = self._spin(2, 200, runner.DEFAULT_OPTIONS["dem_cm"], " cm")
        self.dem_spin.setToolTip("Ground size of one elevation cell.")
        self.ortho_spin = self._spin(2, 200, runner.DEFAULT_OPTIONS["ortho_cm"], " cm")
        self.ortho_spin.setToolTip("Ground size of one orthomosaic pixel.")
        self.min_height_spin = self._spin(0, 400, 5, " m")
        self.min_height_spin.setToolTip(
            "Skip photos taken at or below this height above the take-off point.")
        self.test_size_spin = self._spin(20, 2000, 155, " m")
        self.test_size_spin.setToolTip("Distance from the survey centre to each edge of the test block.")
        self.test_size_spin.setEnabled(False)
        self.nadir_check = QCheckBox("Use only downward-looking photos")
        self.nadir_check.setChecked(True)
        self.nadir_check.setAttribute(Qt.WA_LayoutUsesWidgetRect)
        self.nadir_check.setToolTip(
            "Skip angled photos. This applies only when the gimbal pitch is known.")

        _row(grid, "Photos", self.area_combo)
        self.test_size_note = _label()
        self.test_size_row = QWidget()
        size_row = QHBoxLayout(self.test_size_row)
        size_row.setContentsMargins(0, 0, 0, 0)
        size_row.setSpacing(10)
        size_row.addWidget(self.test_size_spin)
        size_row.addWidget(self.test_size_note, 1)
        self.test_size_row.setToolTip(self.test_size_spin.toolTip())
        self.test_size_label = _row(grid, "Block half-width", self.test_size_row)
        self.test_size_label.setBuddy(self.test_size_spin)
        self.quality_label = _row(grid, "Point cloud quality", self.quality_combo)
        _row(grid, "DEM resolution", self.dem_spin, short=True)
        _row(grid, "Orthomosaic resolution", self.ortho_spin, short=True)
        left.addLayout(grid)

        head, self.filter_toggle, self.filter_summary, panel = _disclosure(
            "Photo filters", "Choose which photos are left out of the build.")
        left.addLayout(head)
        grid = _form(panel)
        _row(grid, "Minimum height", self.min_height_spin, short=True)
        grid.addWidget(self.nadir_check, 1, 1, 1, 2)
        left.addWidget(panel)

        self.quality_combo.currentIndexChanged.connect(self.apply_quality)
        self.area_combo.currentIndexChanged.connect(self.update_test_size)
        self.test_size_spin.valueChanged.connect(self.update_test_size)
        self.min_height_spin.valueChanged.connect(self.update_summaries)
        self.nadir_check.toggled.connect(self.update_summaries)
        self.update_test_size()

    def _build_camera(self, left):
        left.addWidget(_label("Camera", "sectionTitle"))
        camera_help = QPushButton("Help")
        camera_help.setToolTip("Explain the camera settings.")
        camera_help.clicked.connect(self.show_camera_help)

        self.camera_combo = _Combo()
        self.camera_combo.currentTextChanged.connect(self.apply_camera_preset)
        self.camera_combo.activated.connect(self.open_custom_lens)
        self.camera_combo.setToolTip(
            "Saved lens. Mini 4 Pro uses the calibrated lens. Estimate from photos lets COLMAP solve it.")
        grid = _form()
        _row(grid, "Preset", self.camera_combo, camera_help)
        left.addLayout(grid)

        self.sensor_spin = self._dspin(1.0, 70.0, 9.7, 2, " mm")
        self.sensor_spin.setToolTip("Physical sensor width in millimetres.")
        self.focal_spin = self._dspin(0.1, 400.0, 6.72, 2, " mm")
        self.focal_spin.setToolTip("Lens focal length in millimetres.")
        self.detected_camera = None
        self.k1_spin = self._dspin(-2.0, 2.0, 0.0, 4)
        self.k1_spin.setToolTip("Main radial distortion. Positive values are usually barrel distortion.")
        self.k2_spin = self._dspin(-2.0, 2.0, 0.0, 4)
        self.k2_spin.setToolTip("Finer radial distortion toward the image corners.")
        self.p1_spin = self._dspin(-1.0, 1.0, 0.0, 4)
        self.p1_spin.setToolTip("Tangential distortion from a lens that is not perfectly centred.")
        self.p2_spin = self._dspin(-1.0, 1.0, 0.0, 4)
        self.p2_spin.setToolTip("The other tangential distortion term. Leave at 0 unless calibrated.")
        self.hold_camera = QCheckBox("Keep these camera values fixed while solving")
        self.hold_camera.setChecked(True)
        self.hold_camera.setAttribute(Qt.WA_LayoutUsesWidgetRect)
        self.hold_camera.setToolTip(
            "On flat ground, letting the solver change focal length or distortion can dome the surface.")
        save_camera = QPushButton("Save camera...")
        save_camera.setToolTip("Store these camera numbers under a new name.")
        save_camera.clicked.connect(self.save_camera)

        head, self.lens_toggle, self.lens_summary, panel = _disclosure(
            "Lens settings", "Focal length, sensor width and lens distortion.")
        left.addLayout(head)
        lens = QVBoxLayout(panel)
        lens.setContentsMargins(0, 0, 0, 0)
        lens.setSpacing(12)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        fields = [("Focal length", self.focal_spin), ("Sensor width", self.sensor_spin),
                  ("k1 (radial)", self.k1_spin), ("k2 (radial)", self.k2_spin),
                  ("p1 (tangential)", self.p1_spin), ("p2 (tangential)", self.p2_spin)]
        for index, (text, widget) in enumerate(fields):
            cell = QVBoxLayout()
            cell.setSpacing(4)
            caption = _label(text, "fieldLabel")
            caption.setBuddy(widget)
            caption.setToolTip(widget.toolTip())
            cell.addWidget(caption)
            cell.addWidget(widget)
            grid.addLayout(cell, index // 2, index % 2)
            widget.valueChanged.connect(self.update_summaries)
        lens.addLayout(grid)
        self.hold_camera.toggled.connect(self.update_summaries)
        lens.addWidget(self.hold_camera)
        lens.addWidget(save_camera, 0, Qt.AlignLeft)
        self.save_camera_btn = save_camera
        left.addWidget(panel)

    def _build_run_panel(self):
        panel = QFrame()
        panel.setObjectName("runPanel")
        side = QVBoxLayout(panel)
        side.setContentsMargins(18, 18, 18, 18)
        side.setSpacing(10)

        self.start_btn = QPushButton("Build DEM and Orthomosaic")
        self.start_btn.setObjectName("primaryButton")
        self.start_btn.clicked.connect(self.start_processing)
        side.addWidget(self.start_btn)
        self.resume_note = _label("Finished steps are reused if you stop and start again.",
                                  "fieldLabel", wrap=True)
        self.resume_note.setAlignment(Qt.AlignCenter)
        self.resume_note.setContentsMargins(0, 0, 0, 6)
        side.addWidget(self.resume_note)

        self.status_label = _label("Ready", "statusText", wrap=True)
        self.status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        side.addWidget(self.status_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        side.addWidget(self.progress_bar)
        self.progress_row = QWidget()
        progress_row = QHBoxLayout(self.progress_row)
        progress_row.setContentsMargins(0, 0, 0, 0)
        self.elapsed_label = _label()
        progress_row.addWidget(self.elapsed_label, 1)
        self.stop_btn = QPushButton("Cancel")
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)
        self.stop_btn.hide()
        progress_row.addWidget(self.stop_btn)
        self.progress_row.hide()
        side.addWidget(self.progress_row)

        self.step_list = QListWidget()
        self.step_list.setObjectName("stepList")
        self.step_list.setFocusPolicy(Qt.NoFocus)
        self.step_list.setSelectionMode(QAbstractItemView.NoSelection)
        self.step_list.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.step_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for _ in self.STEPS:
            self.step_list.addItem("")
        self.reset_steps()
        self.step_list.setFixedHeight(len(self.STEPS) * self.STEP_HEIGHT + 4)
        side.addWidget(self.step_list)

        side.addWidget(_divider())
        side.addWidget(_label("Check results", "sectionTitle"))
        self.check_hint = _label("Check results appear here after a run.", wrap=True)
        side.addWidget(self.check_hint)
        self.check_view = QTextEdit()
        self.check_view.setObjectName("checkView")
        self.check_view.setReadOnly(True)
        self.check_view.setMinimumHeight(60)
        self.check_view.hide()
        side.addWidget(self.check_view, 1)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.view_btn = QPushButton("Open Run Folder")
        self.view_btn.clicked.connect(self.view_results)
        self.maps_btn = QPushButton("Open Maps")
        self.maps_btn.clicked.connect(self.open_maps)
        controls.addWidget(self.view_btn, 1)
        controls.addWidget(self.maps_btn, 1)
        side.addLayout(controls)
        return panel

    @staticmethod
    def _setup_spin(spin, suffix):
        spin.setSuffix(suffix)
        spin.setFocusPolicy(Qt.StrongFocus)
        if isinstance(spin, _Spin):
            spin.setFixedWidth(130)
        return spin

    @classmethod
    def _spin(cls, low, high, value, suffix=""):
        spin = _Spin()
        spin.setRange(low, high)
        spin.setValue(value)
        return cls._setup_spin(spin, suffix)

    @classmethod
    def _dspin(cls, low, high, value, decimals, suffix=""):
        spin = _DoubleSpin()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setSingleStep(0.01 if decimals > 2 else 0.1)
        spin.setValue(value)
        return cls._setup_spin(spin, suffix)

    def update_summaries(self, *_):
        height = self.min_height_spin.value()
        parts = [f"Above {height} m" if height else "All heights",
                 "downward-looking only" if self.nadir_check.isChecked() else "all angles"]
        self.filter_summary.setText(" · ".join(parts))
        if self.camera_combo.currentText() == "Estimate from photos":
            self.lens_summary.setText("Solved from the photos")
        else:
            hold = "fixed" if self.hold_camera.isChecked() else "adjustable"
            self.lens_summary.setText(f"{self.focal_spin.value():.2f} mm lens · {hold}")

    def open_custom_lens(self, *_):
        if self.camera_combo.currentText() == "Custom":
            self.lens_toggle.setChecked(True)
            QTimer.singleShot(0, self, lambda: self.form_scroll.ensureWidgetVisible(self.save_camera_btn))

    def show_checks(self, summary):
        self.check_view.setPlainText(summary)
        self.check_view.setVisible(bool(summary))
        self.check_hint.setVisible(not summary)
        # The panel hugs its contents until there are results to fill it.
        self.panel_column.setStretch(1, 0 if summary else 1)
        self.panel_column.setStretch(0, 1 if summary else 0)
        # Space the lines apart so wrapped checks stay easy to tell apart.
        cursor = self.check_view.textCursor()
        cursor.select(QTextCursor.Document)
        spacing = QTextBlockFormat()
        spacing.setBottomMargin(5)
        cursor.mergeBlockFormat(spacing)

    def set_step(self, index, mark):
        item = self.step_list.item(index)
        item.setText(f"{mark}  {self.STEPS[index]}")
        item.setForeground(QColor(STEP_COLORS[mark]))
        item.setSizeHint(QSize(0, self.STEP_HEIGHT))
        font = QFont(self.step_list.font())
        font.setBold(mark == "►")
        item.setFont(font)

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
            self.update_summaries()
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
        self.update_summaries()

    def current_camera(self):
        name = self.camera_combo.currentText()
        if name == "Estimate from photos":
            self.update_summaries()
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

    def show_camera_help(self):
        from gui_dialogs.help_dialog import show_camera_help
        show_camera_help(self)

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
        self.detect_camera()

    def apply_quality(self, *_):
        quality = self.quality_combo.currentData()
        if not quality:
            return
        suggested = runner.suggested_resolution(quality)
        self.dem_spin.setValue(suggested["dem_cm"])
        self.ortho_spin.setValue(suggested["ortho_cm"])
        detail = runner.QUALITY_INFO[quality]["detail"]
        self.quality_combo.setToolTip(detail)
        self.quality_label.setToolTip(detail)

    def update_test_size(self, *_):
        testing = self.area_combo.currentData() == "test"
        self.test_size_spin.setEnabled(testing)
        self.test_size_row.setVisible(testing)
        self.test_size_label.setVisible(testing)
        width = 2 * self.test_size_spin.value()
        self.test_size_note.setText(f"{width} × {width} m block")

    def detect_camera(self):
        csv_path = Path(self.metadata_edit.text().strip())
        if not csv_path.is_file():
            return
        from camera_detect import detect_from_csv
        detected = detect_from_csv(csv_path)
        if not detected:
            return
        self.detected_camera = detected
        self.reload_cameras()
        if detected.get("preset") and self.camera_combo.findText(detected["preset"]) >= 0:
            self.camera_combo.setCurrentText(detected["preset"])
        else:
            self.camera_combo.setCurrentText("Custom")
            if detected.get("sensor_width_mm"):
                self.sensor_spin.setValue(float(detected["sensor_width_mm"]))
            if detected.get("focal_length_mm"):
                self.focal_spin.setValue(float(detected["focal_length_mm"]))
            self.hold_camera.setChecked(True)
            self.open_custom_lens()
        self.log_message.emit(f"Camera from photos: {detected['name']}")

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
            self.detect_camera()
        if config.get("name"):
            self.name_edit.setText(run_slug(config["name"]))
        self.apply_app_defaults()
        self.refresh_existing()

    def apply_app_defaults(self):
        if not (self.main_window and hasattr(self.main_window, "settings")):
            return
        settings = self.main_window.settings
        runs = settings.value("paths/runs_dir", "")
        if runs:
            self.runs_edit.setText(str(runs))
        quality = settings.value("defaults/quality", runner.DEFAULT_OPTIONS["quality"])
        index = self.quality_combo.findData(str(quality))
        if index >= 0:
            self.quality_combo.blockSignals(True)
            self.quality_combo.setCurrentIndex(index)
            self.quality_combo.blockSignals(False)
        dem = settings.value("defaults/dem_cm", None)
        ortho = settings.value("defaults/ortho_cm", None)
        if dem not in (None, ""):
            self.dem_spin.setValue(int(dem))
        if ortho not in (None, ""):
            self.ortho_spin.setValue(int(ortho))

    def refresh_engine(self):
        try:
            runner.engine_status()
            self.engine_label.setText("COLMAP and OpenMVS are ready.")
            self.engine_label.hide()
        except runner.ReconstructionError as error:
            self.engine_label.setText(str(error))
            self.engine_label.show()

    def refresh_existing(self, *_):
        folder = self.project_folder()
        self.set_results_available(folder.is_dir())
        if self.worker and self.worker.isRunning():
            return
        if folder != self.shown_folder:
            self.shown_folder = folder
            self.show_checks("")
            self.status_label.setText("Ready")
            self.elapsed_label.clear()
            self.progress_row.hide()
            self.started_at = None
            self.reset_steps()
        if folder.is_dir():
            self.mark_steps("")
        check = folder / "check.json"
        if check.exists():
            try:
                result = json.loads(check.read_text())
                self.show_checks(runner.check_summary(result))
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
            selection = runner.survey_selection(
                survey, self.area_combo.currentData(), self.test_size_spin.value())
            selection.min_height = float(self.min_height_spin.value())
            selection.nadir_only = self.nadir_check.isChecked()
        except runner.ReconstructionError as error:
            QMessageBox.warning(self, "Input Error", str(error))
            return
        options = {"quality": self.quality_combo.currentData(),
                   "dem_cm": self.dem_spin.value(), "ortho_cm": self.ortho_spin.value()}

        self.worker = ReconstructionWorker(
            metadata, selection, self.project_folder(), options, camera=self.current_camera())
        self.worker.progress_updated.connect(self.on_progress)
        self.worker.log_message.connect(self.log_message.emit)
        self.worker.products_updated.connect(self.on_products)
        self.worker.processing_completed.connect(self.on_completed)
        self.worker.processing_failed.connect(self.on_failed)
        self._set_running(True)
        self.build_started.emit(str(self.project_folder()))
        self.worker.start()
        self.log_message.emit("Started reconstruction")

    def stop_processing(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.stop_btn.setEnabled(False)
            self.status_label.setText("Cancelling after the current step...")

    def shutdown(self):
        """Stop the run before the window closes, so no process is left behind"""
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(60000)

    def _set_running(self, running):
        self.start_btn.setEnabled(not running)
        self.start_btn.setVisible(not running)
        self.stop_btn.setEnabled(running)
        self.stop_btn.setVisible(running)
        self.progress_row.show()
        self.resume_note.setVisible(not running)
        self.area_combo.setEnabled(not running)
        self.quality_combo.setEnabled(not running)
        self.runs_edit.setEnabled(not running)
        self.name_edit.setEnabled(not running)
        self.progress_bar.setVisible(running)
        if running:
            self.progress_bar.setValue(0)
            self.status_label.setText("Starting...")
            self.started_at = time.time()
            self.elapsed_label.setText("Elapsed 0:00")
            self.clock.start()
            self.reset_steps()
            self.show_checks("")
            self.shown_folder = self.project_folder()
        else:
            self.clock.stop()
        self.set_results_available(self.project_folder().is_dir())

    def set_results_available(self, available):
        for button in (self.view_btn, self.maps_btn):
            button.setEnabled(available)
            button.setVisible(available)

    def reset_steps(self):
        for index in range(len(self.STEPS)):
            self.set_step(index, "○")

    def mark_steps(self, message):
        folder = self.project_folder()
        done = set()
        steps_path = folder / "steps.json"
        if steps_path.exists():
            try:
                done.update(json.loads(steps_path.read_text()).keys())
            except (OSError, json.JSONDecodeError):
                pass
        if (folder / "cameras_in.json").exists():
            done.add("Preparing photos")
        if (folder / "check.json").exists() and not (self.worker and self.worker.isRunning()):
            done.add("Checking results")
        if runner.product_maps(folder):
            done.add("Maps")
        current = None
        text = message or ""
        if text.startswith("Preparing"):
            current = "Preparing photos"
        elif text.startswith("COLMAP") or text.startswith("Placing"):
            current = "Camera positions"
        elif text.startswith("OpenMVS"):
            current = "Point cloud"
        elif "DSM" in text or "Elevation" in text:
            current = "Elevation models"
        elif "Filling" in text:
            current = "Gap filling"
        elif text.startswith("Orthomosaic"):
            current = "Orthomosaic"
        elif text.startswith("Checking"):
            current = "Checking results"
        elif "finished" in text.lower() or text.startswith("Maps"):
            current = "Maps"
        for index, step in enumerate(self.STEPS):
            if step in done and step != current:
                mark = "✓"
            elif step == current:
                mark = "►"
            else:
                mark = "○"
            self.set_step(index, mark)

    def update_elapsed(self):
        if not self.started_at:
            return
        seconds = int(time.time() - self.started_at)
        self.elapsed_label.setText(f"Elapsed {seconds // 60}:{seconds % 60:02d}")
        self.mark_steps(self.status_label.text())

    def on_progress(self, value, message):
        self.progress_bar.setValue(value)
        self.status_label.setText(message)
        self.mark_steps(message)
        self.progress_updated.emit(value, message)

    def on_products(self, project):
        self.set_results_available(True)
        self.mark_steps(self.status_label.text())
        self.products_updated.emit(project)

    def on_completed(self, project, result):
        self._set_running(False)
        self.progress_updated.emit(-1, "")
        summary = runner.check_summary(result)
        self.status_label.setText(summary.splitlines()[0])
        self.show_checks(summary)
        self.log_message.emit(summary)
        self.mark_steps("Maps finished")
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
        self.build_stopped.emit()
        if not (self.worker and self.worker.should_stop):
            QMessageBox.critical(self, "Reconstruction Failed", message)

    def view_results(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.project_folder())))

    def open_maps(self):
        folder = self.project_folder()
        if not folder.is_dir():
            return
        if self.main_window and hasattr(self.main_window, "maps_tab"):
            if self.worker and self.worker.isRunning():
                self.main_window.maps_tab.watch_run(folder)
            else:
                self.main_window.maps_tab.show_run(str(folder))
            if hasattr(self.main_window, "tab_widget"):
                self.main_window.tab_widget.setCurrentWidget(self.main_window.maps_tab)

#!/usr/bin/env python3
"""Fly-through tab: pick camera shots, then make a smooth movie."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt, QMutex, QThread, QTimer, QUrl, QWaitCondition, Signal
from PySide6.QtGui import (QColor, QDesktopServices, QFont, QImage, QPainter, QPen,
                           QPixmap, QPolygonF)
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QRadioButton, QSpinBox, QSplitter,
                               QVBoxLayout, QWidget)

import reconstruction_runner as runner
from flythrough_gl import TerrainGLView
from gui_support import existing_run, run_slug


def _ortho_preview(run, filled=True, longest=800):
    """Read a small orthomosaic and its map bounds for the path display."""
    from flythrough import sources
    path = sources(run, filled=filled)["ortho"]
    if path is None:
        return None, None
    import rasterio
    with rasterio.open(path) as src:
        scale = min(1.0, longest / max(src.width, src.height))
        height = max(2, round(src.height * scale))
        width = max(2, round(src.width * scale))
        bands = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
        rgb = np.moveaxis(src.read(bands, out_shape=(3, height, width)), 0, -1)
        if rgb.dtype != np.uint8:
            peak = float(np.percentile(rgb, 99.5)) or 1.0
            rgb = np.clip(rgb * (255.0 / peak), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(rgb), tuple(src.bounds)


class SceneWorker(QThread):
    log_message = Signal(str)
    progress_updated = Signal(int, str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, run, filled, landscape):
        super().__init__()
        self.folder = Path(run)
        self.filled = filled
        self.landscape = landscape
        self.should_stop = False

    def stop(self):
        self.should_stop = True

    def run(self):
        try:
            from flythrough import Stopped, prepare_scene
            scene = prepare_scene(self.folder, filled=self.filled, landscape=self.landscape,
                                  preview=True, log=self.log_message.emit,
                                  progress=self.progress_updated.emit,
                                  should_stop=lambda: self.should_stop)
            self.finished_ok.emit(scene)
        except Stopped:
            self.failed.emit("Scene load stopped.")
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)


class PreviewWorker(QThread):
    """Draw the latest preview camera on one background thread."""

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self._mutex = QMutex()
        self._ready = QWaitCondition()
        self._job = None
        self._stop = False

    def submit(self, scene, eye, aim, size, fov):
        self._mutex.lock()
        self._job = (scene, np.asarray(eye, np.float64), np.asarray(aim, np.float64),
                     size, float(fov))
        self._ready.wakeAll()
        self._mutex.unlock()
        if not self.isRunning():
            self.start()

    def stop(self):
        self._mutex.lock()
        self._stop = True
        self._ready.wakeAll()
        self._mutex.unlock()

    def run(self):
        from flythrough import render_scene
        while True:
            self._mutex.lock()
            while self._job is None and not self._stop:
                self._ready.wait(self._mutex)
            if self._stop:
                self._mutex.unlock()
                return
            scene, eye, aim, size, fov = self._job
            self._job = None
            self._mutex.unlock()
            try:
                frame = render_scene(scene, eye, aim, size, fov=fov)
                self.finished_ok.emit(frame)
            except Exception as error:
                self.failed.emit(str(error) or type(error).__name__)


class MovieWorker(QThread):
    log_message = Signal(str)
    progress_updated = Signal(int, str)
    finished_ok = Signal(list)
    stopped = Signal()
    failed = Signal(str)

    def __init__(self, run, shots, filled, landscape, seconds, high=False, include_dem=True):
        super().__init__()
        self.folder = Path(run)
        self.shots = shots
        self.filled = filled
        self.landscape = landscape
        self.seconds = seconds
        self.high = high
        self.include_dem = include_dem
        self.should_stop = False

    def stop(self):
        self.should_stop = True

    def run(self):
        try:
            from flythrough import HIGH_SIZE, MOVIE_SIZE, Stopped, build_flythrough, save_path
            save_path(self.folder, self.shots, self.filled, self.landscape, self.seconds,
                      include_dem=self.include_dem)
            written = build_flythrough(
                self.folder, seconds=self.seconds, size=HIGH_SIZE if self.high else MOVIE_SIZE,
                log=self.log_message.emit, progress=self.progress_updated.emit,
                should_stop=lambda: self.should_stop, filled=self.filled,
                landscape=self.landscape, shots=self.shots, high=self.high,
                include_dem=self.include_dem)
            self.finished_ok.emit([str(path) for path in written])
        except Stopped:
            self.stopped.emit()
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)


class PreviewView(QLabel):
    """3D preview that reports drag, wheel, and mode keys."""

    dragged = Signal(float, float)
    wheeled = Signal(float)
    pressed = Signal()
    released = Signal()
    mode_key = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: #1c2228; color: #d7dee6;")
        self.setText("Load a finished run to fly over the survey.")
        self.setFocusPolicy(Qt.StrongFocus)
        self._press = None
        self.setMouseTracking(False)

    def show_frame(self, frame, smooth=True):
        height, width = frame.shape[:2]
        image = QImage(frame.data, width, height, 3 * width, QImage.Format_RGB888).copy()
        transform = Qt.SmoothTransformation if smooth else Qt.FastTransformation
        self.setPixmap(QPixmap.fromImage(image).scaled(
            self.size(), Qt.KeepAspectRatio, transform))

    def mousePressEvent(self, event):
        self.setFocus()
        self._press = event.position()
        self.pressed.emit()

    def mouseMoveEvent(self, event):
        if self._press is None:
            return
        delta = event.position() - self._press
        self._press = event.position()
        self.dragged.emit(delta.x(), delta.y())

    def mouseReleaseEvent(self, event):
        self._press = None
        self.released.emit()

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.wheeled.emit(steps)

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4):
            self.mode_key.emit(int(event.text() or (key - Qt.Key_0)))
            return
        super().keyPressEvent(event)


class PathMapView(QLabel):
    """Oblique orthomosaic view of the 3D flight path and camera headings."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(220)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: #1c2228; color: #d7dee6;")
        self.setText("The 3D flight path will appear here on the orthomosaic.")
        self.setCursor(Qt.OpenHandCursor)
        self._rgb = None
        self._bounds = None
        self._scene = None
        self._draw = None
        self._terrain = None
        self._terrain_key = None
        self._project = None
        self._yaw = -18.0
        self._tilt = 34.0
        self._press = None
        self._mesh = None
        self._mesh_key = None

    def set_ortho(self, rgb, bounds):
        if rgb is None:
            self._rgb = None
            self._bounds = None
            self._terrain = None
            self.setText("No orthomosaic is available for the path map.")
            return
        self._rgb = np.ascontiguousarray(rgb)
        self._bounds = bounds
        self._terrain = None
        self._mesh = None
        self.setText("")

    def set_scene(self, scene):
        self._scene = scene
        self._terrain = None
        self._mesh = None

    def show_path(self, shots, path_xyz=None, features=None, current=None, live=None):
        if self._rgb is None or self._bounds is None:
            return
        self._draw = (shots, path_xyz, features, current, live)
        canvas = QPixmap(max(self.width(), 2), max(self.height(), 2))
        canvas.fill(QColor(28, 34, 40))
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.Antialiasing)
        if self._scene is None:
            self._draw_flat(painter, canvas, shots, path_xyz, features, current, live)
        else:
            self._draw_oblique(painter, canvas, shots, path_xyz, features, current, live)
        painter.end()
        self.setPixmap(canvas)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._terrain = None
        if self._draw is not None:
            self.show_path(*self._draw)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._scene is not None:
            self._press = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._press is None:
            super().mouseMoveEvent(event)
            return
        delta = event.position() - self._press
        self._press = event.position()
        self._yaw = (self._yaw + delta.x() * 0.35) % 360.0
        self._tilt = float(np.clip(self._tilt + delta.y() * 0.25, 12.0, 72.0))
        self._terrain = None
        if self._draw is not None:
            self.show_path(*self._draw)

    def mouseReleaseEvent(self, event):
        self._press = None
        self.setCursor(Qt.OpenHandCursor)
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if self._scene is None:
            super().wheelEvent(event)
            return
        steps = event.angleDelta().y() / 120.0
        if steps:
            self._tilt = float(np.clip(self._tilt - steps * 3.0, 12.0, 72.0))
            self._terrain = None
            if self._draw is not None:
                self.show_path(*self._draw)

    def _sample_colour(self, easting, northing):
        left, bottom, right, top = self._bounds
        if not (left <= easting <= right and bottom <= northing <= top):
            return None
        height, width = self._rgb.shape[:2]
        x = int(np.clip((easting - left) / max(right - left, 1e-6) * (width - 1), 0, width - 1))
        y = int(np.clip((top - northing) / max(top - bottom, 1e-6) * (height - 1), 0, height - 1))
        red, green, blue = (int(v) for v in self._rgb[y, x])
        if max(red, green, blue) < 8:
            return None
        return QColor(red, green, blue)

    def _ground_z(self, easting, northing):
        scene = self._scene
        xy = np.array([easting - scene["west"], northing - scene["south"]], np.float64)
        from flythrough import _ground
        return float(_ground(scene["path_z"], scene["cell"], xy)[0])

    def _shot_xyz(self, shot):
        scene = self._scene
        return (
            float(shot["easting"]),
            float(shot["northing"]),
            (float(shot["elevation"]) - scene["floor"]) * scene["exaggeration"],
        )

    def _fit_project(self, points, width, height):
        yaw = math.radians(self._yaw)
        tilt = math.radians(self._tilt)
        origin_e = min(p[0] for p in points)
        origin_n = min(p[1] for p in points)
        rotated = []
        for easting, northing, z in points:
            easting -= origin_e
            northing -= origin_n
            x = easting * math.cos(yaw) - northing * math.sin(yaw)
            y = easting * math.sin(yaw) + northing * math.cos(yaw)
            rotated.append((x, y * math.cos(tilt) - z * math.sin(tilt), y))
        xs = [p[0] for p in rotated]
        ys = [p[1] for p in rotated]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        pad = 18.0
        scale = min((width - 2 * pad) / max(max_x - min_x, 1.0),
                    (height - 2 * pad) / max(max_y - min_y, 1.0))
        ox = (width - (max_x - min_x) * scale) / 2 - min_x * scale
        oy = (height - (max_y - min_y) * scale) / 2 - min_y * scale

        def project(easting, northing, z):
            easting -= origin_e
            northing -= origin_n
            x = easting * math.cos(yaw) - northing * math.sin(yaw)
            y = easting * math.sin(yaw) + northing * math.cos(yaw)
            sx = x * scale + ox
            sy = (y * math.cos(tilt) - z * math.sin(tilt)) * scale + oy
            return QPointF(sx, sy), y

        return project

    def _fit_key(self, shots, path_xyz, live):
        points = [self._shot_xyz(shot) for shot in shots]
        if path_xyz:
            points.extend(path_xyz[::max(1, len(path_xyz) // 12)])
        if live is not None:
            points.append(self._shot_xyz(live))
        if not points:
            return None
        xs, ys, zs = zip(*points)
        return (round(min(xs), 1), round(max(xs), 1), round(min(ys), 1), round(max(ys), 1),
                round(min(zs), 1), round(max(zs), 1))

    def _fit_points(self):
        points = self._terrain_points()
        if self._draw is None:
            return points
        shots, path_xyz, _features, _current, live = self._draw
        points.extend(self._shot_xyz(shot) for shot in shots)
        if path_xyz:
            points.extend(path_xyz)
        if live is not None:
            easting, northing, z = self._shot_xyz(live)
            points.append((easting, northing, z))
            points.append((easting, northing, self._ground_z(easting, northing)))
        return points

    def _survey_grid(self, count=100):
        left, bottom, right, top = self._bounds
        width = max(right - left, 1.0)
        height = max(top - bottom, 1.0)
        cols = count if width >= height else max(24, int(round(count * width / height)))
        rows = count if height >= width else max(24, int(round(count * height / width)))
        eastings = np.linspace(left, right, cols)
        northings = np.linspace(top, bottom, rows)
        return eastings, northings

    def _survey_mesh(self):
        key = (id(self._scene), id(self._rgb), None if self._bounds is None else tuple(self._bounds))
        if self._mesh is not None and self._mesh_key == key:
            return self._mesh
        eastings, northings = self._survey_grid()
        heights = np.empty((len(northings), len(eastings)), np.float32)
        colours = []
        for row, northing in enumerate(northings):
            colour_row = []
            for col, easting in enumerate(eastings):
                heights[row, col] = self._ground_z(float(easting), float(northing))
                colour_row.append(self._sample_colour(float(easting), float(northing)))
            colours.append(colour_row)
        self._mesh = (eastings, northings, heights, colours)
        self._mesh_key = key
        return self._mesh

    def _terrain_points(self):
        eastings, northings, heights, _colours = self._survey_mesh()
        points = []
        high = float(np.nanmax(heights))
        for row, northing in enumerate(northings):
            for col, easting in enumerate(eastings):
                points.append((float(easting), float(northing), float(heights[row, col])))
        left, bottom, right, top = self._bounds
        pad = max(self._scene["span"] * 0.35, 40.0)
        points.append((left, bottom, 0.0))
        points.append((right, top, high + pad))
        return points

    def _draw_oblique(self, painter, canvas, shots, path_xyz, features, current, live):
        key = (canvas.width(), canvas.height(), id(self._scene), id(self._rgb),
               round(self._yaw, 2), round(self._tilt, 2),
               self._fit_key(shots, path_xyz, live))
        if self._terrain is None or self._terrain_key != key:
            self._terrain = self._paint_terrain(canvas.width(), canvas.height())
            self._terrain_key = key
        painter.drawPixmap(0, 0, self._terrain)
        project = self._project

        if path_xyz is not None and len(path_xyz) > 1:
            painter.setPen(QPen(QColor(255, 214, 64), 3))
            painter.drawPolyline(QPolygonF([project(x, y, z)[0] for x, y, z in path_xyz]))
            painter.setPen(QPen(QColor(255, 214, 64, 110), 1))
            step = max(1, len(path_xyz) // 18)
            for easting, northing, z in path_xyz[::step]:
                ground = self._ground_z(easting, northing)
                painter.drawLine(project(easting, northing, ground)[0],
                                 project(easting, northing, z)[0])

        for feature in features or []:
            ground = self._ground_z(feature["x"], feature["y"])
            mark = project(feature["x"], feature["y"], ground + 2.0)[0]
            painter.setPen(QPen(QColor(220, 60, 60), 2))
            painter.setBrush(QColor(220, 60, 60, 180))
            painter.drawEllipse(mark, 4, 4)

        for index, shot in enumerate(shots):
            self._draw_camera(painter, project, shot, QColor(80, 200, 255) if index == current
                              else QColor(255, 255, 255), str(index + 1))
        if live is not None:
            self._draw_camera(painter, project, live, QColor(120, 255, 170), None)

        painter.setPen(QColor(215, 222, 230))
        painter.drawText(10, 18, "3D path on the orthomosaic   ·   drag to rotate")

    def _paint_terrain(self, width, height):
        self._project = self._fit_project(self._fit_points(), width, height)
        project = self._project
        eastings, northings, heights, mesh_colours = self._survey_mesh()
        quads = []
        for row in range(len(northings) - 1):
            for col in range(len(eastings) - 1):
                corners = []
                colours = []
                depth = 0.0
                for rr, cc in ((row, col), (row, col + 1), (row + 1, col + 1), (row + 1, col)):
                    easting = float(eastings[cc])
                    northing = float(northings[rr])
                    colour = mesh_colours[rr][cc]
                    point, y = project(easting, northing, float(heights[rr, cc]))
                    corners.append(point)
                    depth += y
                    if colour is not None:
                        colours.append(colour)
                if not colours:
                    continue
                colour = colours[len(colours) // 2]
                quads.append((depth / 4.0, corners, colour))
        quads.sort(key=lambda item: item[0], reverse=True)
        image = QPixmap(width, height)
        image.fill(QColor(28, 34, 40))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.Antialiasing, False)
        for _depth, corners, colour in quads:
            painter.setPen(QPen(colour, 1))
            painter.setBrush(colour)
            painter.drawPolygon(QPolygonF(corners))
        painter.end()
        return image

    def _draw_camera(self, painter, project, shot, colour, label):
        easting, northing, z = self._shot_xyz(shot)
        ground = self._ground_z(easting, northing)
        here = project(easting, northing, z)[0]
        painter.setPen(QPen(QColor(colour.red(), colour.green(), colour.blue(), 140), 1))
        painter.drawLine(project(easting, northing, ground)[0], here)
        heading = math.radians(shot["heading"])
        reach = max(self._scene["span"] * 0.04, 18.0)
        tip = project(easting + math.sin(heading) * reach,
                      northing + math.cos(heading) * reach, z)[0]
        painter.setPen(QPen(colour, 2))
        painter.drawLine(here, tip)
        painter.setBrush(colour)
        painter.drawEllipse(here, 4, 4)
        if label:
            painter.drawText(here + QPointF(6, -6), label)

    def _draw_flat(self, painter, canvas, shots, path_xyz, features, current, live):
        left, bottom, right, top = self._bounds
        scale = min(canvas.width() / max(right - left, 1e-6),
                    canvas.height() / max(top - bottom, 1e-6))
        ox = (canvas.width() - (right - left) * scale) / 2
        oy = (canvas.height() - (top - bottom) * scale) / 2
        height, width = self._rgb.shape[:2]
        image = QImage(self._rgb.data, width, height, 3 * width, QImage.Format_RGB888).copy()
        painter.drawImage(int(ox), int(oy), image.scaled(
            max(1, int((right - left) * scale)), max(1, int((top - bottom) * scale)),
            Qt.IgnoreAspectRatio, Qt.SmoothTransformation))

        def point(easting, northing, _z=0.0):
            return QPointF(ox + (easting - left) * scale, oy + (top - northing) * scale)

        if path_xyz is not None and len(path_xyz) > 1:
            painter.setPen(QPen(QColor(255, 214, 64), 2))
            painter.drawPolyline(QPolygonF([point(x, y) for x, y, _z in path_xyz]))
        for feature in features or []:
            mark = point(feature["x"], feature["y"])
            painter.setPen(QPen(QColor(220, 60, 60), 2))
            painter.setBrush(QColor(220, 60, 60, 180))
            painter.drawEllipse(mark, 4, 4)
        cameras = list(shots)
        if live is not None:
            cameras.append(live)
        for index, shot in enumerate(cameras):
            here = point(shot["easting"], shot["northing"])
            heading = math.radians(shot["heading"])
            tip = QPointF(here.x() + math.sin(heading) * 16, here.y() - math.cos(heading) * 16)
            colour = QColor(120, 255, 170) if live is not None and shot is live else (
                QColor(80, 200, 255) if index == current else QColor(255, 255, 255))
            painter.setPen(QPen(colour, 2))
            painter.drawLine(here, tip)
            painter.setBrush(colour)
            painter.drawEllipse(here, 4, 4)


class FlythroughTab(QWidget):
    """Let the user place camera shots and render a fly-through."""

    log_message = Signal(str)
    progress_updated = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.scene = None
        self.shots = []
        self.worker = None
        self.preview_worker = PreviewWorker()
        self.preview_worker.finished_ok.connect(self.on_preview)
        self.preview_worker.failed.connect(self.on_preview_failed)
        self._live_threads = [self.preview_worker]
        self._updating = False
        self._use_gl = True
        self.eye = None
        self.aim = None
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(16)
        self.preview_timer.timeout.connect(self.render_preview)
        self.control_mode = 4
        self.init_ui()
        self.setFocusPolicy(Qt.StrongFocus)

    def init_ui(self):
        layout = QVBoxLayout(self)
        header = QLabel("Fly-through")
        header.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(header)
        description = QLabel(
            "Place camera shots over the finished survey, then make a smooth movie. "
            "Choose a control mode, or press 1, 2, 3 or 4. Drag the preview to move the camera. "
            "The preview is drawn on the graphics card, so it stays live while you move.")
        description.setWordWrap(True)
        layout.addWidget(description)

        row = QHBoxLayout()
        row.addWidget(QLabel("Run folder:"))
        self.run_edit = QLineEdit()
        row.addWidget(self.run_edit, 1)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self.browse_run)
        row.addWidget(browse)
        self.load_btn = QPushButton("Load scene")
        self.load_btn.clicked.connect(self.load_scene)
        row.addWidget(self.load_btn)
        layout.addLayout(row)

        options = QHBoxLayout()
        self.filled_check = QCheckBox("Use filled maps")
        self.filled_check.setChecked(True)
        self.filled_check.setToolTip(
            "On: gap-filled DEM, and the cleaned orthomosaic if it exists. "
            "Off: the measured DEM and the original orthomosaic.")
        self.landscape_check = QCheckBox("Fill landscape with USGS lidar and aerial imagery")
        self.landscape_check.setChecked(True)
        self.landscape_check.setToolTip(
            "Download USGS 3DEP elevation and NAIP aerial imagery around the survey. "
            "Google Earth imagery cannot be used here.")
        self.filled_check.toggled.connect(self.on_options_changed)
        self.landscape_check.toggled.connect(self.on_options_changed)
        options.addWidget(self.filled_check)
        options.addWidget(self.landscape_check)
        options.addStretch()
        layout.addLayout(options)

        modes = QHBoxLayout()
        modes.addWidget(QLabel("Control:"))
        self.mode_group = QButtonGroup(self)
        self.mode_buttons = []
        for index, label in enumerate((
                "1  XY translation",
                "2  Z translation",
                "3  Zoom / wide",
                "4  Camera direction"), 1):
            button = QRadioButton(label)
            self.mode_group.addButton(button, index)
            self.mode_buttons.append(button)
            modes.addWidget(button)
        self.mode_buttons[3].setChecked(True)
        self.mode_group.idClicked.connect(self.set_mode)
        modes.addStretch()
        layout.addLayout(modes)

        splitter = QSplitter(Qt.Horizontal)
        preview_box = QWidget()
        preview_layout = QVBoxLayout(preview_box)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        self.gl_preview = TerrainGLView()
        self.cpu_preview = PreviewView()
        self.preview = self.gl_preview
        self.preview_hint = QLabel("Load a finished run to fly over the survey.", preview_box)
        self.preview_hint.setAlignment(Qt.AlignCenter)
        self.preview_hint.setStyleSheet("background: #1c2228; color: #d7dee6;")
        self.preview_hint.setAttribute(Qt.WA_TransparentForMouseEvents)
        for view in (self.gl_preview, self.cpu_preview):
            view.dragged.connect(self.on_drag)
            view.wheeled.connect(self.on_wheel)
            view.pressed.connect(self.on_preview_pressed)
            view.released.connect(self.on_preview_released)
            view.mode_key.connect(self.set_mode)
            preview_layout.addWidget(view)
        self.cpu_preview.hide()
        self.gl_preview.failed.connect(self.on_gl_failed)
        self.path_map = PathMapView()
        preview_layout.addWidget(self.path_map)
        splitter.addWidget(preview_box)
        self.preview_box = preview_box

        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(8, 0, 0, 0)
        side_layout.addWidget(QLabel("Ready-made scene"))
        scene_row = QHBoxLayout()
        self.scene_combo = QComboBox()
        from flythrough import SCENE_KINDS
        for key, label in SCENE_KINDS:
            self.scene_combo.addItem(label, key)
        self.scene_combo.currentIndexChanged.connect(self.on_scene_kind_changed)
        self.build_scene_btn = QPushButton("Build scene")
        self.build_scene_btn.clicked.connect(self.build_scene)
        scene_row.addWidget(self.scene_combo, 1)
        scene_row.addWidget(self.build_scene_btn)
        side_layout.addLayout(scene_row)
        self.scene_help = QLabel("Choose a scene, then build it. The shots stay editable.")
        self.scene_help.setWordWrap(True)
        side_layout.addWidget(self.scene_help)
        self.feature_list = QListWidget()
        self.feature_list.setMaximumHeight(110)
        self.feature_list.hide()
        side_layout.addWidget(self.feature_list)

        side_layout.addWidget(QLabel("Current camera"))
        self.easting = self._spin(-1e7, 1e7, 1.0, " m")
        self.northing = self._spin(-1e7, 1e7, 1.0, " m")
        self.elevation = self._spin(-500, 9000, 1.0, " m")
        self.heading = self._spin(0, 359.9, 1.0, " °")
        self.pitch = self._spin(5, 85, 1.0, " °")
        self.fov = self._spin(20, 90, 1.0, " °")
        self.fov.setValue(58)
        for label, widget in (("Easting", self.easting), ("Northing", self.northing),
                              ("Elevation", self.elevation), ("Heading", self.heading),
                              ("Pitch", self.pitch), ("Zoom / wide", self.fov)):
            line = QHBoxLayout()
            line.addWidget(QLabel(label))
            line.addWidget(widget)
            side_layout.addLayout(line)
            widget.valueChanged.connect(self.on_camera_edited)

        shot_row = QHBoxLayout()
        self.add_btn = QPushButton("Add shot")
        self.add_btn.clicked.connect(self.add_shot)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.clicked.connect(self.remove_shot)
        shot_row.addWidget(self.add_btn)
        shot_row.addWidget(self.remove_btn)
        side_layout.addLayout(shot_row)
        self.shot_list = QListWidget()
        self.shot_list.currentRowChanged.connect(self.goto_shot)
        side_layout.addWidget(self.shot_list, 1)

        time_row = QHBoxLayout()
        time_row.addWidget(QLabel("Movie length"))
        self.seconds = QSpinBox()
        self.seconds.setRange(4, 120)
        self.seconds.setValue(24)
        self.seconds.setSuffix(" s")
        time_row.addWidget(self.seconds)
        side_layout.addLayout(time_row)

        self.dem_movie_check = QCheckBox("Also export the same DEM movie")
        self.dem_movie_check.setChecked(True)
        self.dem_movie_check.setToolTip(
            "Write a DEM fly-through with the same camera path, length and resolution.")
        side_layout.addWidget(self.dem_movie_check)

        self.preview_btn = QPushButton("Preview path")
        self.preview_btn.clicked.connect(self.preview_path)
        self.movie_btn = QPushButton("Make movie")
        self.movie_btn.clicked.connect(self.make_movie)
        self.high_btn = QPushButton("Export highest resolution")
        self.movie_btn.setToolTip("Write a 1080p orthomosaic movie. The DEM movie uses the same path when that option is on.")
        self.high_btn.setToolTip("Write an 8K orthomosaic movie. The DEM movie uses the same path when that option is on.")
        self.play_dem_btn = QPushButton("Play DEM movie")
        self.play_dem_btn.clicked.connect(self.play_dem_movie)
        self.high_btn.clicked.connect(self.export_high)
        self.play_btn = QPushButton("Play movie")
        self.play_btn.clicked.connect(self.play_movie)
        side_layout.addWidget(self.preview_btn)
        side_layout.addWidget(self.movie_btn)
        side_layout.addWidget(self.high_btn)
        side_layout.addWidget(self.play_btn)
        side_layout.addWidget(self.play_dem_btn)
        splitter.addWidget(side)
        splitter.setSizes([860, 280])
        layout.addWidget(splitter, 1)

        self.status = QLabel("Open a finished reconstruction run.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._set_ready(False)

    def _spin(self, low, high, step, suffix):
        box = QDoubleSpinBox()
        box.setRange(low, high)
        box.setDecimals(1)
        box.setSingleStep(step)
        box.setSuffix(suffix)
        return box

    def run_folder(self):
        return Path(self.run_edit.text().strip()).expanduser()

    def browse_run(self):
        path = QFileDialog.getExistingDirectory(self, "Select a reconstruction run")
        if path:
            self.run_edit.setText(path)
            self.load_scene()

    def project_run(self):
        if not (self.main_window and hasattr(self.main_window, "project_tab")):
            return None
        tab = self.main_window.project_tab
        config = tab.get_project_config()
        project_path = tab.get_current_project_path()
        candidates = []
        saved = config.get("run_folder")
        if saved:
            candidates.append(Path(saved).expanduser())
        name = config.get("name")
        named = existing_run(runner.RUNS_DIR, name)
        if named:
            candidates.append(named)
        if project_path:
            candidates.append(Path(project_path))
            candidates.append(runner.RUNS_DIR / run_slug(Path(project_path).name))
        for folder in candidates:
            if folder.is_dir() and any((folder / "results" / name).exists()
                                       for name in ("dsm_filled.tif", "dsm.tif", "dtm_filled.tif", "dtm.tif")):
                return folder
        return None

    def load_project_settings(self):
        found = self.project_run()
        if found:
            self.run_edit.setText(str(found))
            if self.isVisible():
                self.load_scene()
        else:
            self.run_edit.clear()
            self.scene = None
            self._preview_message("Load a finished run to fly over the survey.")
            self._set_ready(False)

    def show_run(self, project):
        self.run_edit.setText(str(project))
        if self.isVisible():
            self.load_scene()

    def showEvent(self, event):
        super().showEvent(event)
        self.ensure_scene()

    def ensure_scene(self):
        if self.scene is not None or self.busy():
            return
        if not self.run_edit.text().strip():
            found = self.project_run()
            if found:
                self.run_edit.setText(str(found))
        folder = self.run_folder()
        if folder.is_dir() and any((folder / "results" / name).exists()
                                   for name in ("dsm_filled.tif", "dsm.tif", "dtm_filled.tif", "dtm.tif")):
            self.load_scene()

    def _set_ready(self, ready):
        for widget in (self.add_btn, self.remove_btn, self.preview_btn, self.movie_btn,
                       self.high_btn, self.build_scene_btn, self.scene_combo, self.feature_list,
                       self.easting, self.northing, self.elevation, self.heading, self.pitch,
                       self.fov, self.dem_movie_check, *self.mode_buttons):
            widget.setEnabled(ready)
        products = self.run_folder() / "products"
        self.play_btn.setEnabled(any((products / name).exists() for name in (
            "flythrough_orthomosaic_high.mp4", "flythrough_orthomosaic.mp4")))
        self.play_dem_btn.setEnabled(any((products / name).exists() for name in (
            "flythrough_dem_high.mp4", "flythrough_dem.mp4")))

    def busy(self):
        return self.worker is not None and self.worker.isRunning()

    def on_options_changed(self):
        if self.scene is not None:
            self.status.setText("Map options changed. Click Load scene to rebuild the preview.")

    def load_scene(self):
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        if self.busy():
            return
        self.status.setText("Loading the 3D scene...")
        self.load_btn.setEnabled(False)
        self.worker = SceneWorker(folder, self.filled_check.isChecked(),
                                  self.landscape_check.isChecked())
        self._hold_thread(self.worker)
        self.worker.log_message.connect(self.log_message.emit)
        self.worker.progress_updated.connect(self.progress_updated.emit)
        self.worker.finished_ok.connect(self.on_scene_loaded)
        self.worker.failed.connect(self.on_scene_failed)
        self.worker.finished.connect(self.on_scene_finished)
        self.worker.start()

    def _hold_thread(self, worker):
        if worker not in self._live_threads:
            self._live_threads.append(worker)
        worker.finished.connect(lambda w=worker: self._release_thread(w))

    def _release_thread(self, worker):
        if worker in self._live_threads:
            self._live_threads.remove(worker)
        if worker is self.worker:
            self.worker = None
        worker.deleteLater()

    def _preview_message(self, text):
        self.preview_hint.setText(text)
        self.preview_hint.setGeometry(self.gl_preview.geometry() if self._use_gl
                                     else self.cpu_preview.geometry())
        self.preview_hint.show()
        self.preview_hint.raise_()
        self.cpu_preview.setText(text)

    def on_gl_failed(self, message):
        if not self._use_gl:
            return
        self._use_gl = False
        self.preview = self.cpu_preview
        self.gl_preview.hide()
        self.cpu_preview.show()
        self.status.setText("The graphics preview was unavailable, so a software preview is used.")
        self.log_message.emit(f"OpenGL preview failed: {message}")
        if self.scene is not None:
            self.schedule_preview()

    def on_scene_loaded(self, scene):
        self.load_btn.setEnabled(True)
        self.scene = scene
        from flythrough import default_shot, load_path
        saved = load_path(scene["run"])
        self.shots = list(saved["shots"]) if saved else []
        if saved:
            self.filled_check.setChecked(bool(saved.get("filled", True)))
            self.landscape_check.setChecked(bool(saved.get("landscape", True)))
            self.seconds.setValue(int(saved.get("seconds", 24)))
            self.dem_movie_check.setChecked(bool(saved.get("include_dem", True)))
        self.path_map.set_scene(scene)
        self.refresh_shots()
        self.refresh_features()
        self.load_path_map()
        if self._use_gl:
            self.preview_hint.hide()
            self.gl_preview.set_scene(scene)
        shot = self.shots[0] if self.shots else default_shot(scene)
        self.apply_shot(shot)
        self.refresh_path_map()
        self._set_ready(True)
        self.preview.setFocus()
        kind = "filled" if scene["filled"] else "measured"
        extra = " with USGS landscape" if scene["landscape"] else ""
        self.status.setText(f"Scene ready from {kind} maps{extra}. Add shots, then make the movie.")
        self.log_message.emit("Fly-through scene loaded")
        self.progress_updated.emit(-1, "")

    def on_scene_failed(self, message):
        self.load_btn.setEnabled(True)
        self.status.setText(message.splitlines()[0])
        self.progress_updated.emit(-1, "")
        QMessageBox.critical(self, "Could not load the scene", message)

    def on_scene_finished(self):
        self.load_btn.setEnabled(True)
        if self.scene is None and not self.busy():
            if self.status.text() == "Loading the 3D scene...":
                self.status.setText("The 3D scene did not load. Click Load scene to try again.")

    def current_shot(self):
        return {
            "easting": self.easting.value(),
            "northing": self.northing.value(),
            "elevation": self.elevation.value(),
            "heading": self.heading.value(),
            "pitch": self.pitch.value(),
            "fov": self.fov.value(),
        }

    def apply_shot(self, shot):
        from flythrough import camera_from_shot
        self._updating = True
        self.easting.setValue(shot["easting"])
        self.northing.setValue(shot["northing"])
        self.elevation.setValue(shot["elevation"])
        self.heading.setValue(shot["heading"] % 360.0)
        self.pitch.setValue(shot["pitch"])
        self.fov.setValue(float(shot.get("fov", 58.0)))
        self._updating = False
        if self.scene is not None:
            self.eye, self.aim = camera_from_shot(shot, self.scene)
            self.schedule_preview()

    def on_camera_edited(self):
        if self._updating or self.scene is None:
            return
        from flythrough import camera_from_shot
        self.eye, self.aim = camera_from_shot(self.current_shot(), self.scene)
        self.schedule_preview()
        self.refresh_path_map()

    def set_mode(self, mode):
        mode = int(mode)
        if mode not in (1, 2, 3, 4):
            return
        self.control_mode = mode
        self.mode_buttons[mode - 1].setChecked(True)
        hints = {
            1: "Mode 1: drag to move the camera in XY. Scroll to nudge forward or back.",
            2: "Mode 2: drag up or down, or scroll, to change elevation.",
            3: "Mode 3: drag or scroll to zoom in or widen the view.",
            4: "Mode 4: drag to change camera direction. Scroll to change pitch.",
        }
        self.status.setText(hints[mode])
        self.preview.setFocus()

    def keyPressEvent(self, event):
        focused = self.focusWidget()
        typing = isinstance(focused, (QDoubleSpinBox, QSpinBox, QLineEdit))
        if not typing and event.key() in (Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4):
            self.set_mode(int(event.text() or (event.key() - Qt.Key_0)))
            return
        super().keyPressEvent(event)

    def on_preview_pressed(self):
        self.preview.setFocus()

    def on_preview_released(self):
        return

    def on_drag(self, dx, dy):
        if self.scene is None:
            return
        if self.control_mode == 1:
            self._move_xy(dx, dy)
        elif self.control_mode == 2:
            self.elevation.setValue(self.elevation.value() - dy * max(self.scene["span"] / 500.0, 0.4))
        elif self.control_mode == 3:
            self.fov.setValue(float(np.clip(self.fov.value() + dy * 0.08, 20.0, 90.0)))
        else:
            self.heading.setValue((self.heading.value() + dx * 0.25) % 360.0)
            self.pitch.setValue(float(np.clip(self.pitch.value() + dy * 0.2, 5.0, 85.0)))

    def on_wheel(self, steps):
        if self.scene is None:
            return
        if self.control_mode == 1:
            self._move_xy(0, -steps * 12)
        elif self.control_mode == 2:
            self.elevation.setValue(
                self.elevation.value() + steps * max(self.scene["span"] / 80.0, 2.0))
        elif self.control_mode == 3:
            self.fov.setValue(float(np.clip(self.fov.value() - steps * 2.0, 20.0, 90.0)))
        else:
            self.pitch.setValue(float(np.clip(self.pitch.value() - steps * 1.5, 5.0, 85.0)))

    def _move_xy(self, dx, dy):
        heading = math.radians(self.heading.value())
        right = np.array([math.cos(heading), -math.sin(heading)])
        forward = np.array([math.sin(heading), math.cos(heading)])
        scale = max(self.scene["span"] / 400.0, 1.0)
        move = (-dx * right + dy * forward) * scale
        self._updating = True
        self.easting.setValue(self.easting.value() + move[0])
        self.northing.setValue(self.northing.value() + move[1])
        self._updating = False
        self.on_camera_edited()

    def schedule_preview(self):
        if self._use_gl:
            self.render_preview()
            return
        self.preview_timer.start()

    def render_preview(self):
        if self.scene is None or self.eye is None:
            return
        if self._use_gl:
            self.gl_preview.set_camera(self.eye, self.aim, self.fov.value())
            return
        size = (min(960, max(320, self.cpu_preview.width())),
                min(540, max(180, self.cpu_preview.height())))
        self.preview_worker.submit(self.scene, self.eye, self.aim, size, self.fov.value())

    def on_preview(self, frame):
        if not self._use_gl:
            self.cpu_preview.show_frame(frame, smooth=True)

    def on_preview_failed(self, message):
        self.status.setText(message.splitlines()[0])

    def refresh_shots(self):
        self.shot_list.blockSignals(True)
        self.shot_list.clear()
        for index, shot in enumerate(self.shots, 1):
            self.shot_list.addItem(
                f"{index}.  {shot['elevation']:.0f} m   {shot['heading']:.0f}°   {shot['pitch']:.0f}°")
        self.shot_list.blockSignals(False)
        self.refresh_path_map()

    def on_scene_kind_changed(self):
        kind = self.scene_combo.currentData()
        notes = {
            "overview": "A high circle around the whole survey, looking inward.",
            "lowfly": "A low pass along the long axis of the survey, looking ahead.",
            "surveyor": "A mapping pass that looks down along the survey.",
            "dramatic": "A high start, a low pass, then a pull-back.",
            "blimp": "A slow high drift, looking nearly straight down.",
            "feature": "Fly past the features placed on the Maps tab.",
        }
        self.scene_help.setText(notes.get(kind, "Choose a scene, then build it."))
        self.feature_list.setVisible(kind == "feature")
        if kind == "feature":
            self.refresh_features()

    def refresh_features(self):
        from pit_map import load_pits
        self.feature_list.clear()
        folder = self.run_folder()
        for feature in load_pits(folder) if folder.is_dir() else []:
            item = QListWidgetItem(f"{feature.get('name', 'Feature')}  ({feature.get('kind', 'feature')})")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            item.setData(Qt.UserRole, feature)
            self.feature_list.addItem(item)

    def selected_features(self):
        chosen = []
        for row in range(self.feature_list.count()):
            item = self.feature_list.item(row)
            if item.checkState() == Qt.Checked:
                chosen.append(item.data(Qt.UserRole))
        return chosen

    def build_scene(self):
        if self.scene is None:
            return
        if self.shots:
            reply = QMessageBox.question(
                self, "Replace shots",
                "Replace the current shots with this ready-made scene?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if reply != QMessageBox.Yes:
                return
        from flythrough import cinematic_shots, save_path
        kind = self.scene_combo.currentData()
        try:
            shots = cinematic_shots(
                self.scene, kind, self.selected_features() if kind == "feature" else None)
        except ValueError as error:
            QMessageBox.information(self, "Could not build the scene", str(error))
            return
        self.shots = shots
        if kind in ("overview", "blimp"):
            self.seconds.setValue(28)
        elif kind == "feature":
            self.seconds.setValue(min(60, max(16, 8 + 4 * len(shots))))
        else:
            self.seconds.setValue(24)
        self.refresh_shots()
        self.shot_list.setCurrentRow(0)
        save_path(self.scene["run"], self.shots, self.filled_check.isChecked(),
                  self.landscape_check.isChecked(), self.seconds.value(),
                  include_dem=self.dem_movie_check.isChecked())
        self.status.setText(f"{self.scene_combo.currentText()} scene ready with {len(self.shots)} shots.")

    def load_path_map(self):
        rgb, bounds = _ortho_preview(self.run_folder(), self.filled_check.isChecked())
        self.path_map.set_ortho(rgb, bounds)
        self.refresh_path_map()

    def refresh_path_map(self):
        if self.scene is None:
            return
        path_xyz = None
        if len(self.shots) >= 1:
            from flythrough import path_from_shots
            eyes, _aims, _fovs = path_from_shots(self.shots, self.scene, max(16, len(self.shots) * 8))
            path_xyz = [(float(eye[0] + self.scene["west"]),
                         float(eye[1] + self.scene["south"]),
                         float(eye[2]))
                        for eye in eyes]
        current = self.shot_list.currentRow()
        features = self.selected_features() if self.scene_combo.currentData() == "feature" else []
        if not features:
            from pit_map import load_pits
            features = load_pits(self.run_folder())
        live = self.current_shot() if self.scene is not None else None
        self.path_map.show_path(self.shots, path_xyz, features, current if current >= 0 else None, live)

    def add_shot(self):
        if self.scene is None:
            return
        self.shots.append(self.current_shot())
        self.refresh_shots()
        self.shot_list.setCurrentRow(len(self.shots) - 1)
        from flythrough import save_path
        save_path(self.scene["run"], self.shots, self.filled_check.isChecked(),
                  self.landscape_check.isChecked(), self.seconds.value(),
                  include_dem=self.dem_movie_check.isChecked())
        self.refresh_path_map()
        self.status.setText(f"{len(self.shots)} shots saved.")

    def remove_shot(self):
        row = self.shot_list.currentRow()
        if 0 <= row < len(self.shots):
            del self.shots[row]
            self.refresh_shots()
            if self.scene is not None:
                from flythrough import save_path
                save_path(self.scene["run"], self.shots, self.filled_check.isChecked(),
                          self.landscape_check.isChecked(), self.seconds.value(),
                          include_dem=self.dem_movie_check.isChecked())
                self.refresh_path_map()

    def goto_shot(self, row):
        if 0 <= row < len(self.shots):
            self.apply_shot(self.shots[row])
            self.refresh_path_map()

    def preview_path(self):
        if self.scene is None:
            return
        if len(self.shots) < 1:
            QMessageBox.information(self, "No shots", "Add at least one camera shot.")
            return
        from flythrough import path_from_shots
        eyes, aims, fovs = path_from_shots(self.shots, self.scene, max(8, len(self.shots) * 4))
        self._path_frames = list(zip(eyes, aims, fovs))
        self._path_index = 0
        self._play_next_path_frame()

    def _play_next_path_frame(self):
        if not getattr(self, "_path_frames", None):
            return
        if self._path_index >= len(self._path_frames):
            self.status.setText("Path preview finished.")
            return
        self.eye, self.aim, fov = self._path_frames[self._path_index]
        self._updating = True
        self.fov.setValue(float(fov))
        self._updating = False
        self._path_index += 1
        self.render_preview()
        QTimer.singleShot(180, self._play_next_path_frame)

    def make_movie(self):
        self._start_movie(high=False)

    def export_high(self):
        self._start_movie(high=True)

    def _start_movie(self, high=False):
        if self.busy():
            self.worker.stop()
            self.movie_btn.setEnabled(False)
            self.high_btn.setEnabled(False)
            self.status.setText("Stopping the movie...")
            return
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        if len(self.shots) < 2:
            QMessageBox.information(self, "Need more shots", "Add at least two camera shots.")
            return
        if high:
            self.high_btn.setText("Stop export")
            self.status.setText("Exporting the highest-resolution 8K movie...")
        else:
            self.movie_btn.setText("Stop movie")
            self.status.setText("Making the fly-through movie...")
        self.worker = MovieWorker(folder, self.shots, self.filled_check.isChecked(),
                                  self.landscape_check.isChecked(), self.seconds.value(),
                                  high=high, include_dem=self.dem_movie_check.isChecked())
        self._hold_thread(self.worker)
        self.worker.log_message.connect(self.log_message.emit)
        self.worker.progress_updated.connect(self.progress_updated.emit)
        self.worker.finished_ok.connect(self.on_movie_done)
        self.worker.stopped.connect(self.on_movie_stopped)
        self.worker.failed.connect(self.on_movie_failed)
        self.worker.start()

    def on_movie_done(self, written):
        self.movie_btn.setText("Make movie")
        self.high_btn.setText("Export highest resolution")
        self.movie_btn.setEnabled(True)
        self.high_btn.setEnabled(True)
        self.play_btn.setEnabled(True)
        folder = Path(written[0]).parent if written else self.run_folder() / "products"
        names = ", ".join(Path(path).name for path in written)
        self.status.setText(f"Movie ready: {names}" if names else f"Movie ready in {folder}")
        self.play_dem_btn.setEnabled(any((folder / name).exists() for name in (
            "flythrough_dem_high.mp4", "flythrough_dem.mp4")))
        self.log_message.emit("Fly-through movie finished")
        self.progress_updated.emit(-1, "")
        if self.main_window and hasattr(self.main_window, "maps_tab"):
            self.main_window.maps_tab.reload_maps()

    def on_movie_stopped(self):
        self.movie_btn.setText("Make movie")
        self.high_btn.setText("Export highest resolution")
        self.movie_btn.setEnabled(True)
        self.high_btn.setEnabled(True)
        self.status.setText("Movie stopped.")
        self.progress_updated.emit(-1, "")

    def on_movie_failed(self, message):
        self.movie_btn.setText("Make movie")
        self.high_btn.setText("Export highest resolution")
        self.movie_btn.setEnabled(True)
        self.high_btn.setEnabled(True)
        self.status.setText(message.splitlines()[0])
        self.progress_updated.emit(-1, "")
        QMessageBox.critical(self, "Movie failed", message)

    def play_movie(self):
        products = self.run_folder() / "products"
        self._play_newest((
            products / "flythrough_orthomosaic_high.mp4",
            products / "flythrough_orthomosaic.mp4",
        ))

    def play_dem_movie(self):
        products = self.run_folder() / "products"
        self._play_newest((
            products / "flythrough_dem_high.mp4",
            products / "flythrough_dem.mp4",
        ))

    def _play_newest(self, candidates):
        existing = [path for path in candidates if path.exists()]
        if existing:
            newest = max(existing, key=lambda path: path.stat().st_mtime)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(newest)))

    def shutdown(self):
        self.preview_timer.stop()
        self.gl_preview.cleanup_gl()
        for worker in list(self._live_threads):
            if hasattr(worker, "stop"):
                worker.stop()
            if worker.isRunning():
                worker.wait(60000)

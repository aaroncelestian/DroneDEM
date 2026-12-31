#!/usr/bin/env python3
"""Fly-through tab: fly the automatic path or your own camera shots, then make a movie."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QElapsedTimer, QEvent, QPointF, Qt, QMutex, QThread, QTimer, QUrl, QWaitCondition, Signal
from PySide6.QtGui import (QColor, QDesktopServices, QImage, QKeySequence, QPainter, QPen,
                           QPixmap, QPolygonF, QShortcut)
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QButtonGroup, QCheckBox, QComboBox,
                               QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMenu,
                               QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
                               QSplitter, QStyledItemDelegate, QTableWidget, QTableWidgetItem,
                               QToolButton, QVBoxLayout, QWidget)

import reconstruction_runner as runner
from flythrough_gl import TerrainGLView
from gui_support import match_fields, BUTTON_SPACING, BUTTON_STYLE, existing_run, make_primary, run_slug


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

    def submit(self, scene, eye, aim, size, fov, bank=0.0):
        self._mutex.lock()
        self._job = (scene, np.asarray(eye, np.float64), np.asarray(aim, np.float64),
                     size, float(fov), float(bank))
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
            scene, eye, aim, size, fov, bank = self._job
            self._job = None
            self._mutex.unlock()
            try:
                frame = render_scene(scene, eye, aim, size, fov=fov, bank=bank)
                self.finished_ok.emit(frame)
            except Exception as error:
                self.failed.emit(str(error) or type(error).__name__)


class MovieWorker(QThread):
    log_message = Signal(str)
    progress_updated = Signal(int, str)
    finished_ok = Signal(list)
    stopped = Signal()
    failed = Signal(str)

    def __init__(self, run, shots, filled, landscape, seconds, high=False, include_dem=True,
                 auto=False, auto_bank=True, overlays=None, facts=None):
        super().__init__()
        self.overlays = overlays
        self.facts = facts or {}
        self.folder = Path(run)
        self.shots = list(shots)
        self.auto = auto
        self.auto_bank = auto_bank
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
            from flythrough import (HIGH_SIZE, MOVIE_SIZE, Stopped, build_flythrough,
                                    overlay_settings, save_path)
            save_path(self.folder, self.shots, self.filled, self.landscape, self.seconds,
                      include_dem=self.include_dem, auto=self.auto, auto_bank=self.auto_bank,
                      overlays=self.overlays)
            overlays = overlay_settings(self.overlays)
            overlays["text"] = {**self.facts, **overlays["text"]}
            written = build_flythrough(
                self.folder, seconds=self.seconds, size=HIGH_SIZE if self.high else MOVIE_SIZE,
                log=self.log_message.emit, progress=self.progress_updated.emit,
                should_stop=lambda: self.should_stop, filled=self.filled,
                landscape=self.landscape, shots=[] if self.auto else self.shots, high=self.high,
                include_dem=self.include_dem, auto_bank=self.auto_bank, overlays=overlays)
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
        self.setMinimumSize(360, 200)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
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
        if key in (Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4, Qt.Key_5):
            self.mode_key.emit(int(event.text() or (key - Qt.Key_0)))
            return
        super().keyPressEvent(event)


class PathMapView(QLabel):
    """Oblique orthomosaic view of the 3D flight path and camera headings."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(200, 120)
        # The pixmap fills the widget, so it must not set the widget's size.
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setStyleSheet("background: #1c2228; color: #d7dee6;")
        self.setText("The 3D flight path will appear here on the ortho.")
        self.setCursor(Qt.OpenHandCursor)
        self._rgb = None
        self._bounds = None
        self._scene = None
        self._draw = None
        self._terrain = None
        self._terrain_key = None
        self._project = None
        self._yaw = 18.0
        self._tilt = 34.0
        self._press = None
        self._mesh = None
        self._mesh_key = None
        self.hold_fit = False  # keep the framing still while a preview plays

    def set_ortho(self, rgb, bounds):
        if rgb is None:
            self._rgb = None
            self._bounds = None
            self._terrain = None
            self.setText("No ortho is available for the path map.")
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
        self._yaw = (self._yaw - delta.x() * 0.35) % 360.0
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
            # Farther ground and higher points both sit higher on screen.
            rotated.append((x, -y * math.cos(tilt) - z * math.sin(tilt), y))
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
            sy = (-y * math.cos(tilt) - z * math.sin(tilt)) * scale + oy
            return QPointF(sx, sy), y

        return project

    def _fit_key(self, shots, path_xyz, live):
        if self.hold_fit and self._terrain_key is not None:
            return self._terrain_key[-1]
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
        painter.drawText(10, 18, "3D path  ·  drag to rotate")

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
        bank = math.radians(float(shot.get("bank", 0.0)))
        if abs(bank) > 0.01:
            # A short wing shows which way the camera leans.
            wing = reach * 0.6
            de = math.cos(heading) * wing * math.cos(bank)
            dn = -math.sin(heading) * wing * math.cos(bank)
            dz = -wing * math.sin(bank)
            painter.drawLine(project(easting - de, northing - dn, z - dz)[0],
                             project(easting + de, northing + dn, z + dz)[0])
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


MODE_HINTS = {
    1: "Drag to move the camera across the map. Scroll to nudge forward or back.",
    2: "Drag up or down, or scroll, to change elevation.",
    3: "Drag or scroll to zoom in or widen the view.",
    4: "Drag to change camera direction. Scroll to change pitch.",
    5: "Drag left or right, or scroll, to bank the camera into a turn.",
}

AUTO_NOTE = ("One flight planned from the shape and slope of the survey. It opens on the "
             "whole area, sweeps low along its length, then pulls back out.")
AUTO_HINT = "Automatic flight. Click Preview to watch it, or choose Manual to place your own shots."

TAB_STYLE = BUTTON_STYLE + """
QLabel#sectionTitle { font-weight: 600; color: #2b333b; }
QLabel#muted, QLabel#fieldLabel { color: #6b747d; }
QLabel#fieldLabel { font-size: 11px; }
QFrame#divider { background-color: #d5d9dd; border: none; }
QScrollArea#flySide, QWidget#flySideBody { background: transparent; border: none; }
QToolButton#modeButton {
    border: 1px solid #c9ced3; background: #f4f5f6; color: #2b333b;
    padding: 0 10px; margin: 0; min-height: 28px; max-height: 28px; font-size: 13px;
}
QToolButton#modeButton:hover { background: #e9ecef; }
QToolButton#modeButton:checked { background: #2f6fb3; border-color: #2f6fb3; color: white; }
QToolButton#modeButton:disabled { color: #a0a6ac; }
QToolButton#modeButton:checked:disabled { background: #9fb8d3; border-color: #9fb8d3; }
QToolButton#modeButton[edge="left"] { border-top-left-radius: 5px; border-bottom-left-radius: 5px; }
QToolButton#modeButton[edge="right"] { border-top-right-radius: 5px; border-bottom-right-radius: 5px; }
QToolButton#flatToggle { border: none; background: transparent; color: #2b333b;
                         padding: 3px 2px; font-size: 13px; }
QToolButton#flatToggle:hover { color: #2f6fb3; }
QSplitter::handle { background: #e3e6e9; }
QToolButton#flatToggle:disabled { color: #b4b9be; }
"""


def _section(title):
    label = QLabel(title)
    label.setObjectName("sectionTitle")
    return label


def _divider():
    line = QFrame()
    line.setObjectName("divider")
    line.setFixedHeight(1)
    return line


class _Toggle(QToolButton):
    """A flat button that shows or hides a group of controls."""

    def __init__(self, text):
        super().__init__()
        self.setObjectName("flatToggle")
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.set_label(text)
        self.toggled.connect(lambda _on: self.set_label(self._label))

    def set_label(self, text):
        self._label = text
        self.setText(f"{'▾' if self.isChecked() else '▸'}  {text}")


# key, label, low, high, suffix
CAMERA_FIELDS = (
    ("latitude", "Latitude", -90, 90, "°"),
    ("longitude", "Longitude", -180, 180, "°"),
    ("elevation", "Elevation", -500, 9000, " m"),
    ("heading", "Heading", 0, 359.9, "°"),
    ("pitch", "Pitch", 5, 85, "°"),
    ("bank", "Bank (− left, + right)", -45, 45, "°"),
    ("fov", "Zoom / wide", 20, 90, "°"),
)
FIELD_RANGE = {key: (low, high) for key, _, low, high, _ in CAMERA_FIELDS}
# Shots are stored in survey meters and shown as latitude and longitude.
POSITION_FIELDS = ("latitude", "longitude")
SHOT_KEYS = ("easting", "northing", *(k for k in FIELD_RANGE if k not in POSITION_FIELDS))
FIELD_DEFAULT = {"fov": 58.0, "bank": 0.0}
TABLE_FIELDS = (("elevation", "Height"), ("heading", "Heading"), ("pitch", "Pitch"),
                ("bank", "Bank"))


def _value(shot, key):
    return float(shot.get(key, FIELD_DEFAULT.get(key, 0.0)))


class _Geo:
    """Converts between survey coordinates and latitude/longitude."""

    def __init__(self, crs):
        from pyproj import Transformer
        self.to_geo = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        self.to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    def latlon(self, easting, northing):
        lon, lat = self.to_geo.transform(easting, northing)
        return lat, lon

    def eastnorth(self, lat, lon):
        return self.to_map.transform(lon, lat)


def _between(a, b):
    """A shot halfway between two others."""
    shot = {key: (_value(a, key) + _value(b, key)) / 2 for key in SHOT_KEYS}
    turn = (_value(b, "heading") - _value(a, "heading") + 180) % 360 - 180
    shot["heading"] = (_value(a, "heading") + turn / 2) % 360
    return shot


class _Spin(QDoubleSpinBox):
    """A number box that ignores the scroll wheel until it is clicked."""

    def __init__(self, key, suffix=""):
        super().__init__()
        self.setRange(*FIELD_RANGE[key])
        if key in POSITION_FIELDS:
            self.setDecimals(6)
            self.setSingleStep(0.00001)  # about a meter
        else:
            self.setDecimals(1)
            self.setSingleStep(1.0)
        self.setSuffix(suffix)
        self.setWrapping(key == "heading")
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _CellEditor(QStyledItemDelegate):
    """Edits one value of a shot inside the shot table."""

    def createEditor(self, parent, option, index):
        editor = _Spin(TABLE_FIELDS[index.column()][0])
        editor.setParent(parent)
        editor.setFrame(False)
        editor.setButtonSymbols(QAbstractSpinBox.NoButtons)
        editor.setAlignment(Qt.AlignCenter)
        return editor

    def setEditorData(self, editor, index):
        editor.setValue(float(index.data(Qt.UserRole)))
        editor.selectAll()

    def updateEditorGeometry(self, editor, option, index):
        editor.setGeometry(option.rect)

    def setModelData(self, editor, model, index):
        editor.interpretText()
        model.setData(index, editor.value(), Qt.EditRole)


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
        self.view_fov = 58.0
        self.view_bank = 0.0
        self.auto = True
        self._manual_shot = None
        self._flight_cache = None
        self._flight = None
        self._map_path = None
        self._features = []
        self._map_tick = 0
        self._geo = None
        self.overlays = None
        self._facts = None
        self._position = (0.0, 0.0)
        self._undo = []
        self._redo = []
        self._last_edit = 0.0
        self._dragging = False
        self._drag_saved = False
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(400)
        self.save_timer.timeout.connect(self._save)
        self.play_clock = QElapsedTimer()
        self.play_timer = QTimer(self)
        self.play_timer.setInterval(33)
        self.play_timer.timeout.connect(self._play_next_path_frame)
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(16)
        self.preview_timer.timeout.connect(self.render_preview)
        self.control_mode = 4
        self._options_run = None
        self.init_ui()
        self.setFocusPolicy(Qt.StrongFocus)

    def init_ui(self):
        self.setStyleSheet(TAB_STYLE)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 6)
        layout.setSpacing(6)

        # One toolbar: camera controls on the left, scene setup tucked away on the right.
        toolbar = QHBoxLayout()
        toolbar.setSpacing(0)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_buttons = []
        labels = ("1  Move", "2  Height", "3  Zoom", "4  Look", "5  Bank")
        for index, label in enumerate(labels, 1):
            button = QToolButton()
            button.setObjectName("modeButton")
            button.setText(label)
            button.setCheckable(True)
            button.setToolTip(f"{MODE_HINTS[index]} Press {index}.")
            if index == 1:
                button.setProperty("edge", "left")
            elif index == len(labels):
                button.setProperty("edge", "right")
            self.mode_group.addButton(button, index)
            self.mode_buttons.append(button)
            toolbar.addWidget(button)
        self.mode_buttons[3].setChecked(True)
        self.mode_group.idClicked.connect(self.set_mode)
        toolbar.addStretch()
        self.setup_toggle = _Toggle("Scene setup")
        self.setup_toggle.setToolTip("Choose the run folder and the maps used in the scene.")
        toolbar.addWidget(self.setup_toggle)
        layout.addLayout(toolbar)

        self.setup_panel = QWidget()
        setup = QHBoxLayout(self.setup_panel)
        setup.setContentsMargins(0, 0, 0, 0)
        setup.setSpacing(BUTTON_SPACING)
        self.run_edit = QLineEdit()
        self.run_edit.setPlaceholderText("Run folder")
        self.run_edit.setMinimumWidth(160)
        self.run_edit.textChanged.connect(self._update_setup_label)
        self.run_edit.returnPressed.connect(self.load_scene)
        setup.addWidget(self.run_edit, 1)
        browse = QPushButton("Browse")
        browse.clicked.connect(self.browse_run)
        setup.addWidget(browse)
        self.filled_check = QCheckBox("Filled maps")
        self.filled_check.setChecked(True)
        self.filled_check.setToolTip(
            "On: gap-filled DEM, and the cleaned ortho if it exists. "
            "Off: the measured DEM and the original ortho.")
        self.landscape_check = QCheckBox("Landscape")
        self.landscape_check.setChecked(True)
        self.landscape_check.setToolTip(
            "Fill the land around the survey with USGS 3DEP elevation and NAIP aerial imagery, "
            "or with files you import. Google Earth imagery cannot be used here.")
        self.import_btn = QPushButton("Import")
        self.import_btn.setToolTip("Use your own elevation and imagery around the survey.")
        self.import_btn.clicked.connect(self.import_landscape)
        self.filled_check.toggled.connect(self.on_options_changed)
        self.landscape_check.toggled.connect(self.on_options_changed)
        setup.addWidget(self.filled_check)
        setup.addWidget(self.landscape_check)
        setup.addWidget(self.import_btn)
        self.load_btn = QPushButton("Load scene")
        self.load_btn.clicked.connect(self.load_scene)
        setup.addWidget(self.load_btn)
        match_fields(self.run_edit, browse, self.import_btn, self.load_btn)
        self.setup_panel.hide()
        self.setup_toggle.toggled.connect(self.setup_panel.setVisible)
        layout.addWidget(self.setup_panel)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(5)
        views = QSplitter(Qt.Vertical)
        views.setChildrenCollapsible(False)
        views.setHandleWidth(5)
        preview_box = QWidget()
        preview_layout = QVBoxLayout(preview_box)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        self.gl_preview = TerrainGLView()
        self.gl_preview.setMinimumSize(360, 200)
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
        views.addWidget(preview_box)
        views.addWidget(self.path_map)
        views.setStretchFactor(0, 3)
        views.setStretchFactor(1, 2)
        views.setSizes([420, 260])
        splitter.addWidget(views)
        self.preview_box = preview_box

        side = QWidget()
        side.setMinimumWidth(270)
        side.setMaximumWidth(420)
        outer = QVBoxLayout(side)
        outer.setContentsMargins(10, 0, 0, 0)
        outer.setSpacing(8)

        scroll = QScrollArea()
        scroll.setObjectName("flySide")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("flySideBody")
        side_layout = QVBoxLayout(body)
        side_layout.setContentsMargins(0, 0, 4, 0)
        side_layout.setSpacing(6)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        self.flight_group = QButtonGroup(self)
        self.flight_group.setExclusive(True)
        flight_row = QHBoxLayout()
        flight_row.setSpacing(0)
        self.auto_btn = QToolButton()
        self.auto_btn.setText("Automatic")
        self.auto_btn.setToolTip(AUTO_NOTE)
        self.manual_btn = QToolButton()
        self.manual_btn.setText("Manual")
        self.manual_btn.setToolTip("Place your own camera shots.")
        for index, (button, edge) in enumerate(((self.auto_btn, "left"), (self.manual_btn, "right"))):
            button.setObjectName("modeButton")
            button.setProperty("edge", edge)
            button.setCheckable(True)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            self.flight_group.addButton(button, index)
            flight_row.addWidget(button, 1)
        self.auto_btn.setChecked(True)
        for button in self.mode_buttons:
            button.hide()
        self.flight_group.idClicked.connect(lambda index: self.set_flight(index == 0))
        side_layout.addLayout(flight_row)

        self.auto_panel = QWidget()
        auto_layout = QVBoxLayout(self.auto_panel)
        auto_layout.setContentsMargins(0, 4, 0, 0)
        auto_layout.setSpacing(8)
        note = QLabel(AUTO_NOTE)
        note.setObjectName("muted")
        note.setWordWrap(True)
        auto_layout.addWidget(note)
        self.auto_preview_btn = QPushButton("Preview")
        self.auto_preview_btn.setToolTip("Fly the automatic path in the preview.")
        self.auto_preview_btn.clicked.connect(self.preview_path)
        auto_layout.addWidget(self.auto_preview_btn)
        auto_layout.addStretch(1)
        side_layout.addWidget(self.auto_panel, 1)

        self.manual_panel = QWidget()
        manual_layout = QVBoxLayout(self.manual_panel)
        manual_layout.setContentsMargins(0, 4, 0, 0)
        manual_layout.setSpacing(6)
        side_layout.addWidget(self.manual_panel, 1)
        self.manual_panel.hide()
        side_layout = manual_layout

        self.shots_title = _section("Shots")
        header = QHBoxLayout()
        header.setSpacing(8)
        header.addWidget(self.shots_title)
        header.addStretch()
        self.up_btn = self._flat("↑", "Move the selected shot earlier.", lambda: self.move_shot(-1))
        self.down_btn = self._flat("↓", "Move the selected shot later.", lambda: self.move_shot(1))
        self.undo_btn = self._flat("Undo", "Undo the last change to the shots.", self.undo)
        for button in (self.up_btn, self.down_btn, self.undo_btn):
            header.addWidget(button)
        side_layout.addLayout(header)
        for keys, action in ((QKeySequence.Undo, self.undo), (QKeySequence.Redo, self.redo)):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)

        self.shot_table = QTableWidget(0, len(TABLE_FIELDS))
        self.shot_table.setHorizontalHeaderLabels([label for _, label in TABLE_FIELDS])
        self.shot_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.shot_table.horizontalHeader().setHighlightSections(False)
        self.shot_table.horizontalHeader().setMinimumSectionSize(40)
        self.shot_table.verticalHeader().setDefaultSectionSize(22)
        self.shot_table.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.shot_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.shot_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.shot_table.setEditTriggers(QAbstractItemView.DoubleClicked
                                        | QAbstractItemView.EditKeyPressed
                                        | QAbstractItemView.AnyKeyPressed)
        self.shot_table.setItemDelegate(_CellEditor(self.shot_table))
        self.shot_table.setShowGrid(False)
        self.shot_table.setAlternatingRowColors(True)
        self.shot_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.shot_table.setToolTip("Click a shot to edit it. Double-click a value to type a new one.")
        self.shot_table.setMinimumHeight(100)
        self.shot_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.shot_table.currentCellChanged.connect(self._on_cell_changed)
        self.shot_table.itemChanged.connect(self._on_item_changed)
        side_layout.addWidget(self.shot_table, 1)
        self.shot_hint = QLabel()
        self.shot_hint.setObjectName("fieldLabel")
        self.shot_hint.setWordWrap(True)
        side_layout.addWidget(self.shot_hint)
        shot_row = QHBoxLayout()
        shot_row.setSpacing(6)
        self.add_btn = QPushButton("Add shot")
        self.add_btn.setToolTip("Add a new shot after the selected one.")
        self.add_btn.clicked.connect(self.add_shot)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.setToolTip("Remove the selected shot.")
        self.remove_btn.clicked.connect(self.remove_shot)
        self.preview_btn = QPushButton("Preview")
        self.preview_btn.setToolTip("Fly the path in the preview.")
        self.preview_btn.clicked.connect(self.preview_path)
        for button in (self.add_btn, self.remove_btn, self.preview_btn):
            button.setProperty("compact", True)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            shot_row.addWidget(button, 1)
        side_layout.addLayout(shot_row)

        side_layout.addWidget(_divider())
        camera_row = QHBoxLayout()
        self.camera_toggle = _Toggle("Camera")
        self.camera_toggle.setStyleSheet("font-weight: 600; padding-left: 0;")
        self.camera_toggle.setToolTip("Type exact camera position, direction, bank and zoom.")
        self.camera_summary = QLabel()
        self.camera_summary.setObjectName("muted")
        self.camera_summary.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        camera_row.addWidget(self.camera_toggle)
        camera_row.addWidget(self.camera_summary, 100)
        side_layout.addLayout(camera_row)

        self.camera_panel = QWidget()
        grid = QGridLayout(self.camera_panel)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(2)
        self.fields = {}
        for index, (key, label, _low, _high, suffix) in enumerate(CAMERA_FIELDS):
            widget = _Spin(key, suffix)
            widget.setKeyboardTracking(False)
            widget.installEventFilter(self)
            widget.lineEdit().installEventFilter(self)
            widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            widget.setMinimumSize(80, 22)
            widget.setValue(FIELD_DEFAULT.get(key, 0.0))
            setattr(self, key, widget)
            self.fields[key] = widget
            row, col = divmod(index, 2)
            caption = QLabel(label)
            caption.setObjectName("fieldLabel")
            grid.addWidget(caption, row * 2, col)
            grid.addWidget(widget, row * 2 + 1, col)
            widget.valueChanged.connect(self.on_position_edited if key in POSITION_FIELDS
                                        else self.on_camera_edited)
            widget.valueChanged.connect(self._update_camera_summary)
        self.bank.setToolTip("Roll the camera sideways. Positive leans right, negative leans left. "
                             "The camera eases smoothly between the bank of each shot.")
        self.camera_panel.hide()
        self.camera_toggle.toggled.connect(self.camera_panel.setVisible)
        self.camera_toggle.toggled.connect(self.camera_summary.setHidden)
        camera_row.addStretch()
        self.camera_toggle.setChecked(True)
        side_layout.addWidget(self.camera_panel)

        # Movie controls stay pinned at the bottom of the panel.
        outer.addWidget(_divider())
        movie_header = QHBoxLayout()
        movie_header.addWidget(_section("Movie"))
        movie_header.addStretch()
        self.overlay_btn = QPushButton("Overlays...")
        self.overlay_btn.setProperty("compact", True)
        self.overlay_btn.setStyleSheet("QPushButton { min-height: 22px; font-size: 12px; }")
        self.overlay_btn.setToolTip("Choose the labels and compass drawn on the movie.")
        self.overlay_btn.clicked.connect(self.choose_overlays)
        movie_header.addWidget(self.overlay_btn)
        outer.addLayout(movie_header)
        movie_row = QHBoxLayout()
        self.seconds = QSpinBox()
        self.seconds.setRange(4, 120)
        self.seconds.setValue(24)
        self.seconds.setSuffix(" s")
        self.seconds.setToolTip("Movie length")
        self.quality = QComboBox()
        self.quality.addItem("1080p", False)
        self.quality.addItem("8K", True)
        self.quality.setToolTip("Movie resolution. 8K is the highest resolution and takes longer.")
        self.bank_check = QCheckBox("Bank into turns")
        self.bank_check.setChecked(True)
        self.bank_check.setToolTip(
            "Lean the camera into each turn, rolling in and out smoothly. "
            "This adds to any bank set on your shots.")
        self.bank_check.toggled.connect(self.on_bank_toggled)
        self.dem_movie_check = QCheckBox("Also export DEM movie")
        self.dem_movie_check.setChecked(True)
        self.dem_movie_check.setToolTip(
            "Write a DEM fly-through with the same camera path, length and resolution.")
        movie_row.addWidget(QLabel("Length"))
        movie_row.addWidget(self.seconds, 1)
        movie_row.addWidget(self.quality, 1)
        outer.addLayout(movie_row)
        outer.addWidget(self.bank_check)
        outer.addWidget(self.dem_movie_check)

        action_row = QHBoxLayout()
        action_row.setSpacing(BUTTON_SPACING)
        self.movie_btn = make_primary(QPushButton("Make movie"))
        self.movie_btn.setToolTip("Write the ortho movie at the chosen resolution.")
        self.movie_btn.clicked.connect(self.make_movie)
        self.play_btn = QPushButton("Play  ▾")
        self.play_btn.setToolTip("Open the newest movie.")
        play_menu = QMenu(self.play_btn)
        self.play_ortho_action = play_menu.addAction("Ortho movie", self.play_movie)
        self.play_dem_action = play_menu.addAction("DEM movie", self.play_dem_movie)
        self.play_btn.setMenu(play_menu)
        action_row.addWidget(self.movie_btn, 1)
        action_row.addWidget(self.play_btn)
        outer.addLayout(action_row)

        splitter.addWidget(side)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([900, 290])
        layout.addWidget(splitter, 1)

        self.status = QLabel("Open a finished reconstruction run.")
        self.status.setObjectName("muted")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout.addWidget(self.status)
        self._update_camera_summary()
        self._set_ready(False)

    def _flat(self, text, tip, action):
        button = QToolButton()
        button.setObjectName("flatToggle")
        button.setText(text)
        button.setToolTip(tip)
        button.setCursor(Qt.PointingHandCursor)
        button.clicked.connect(lambda _=False: action())
        return button

    def _update_setup_label(self, *_):
        text = self.run_edit.text().strip()
        name = Path(text).name if text else ""
        self.setup_toggle.set_label(f"Scene setup: {name}" if name else "Scene setup")
        self.setup_toggle.setToolTip(text or "Choose the run folder and the maps used in the scene.")

    def _update_camera_summary(self, *_):
        text = (f"{self.elevation.value():.0f} m  ·  {self.heading.value():.0f}°  ·  "
                f"{self.pitch.value():.0f}° down")
        if abs(self.bank.value()) >= 0.5:
            text += f"  ·  {self.bank.value():+.0f}° bank"
        self.camera_summary.setText(text)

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
            self.stop_preview()
            self.scene = None
            self.setup_toggle.setChecked(True)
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
        else:
            self.setup_toggle.setChecked(True)

    def _set_ready(self, ready):
        for widget in (self.add_btn, self.remove_btn, self.preview_btn, self.movie_btn,
                       self.quality, self.auto_btn, self.manual_btn, self.auto_preview_btn,
                       self.latitude, self.longitude, self.elevation, self.heading, self.pitch,
                       self.bank, self.fov, self.bank_check, self.dem_movie_check,
                       self.overlay_btn):
            widget.setEnabled(ready)
        for button in self.mode_buttons:
            button.setEnabled(ready and not self.auto)
        self._update_shot_buttons()
        self._update_play(self.run_folder() / "products")

    def _update_play(self, products):
        ortho = any((products / name).exists() for name in (
            "flythrough_orthomosaic_high.mp4", "flythrough_orthomosaic.mp4"))
        dem = any((products / name).exists() for name in (
            "flythrough_dem_high.mp4", "flythrough_dem.mp4"))
        self.play_ortho_action.setEnabled(ortho)
        self.play_dem_action.setEnabled(dem)
        self.play_btn.setEnabled(ortho or dem)

    def busy(self):
        return self.worker is not None and self.worker.isRunning()

    def on_options_changed(self):
        if self.scene is not None:
            self.status.setText("Map options changed. Click Load scene to rebuild the preview.")

    def import_landscape(self):
        if self.busy():
            return
        from flythrough import sources
        folder = self.run_folder()
        found = sources(folder)
        if not (found["dtm"] or found["dsm"]):
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        self.stop_preview(restore=True)
        from gui_dialogs.landscape_dialog import LandscapeDialog
        dialog = LandscapeDialog(folder, self)
        dialog.exec()
        if dialog.changed:
            import landscape
            if landscape.custom_info(folder / "results"):
                self.landscape_check.setChecked(True)
            self.log_message.emit("Surrounding landscape updated")
            self.load_scene()

    def load_scene(self):
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        if self.busy():
            return
        self.stop_preview()
        self._flush()
        self.status.setText("Loading the 3D scene...")
        self.load_btn.setEnabled(False)
        from flythrough import load_path
        saved = load_path(folder)
        if saved and folder != self._options_run:
            # Take the saved map options once per run, so later changes survive a reload.
            for box, key in ((self.filled_check, "filled"), (self.landscape_check, "landscape")):
                box.blockSignals(True)
                box.setChecked(bool(saved.get(key, True)))
                box.blockSignals(False)
        self._options_run = folder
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
        self._flight_cache = None
        self._geo = _Geo(scene["grid"]["crs"])
        from flythrough import default_shot, load_path, overlay_settings
        saved = load_path(scene["run"]) or {}
        self.shots = list(saved.get("shots") or [])
        self.overlays = overlay_settings(saved.get("overlays"))
        self._facts = None
        self._update_overlay_label()
        self.setup_toggle.setChecked(False)
        if saved:
            self.seconds.setValue(int(saved.get("seconds", 24)))
            self.dem_movie_check.setChecked(bool(saved.get("include_dem", True)))
        self.bank_check.blockSignals(True)
        self.bank_check.setChecked(bool(saved.get("auto_bank", True)))
        self.bank_check.blockSignals(False)
        self.path_map.set_scene(scene)
        self._undo, self._redo = [], []
        self.refresh_shots(0)
        self.load_path_map()
        if self._use_gl:
            self.preview_hint.hide()
            self.gl_preview.set_scene(scene)
        self._manual_shot = self.shots[0] if self.shots else default_shot(scene)
        self.auto = True
        self._set_ready(True)
        self.set_flight(bool(saved.get("auto", not self.shots)), save=False)
        kind = "filled" if scene["filled"] else "measured"
        extra = ""
        if scene["landscape"]:
            extra = " with imported landscape" if scene.get("imported") else " with USGS landscape"
        hint = AUTO_HINT if self.auto else MODE_HINTS[self.control_mode]
        self.status.setText(f"Scene ready from {kind} maps{extra}. {hint}")
        self.log_message.emit("Fly-through scene loaded")
        self.progress_updated.emit(-1, "")

    def set_flight(self, auto, save=True):
        """Switch between the automatic flight and the user's own shots."""
        self.stop_preview()
        if not self.auto:
            self._manual_shot = self.current_shot()
        self.auto = bool(auto)
        (self.auto_btn if self.auto else self.manual_btn).setChecked(True)
        self.auto_panel.setVisible(self.auto)
        self.manual_panel.setVisible(not self.auto)
        for button in self.mode_buttons:
            button.setEnabled(self.scene is not None and not self.auto)
            button.setVisible(not self.auto)
        if self.scene is None:
            return
        if self.auto:
            eyes, aims, fovs, banks = self._flight_path()
            self._show_view(eyes[0], aims[0], fovs[0], banks[0])
            self.status.setText(AUTO_HINT)
            self.setFocus()
        else:
            from flythrough import default_shot
            row = self._row()
            self.apply_shot(self.shots[row] if row >= 0
                            else self._manual_shot or default_shot(self.scene))
            self.status.setText(self._hint())
            self.preview.setFocus()
        self.refresh_path_map()
        if save:
            self._save()

    def _flush(self):
        if self.save_timer.isActive():
            self._save()

    def _save(self):
        self.save_timer.stop()
        if self.scene is None:
            return
        from flythrough import save_path
        save_path(self.scene["run"], self.shots, self.filled_check.isChecked(),
                  self.landscape_check.isChecked(), self.seconds.value(),
                  include_dem=self.dem_movie_check.isChecked(), auto=self.auto,
                  auto_bank=self.bank_check.isChecked(), overlays=self.overlays)

    def _survey_facts(self):
        """Project name, drone and date for the loaded run."""
        if self.scene is None:
            return {}
        run = Path(self.scene["run"])
        project = None
        linked = self.project_run()
        if linked is not None and Path(linked).resolve() == run.resolve():
            project = self.main_window.project_tab.get_current_project_path()
        if self._facts is None or self._facts[0] != project:
            from flythrough import survey_facts
            self._facts = (project, survey_facts(run, project))
        return self._facts[1]

    def _update_overlay_label(self):
        count = len(self.overlays["show"]) if self.overlays else 0
        self.overlay_btn.setText(f"Overlays ({count})..." if count else "Overlays (off)...")

    def choose_overlays(self):
        if self.scene is None or self.eye is None:
            return
        self.stop_preview(restore=True)
        from gui_dialogs.overlay_dialog import OverlayDialog
        # Reusing the live view opens the dialog at once.
        backdrop = self.gl_preview.grabFramebuffer() if self._use_gl else None
        dialog = OverlayDialog(self.scene, (self.eye, self.aim, self.view_fov, self.view_bank),
                               self.overlays, self._survey_facts(), self, backdrop)
        if dialog.exec():
            self.overlays = dialog.settings()
            self._update_overlay_label()
            self._save()
            count = len(self.overlays["show"])
            self.status.setText(f"{count} overlay{'' if count == 1 else 's'} will be drawn on the movie."
                                if count else "The movie will have no overlays.")

    def _flight_path(self):
        """The camera path the movie will fly, sampled for the preview."""
        from flythrough import flight_path
        shots = [] if self.auto else self.shots
        auto_bank = self.bank_check.isChecked()
        seconds = float(self.seconds.value())
        key = (id(self.scene), repr(shots), auto_bank, seconds)
        if self._flight_cache is None or self._flight_cache[0] != key:
            self._flight_cache = (key, flight_path(self.scene, 600, shots, auto_bank=auto_bank,
                                                   seconds=seconds))
        return self._flight_cache[1]

    def _show_view(self, eye, aim, fov, bank):
        self.eye, self.aim = eye, aim
        self.view_fov, self.view_bank = float(fov), float(bank)
        self.schedule_preview()

    def on_bank_toggled(self, _on):
        if self.scene is None:
            return
        self.stop_preview(restore=True)
        self._save()

    def on_scene_failed(self, message):
        self.load_btn.setEnabled(True)
        self.setup_toggle.setChecked(True)
        self.status.setText(message.splitlines()[0])
        self.progress_updated.emit(-1, "")
        QMessageBox.critical(self, "Could not load the scene", message)

    def on_scene_finished(self):
        self.load_btn.setEnabled(True)
        if self.scene is None and not self.busy():
            if self.status.text() == "Loading the 3D scene...":
                self.status.setText("The 3D scene did not load. Click Load scene to try again.")

    def current_shot(self):
        shot = {"easting": self._position[0], "northing": self._position[1]}
        shot.update((key, self.fields[key].value()) for key in SHOT_KEYS[2:])
        return shot

    def _set_position(self, easting, northing):
        self._position = (float(easting), float(northing))
        if self._geo is not None:
            lat, lon = self._geo.latlon(*self._position)
            self.latitude.setValue(lat)
            self.longitude.setValue(lon)

    def on_position_edited(self):
        if self._updating or self._geo is None:
            return
        easting, northing = self._geo.eastnorth(self.latitude.value(), self.longitude.value())
        if math.isfinite(easting) and math.isfinite(northing):
            self._position = (float(easting), float(northing))
            self.on_camera_edited()

    def apply_shot(self, shot):
        from flythrough import camera_from_shot
        self._updating = True
        self._set_position(shot["easting"], shot["northing"])
        for key in SHOT_KEYS[2:]:
            value = _value(shot, key)
            self.fields[key].setValue(value % 360.0 if key == "heading" else value)
        self._updating = False
        if self.scene is not None:
            eye, aim = camera_from_shot(shot, self.scene)
            self._show_view(eye, aim, self.fov.value(), self.bank.value())

    def on_camera_edited(self):
        if self._updating or self.scene is None or self.auto:
            return
        self.stop_preview()
        from flythrough import camera_from_shot
        shot = self.current_shot()
        row = self._row()
        if row >= 0:
            # Camera changes go straight into the selected shot.
            now = time.monotonic()
            fresh = not self._drag_saved if self._dragging else now - self._last_edit > 1.0
            if fresh:
                self._remember()
            self._drag_saved = self._dragging
            self._last_edit = now
            self.shots[row] = shot
            self._fill_row(row)
            self.save_timer.start()
        eye, aim = camera_from_shot(shot, self.scene)
        self._show_view(eye, aim, shot["fov"], shot["bank"])
        self.refresh_path_map()

    def _hint(self):
        row = self._row()
        hint = MODE_HINTS[self.control_mode]
        return f"Editing shot {row + 1}. {hint}" if row >= 0 else hint

    def set_mode(self, mode):
        mode = int(mode)
        if mode not in MODE_HINTS or self.auto:
            return
        self.control_mode = mode
        self.mode_buttons[mode - 1].setChecked(True)
        self.status.setText(self._hint())
        self.preview.setFocus()

    def eventFilter(self, watched, event):
        # Let undo and redo reach the shot history from inside a camera field.
        if event.type() == QEvent.ShortcutOverride and (
                event.matches(QKeySequence.Undo) or event.matches(QKeySequence.Redo)):
            event.ignore()
            return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event):
        focused = self.focusWidget()
        typing = isinstance(focused, (QDoubleSpinBox, QSpinBox, QLineEdit))
        if focused is self.shot_table and event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.remove_shot()
            return
        if not typing and event.key() in (Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4, Qt.Key_5):
            self.set_mode(int(event.text() or (event.key() - Qt.Key_0)))
            return
        super().keyPressEvent(event)

    def on_preview_pressed(self):
        self.preview.setFocus()
        if not self.auto:
            self.stop_preview(restore=True)
            self._dragging = True
            self._drag_saved = False
            self.path_map.hold_fit = True

    def on_preview_released(self):
        if self._dragging:
            self._dragging = False
            self._last_edit = 0.0
            self.path_map.hold_fit = self._flight is not None
            if self._drag_saved:
                self._flush()
                self.refresh_path_map()

    def on_drag(self, dx, dy):
        if self.scene is None or self.auto:
            return
        if self.control_mode == 1:
            self._move_xy(dx, dy)
        elif self.control_mode == 2:
            self.elevation.setValue(self.elevation.value() - dy * max(self.scene["span"] / 500.0, 0.4))
        elif self.control_mode == 3:
            self.fov.setValue(float(np.clip(self.fov.value() + dy * 0.08, 20.0, 90.0)))
        elif self.control_mode == 5:
            self.bank.setValue(self.bank.value() + dx * 0.15)
        else:
            self._updating = True
            self.heading.setValue((self.heading.value() + dx * 0.25) % 360.0)
            self.pitch.setValue(float(np.clip(self.pitch.value() + dy * 0.2, 5.0, 85.0)))
            self._updating = False
            self.on_camera_edited()

    def on_wheel(self, steps):
        if self.scene is None or self.auto:
            return
        if self.control_mode == 1:
            self._move_xy(0, -steps * 12)
        elif self.control_mode == 2:
            self.elevation.setValue(
                self.elevation.value() + steps * max(self.scene["span"] / 80.0, 2.0))
        elif self.control_mode == 3:
            self.fov.setValue(float(np.clip(self.fov.value() - steps * 2.0, 20.0, 90.0)))
        elif self.control_mode == 5:
            self.bank.setValue(self.bank.value() + steps * 1.5)
        else:
            self.pitch.setValue(float(np.clip(self.pitch.value() - steps * 1.5, 5.0, 85.0)))

    def _move_xy(self, dx, dy):
        heading = math.radians(self.heading.value())
        right = np.array([math.cos(heading), -math.sin(heading)])
        forward = np.array([math.sin(heading), math.cos(heading)])
        scale = max(self.scene["span"] / 400.0, 1.0)
        move = (-dx * right + dy * forward) * scale
        self._updating = True
        self._set_position(self._position[0] + move[0], self._position[1] + move[1])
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
            self.gl_preview.set_camera(self.eye, self.aim, self.view_fov, self.view_bank)
            return
        size = (min(960, max(320, self.cpu_preview.width())),
                min(540, max(180, self.cpu_preview.height())))
        self.preview_worker.submit(self.scene, self.eye, self.aim, size, self.view_fov, self.view_bank)

    def on_preview(self, frame):
        if not self._use_gl:
            self.cpu_preview.show_frame(frame, smooth=True)

    def on_preview_failed(self, message):
        self.status.setText(message.splitlines()[0])

    def _row(self):
        row = self.shot_table.currentRow()
        return row if 0 <= row < len(self.shots) else -1

    def _fill_row(self, row):
        blocked = self.shot_table.blockSignals(True)
        for col, (key, _) in enumerate(TABLE_FIELDS):
            value = _value(self.shots[row], key)
            item = self.shot_table.item(row, col)
            if item is None:
                item = QTableWidgetItem()
                item.setTextAlignment(Qt.AlignCenter)
                self.shot_table.setItem(row, col, item)
            if key == "elevation":
                text = f"{value:.0f} m"
            elif key == "bank":
                text = f"{value:+.0f}°" if abs(value) >= 0.5 else "0°"
            else:
                text = f"{value:.0f}°"
            item.setData(Qt.UserRole, value)
            item.setText(text)
        self.shot_table.blockSignals(blocked)

    def refresh_shots(self, select=None):
        """Redraw the shot table and select a row."""
        row = self.shot_table.currentRow() if select is None else select
        col = max(0, self.shot_table.currentColumn())
        self.shot_table.blockSignals(True)
        self.shot_table.clearContents()
        self.shot_table.setRowCount(len(self.shots))
        for index in range(len(self.shots)):
            self._fill_row(index)
        if self.shots:
            self.shot_table.setCurrentCell(min(max(row, 0), len(self.shots) - 1), col)
        self.shot_table.blockSignals(False)
        self.shots_title.setText(f"Shots ({len(self.shots)})" if self.shots else "Shots")
        self._update_shot_buttons()
        self.refresh_path_map()

    def _update_shot_buttons(self):
        row = self._row() if self.scene is not None else -1
        self.remove_btn.setEnabled(row >= 0)
        self.up_btn.setEnabled(row > 0)
        self.down_btn.setEnabled(0 <= row < len(self.shots) - 1)
        self.undo_btn.setEnabled(self.scene is not None and bool(self._undo))
        self.camera_toggle.set_label(f"Edit shot {row + 1}" if row >= 0 else "Camera")
        self.shot_hint.setText(
            "Double-click a value to type it in."
            if self.shots else "Place the camera, then click Add shot.")

    def load_path_map(self):
        from pit_map import load_pits
        rgb, bounds = _ortho_preview(self.run_folder(), self.filled_check.isChecked())
        self.path_map.set_ortho(rgb, bounds)
        self._features = load_pits(self.run_folder())
        self.refresh_path_map()

    def refresh_path_map(self):
        if self.scene is None:
            return
        self._map_path = None
        if self.auto or self.shots:
            eyes = self._flight_path()[0]
            west, south = self.scene["west"], self.scene["south"]
            self._map_path = [(float(x + west), float(y + south), float(z))
                              for x, y, z in eyes[np.linspace(0, len(eyes) - 1, 120).astype(int)]]
        if self.auto:
            from flythrough import shot_from_camera
            live = None
            if self.eye is not None:
                live = shot_from_camera(self.eye, self.aim, self.scene, self.view_fov, self.view_bank)
        else:
            live = None if self._row() >= 0 else self.current_shot()
        self._draw_path_map(live)

    def _draw_path_map(self, live):
        current = self.shot_table.currentRow()
        self.path_map.show_path([] if self.auto else self.shots, self._map_path, self._features,
                                current if current >= 0 else None, live)

    def _snapshot(self):
        return [dict(shot) for shot in self.shots], self._row()

    def _remember(self):
        self._undo.append(self._snapshot())
        del self._undo[:-100]
        self._redo = []
        self._last_edit = 0.0
        self.undo_btn.setEnabled(True)

    def _commit(self, row, message):
        """Show and save a changed shot list."""
        self._last_edit = 0.0
        self.refresh_shots(row)
        if self._row() >= 0:
            self.apply_shot(self.shots[self._row()])
        self._save()
        self.status.setText(message)

    def _step_history(self, source, target, message):
        if self.scene is None or self.auto or not source:
            return
        self.stop_preview()
        target.append(self._snapshot())
        self.shots, row = source.pop()
        self._commit(row, message)

    def undo(self):
        self._step_history(self._undo, self._redo, "Change undone.")

    def redo(self):
        self._step_history(self._redo, self._undo, "Change redone.")

    def add_shot(self):
        if self.scene is None:
            return
        self.stop_preview(restore=True)
        row = self._row()
        self._remember()
        if row < 0:
            self.shots.append(self.current_shot())
            self._commit(len(self.shots) - 1, "Shot 1 added. Click Add shot again for the next one.")
        elif row < len(self.shots) - 1:
            self.shots.insert(row + 1, _between(self.shots[row], self.shots[row + 1]))
            self._commit(row + 1, f"Shot {row + 2} added between its neighbours. "
                                  "Move the camera to adjust it.")
        else:
            self.shots.append(dict(self.shots[row]))
            self._commit(row + 1, f"Shot {row + 2} added here. Move the camera to place it.")

    def remove_shot(self):
        row = self._row()
        if self.scene is None or row < 0:
            return
        self.stop_preview(restore=True)
        self._remember()
        del self.shots[row]
        self._commit(min(row, len(self.shots) - 1), f"Shot {row + 1} removed.")

    def move_shot(self, step):
        row = self._row()
        other = row + step
        if self.scene is None or row < 0 or not 0 <= other < len(self.shots):
            return
        self.stop_preview(restore=True)
        self._remember()
        self.shots[row], self.shots[other] = self.shots[other], self.shots[row]
        self._commit(other, f"Shot {row + 1} moved to position {other + 1}.")

    def _on_cell_changed(self, row, _col, old_row, _old_col):
        if row != old_row:
            self.goto_shot(row)

    def _on_item_changed(self, item):
        row, key = item.row(), TABLE_FIELDS[item.column()][0]
        try:
            value = float(item.text())
        except ValueError:
            self._fill_row(row)
            return
        if abs(value - _value(self.shots[row], key)) < 0.05:
            self._fill_row(row)
            return
        self.stop_preview()
        self._remember()
        self.shots[row] = {**self.shots[row], key: value}
        self._fill_row(row)
        self.apply_shot(self.shots[row])
        self.refresh_path_map()
        self._save()
        self.status.setText(f"Shot {row + 1} updated.")

    def goto_shot(self, row):
        self._update_shot_buttons()
        if 0 <= row < len(self.shots):
            self.stop_preview()
            self._last_edit = 0.0
            self.apply_shot(self.shots[row])
            self.refresh_path_map()
            self.status.setText(self._hint())

    def preview_path(self):
        if self.scene is None:
            return
        if self._flight is not None:
            self.stop_preview(restore=True)
            self.status.setText("Path preview stopped.")
            return
        if not self.auto and len(self.shots) < 1:
            QMessageBox.information(self, "No shots", "Add at least one camera shot.")
            return
        self._flight = self._flight_path()
        self._flight_ms = self.seconds.value() * 1000.0
        self._map_tick = 0
        self.path_map.hold_fit = True
        for button in (self.preview_btn, self.auto_preview_btn):
            button.setText("Stop")
        self.status.setText("Previewing the flight...")
        self.play_clock.start()
        self.play_timer.start()
        self._play_next_path_frame()

    def stop_preview(self, restore=False):
        if self._flight is None:
            return
        self.play_timer.stop()
        self._flight = None
        self.path_map.hold_fit = False
        for button in (self.preview_btn, self.auto_preview_btn):
            button.setText("Preview")
        if restore and self.scene is not None:
            if self.auto:
                eyes, aims, fovs, banks = self._flight_path()
                self._show_view(eyes[0], aims[0], fovs[0], banks[0])
            else:
                self.apply_shot(self.current_shot())
            self.refresh_path_map()

    def _play_next_path_frame(self):
        if self._flight is None:
            return
        eyes, aims, fovs, banks = self._flight
        share = self.play_clock.elapsed() / self._flight_ms
        if share >= 1.0:
            self.stop_preview(restore=True)
            self.status.setText("Path preview finished.")
            return
        at = share * (len(eyes) - 1)
        i = min(int(at), len(eyes) - 2)
        w = at - i
        eye, aim, fov, bank = (v[i] * (1 - w) + v[i + 1] * w for v in (eyes, aims, fovs, banks))
        self.eye, self.aim = eye, aim
        self.view_fov, self.view_bank = float(fov), float(bank)
        self.render_preview()
        self._map_tick += 1
        if self._map_tick % 3 == 1:
            from flythrough import shot_from_camera
            self._draw_path_map(shot_from_camera(eye, aim, self.scene, fov, bank))

    def make_movie(self):
        self._start_movie(high=bool(self.quality.currentData()))

    def _movie_controls(self, running):
        self.movie_btn.setText("Stop movie" if running else "Make movie")
        self.movie_btn.setEnabled(True)
        for widget in (self.quality, self.seconds, self.dem_movie_check, self.bank_check,
                       self.overlay_btn,
                       self.auto_btn, self.manual_btn):
            widget.setEnabled(not running)

    def _start_movie(self, high=False):
        if self.busy():
            self.worker.stop()
            self.movie_btn.setEnabled(False)
            self.status.setText("Stopping the movie...")
            return
        folder = self.run_folder()
        if not folder.is_dir():
            QMessageBox.warning(self, "No run", "Choose a finished reconstruction run.")
            return
        if not self.auto and len(self.shots) < 2:
            QMessageBox.information(self, "Need more shots", "Add at least two camera shots.")
            return
        self._flush()
        facts = {}
        if self.scene is not None and Path(self.scene["run"]).resolve() == folder.resolve():
            facts = self._survey_facts()
        self._movie_controls(True)
        self.status.setText("Exporting the highest-resolution 8K movie..." if high
                            else "Making the fly-through movie...")
        self.worker = MovieWorker(folder, self.shots, self.filled_check.isChecked(),
                                  self.landscape_check.isChecked(), self.seconds.value(),
                                  high=high, include_dem=self.dem_movie_check.isChecked(),
                                  auto=self.auto, auto_bank=self.bank_check.isChecked(),
                                  overlays=self.overlays, facts=facts)
        self._hold_thread(self.worker)
        self.worker.log_message.connect(self.log_message.emit)
        self.worker.progress_updated.connect(self.progress_updated.emit)
        self.worker.finished_ok.connect(self.on_movie_done)
        self.worker.stopped.connect(self.on_movie_stopped)
        self.worker.failed.connect(self.on_movie_failed)
        self.worker.start()

    def on_movie_done(self, written):
        self._movie_controls(False)
        folder = Path(written[0]).parent if written else self.run_folder() / "products"
        names = ", ".join(Path(path).name for path in written)
        self.status.setText(f"Movie ready: {names}" if names else f"Movie ready in {folder}")
        self._update_play(folder)
        self.log_message.emit("Fly-through movie finished")
        self.progress_updated.emit(-1, "")

    def on_movie_stopped(self):
        self._movie_controls(False)
        self.status.setText("Movie stopped.")
        self.progress_updated.emit(-1, "")

    def on_movie_failed(self, message):
        self._movie_controls(False)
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
        self._flush()
        self.preview_timer.stop()
        self.play_timer.stop()
        self.gl_preview.cleanup_gl()
        for worker in list(self._live_threads):
            if hasattr(worker, "stop"):
                worker.stop()
            if worker.isRunning():
                worker.wait(60000)

#!/usr/bin/env python3
"""Let the user click features on the map, then write the lat/long figures."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from gui_dialogs.transect_dialog import _hillshade
from gui_support import BUTTON_SPACING, ZoomPanView, make_primary
from pit_map import FEATURE_KINDS, build_pit_map, feature_kind, kind_key, load_pits, next_name


def kind_box(kind="pit"):
    """Feature type chooser that also accepts a typed-in type."""
    box = QComboBox()
    for key, style in FEATURE_KINDS.items():
        box.addItem(style[0], key)
    box.setEditable(True)
    box.setMinimumContentsLength(12)
    box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    box.setInsertPolicy(QComboBox.NoInsert)
    box.setMaxVisibleItems(len(FEATURE_KINDS))
    box.setToolTip("Choose a feature type, or type your own.")
    index = box.findData(kind)
    if index >= 0:
        box.setCurrentIndex(index)
    else:
        box.setEditText(feature_kind(kind)[0])
    return box


def chosen_kind(box):
    return kind_key(box.currentText())


class PitMap(ZoomPanView):
    """Hillshade that reports map coordinates for each click."""

    map_clicked = Signal(float, float)

    def __init__(self):
        super().__init__(clickable=True, placeholder="Open a finished run to place features.")
        self.setMinimumSize(640, 480)
        self.base = None
        self.extent = None
        self.pits = []
        self.clicked.connect(self._on_image_click)

    def load_surface(self, path):
        image, extent = _hillshade(path)
        height, width, _ = image.shape
        qimage = QImage(image.data, width, height, width * 3, QImage.Format_RGB888).copy()
        self.base = QPixmap.fromImage(qimage)
        self.extent = extent
        self.redraw(fit=True)

    def set_pits(self, pits):
        self.pits = list(pits)
        self.redraw()

    def redraw(self, fit=False):
        if self.base is None:
            return
        pixmap = QPixmap(self.base)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        for pit in self.pits:
            color = QColor(feature_kind(pit.get("kind"))[2])
            painter.setPen(QPen(color, 3))
            painter.setBrush(color)
            x, y = self._to_pixel((pit["x"], pit["y"]), pixmap)
            painter.drawEllipse(x - 6, y - 6, 12, 12)
            painter.drawText(x + 8, y - 6, pit["name"])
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


class PitDialog(QDialog):
    """Collect feature locations, then write the latitude/longitude maps."""

    def __init__(self, run, parent=None):
        super().__init__(parent)
        self.run = Path(run)
        self.pits = load_pits(self.run)
        for pit in self.pits:
            pit.setdefault("kind", "pit")
        self.setWindowTitle("Feature map")
        self.resize(1180, 760)
        layout = QVBoxLayout(self)
        self.hint = QLabel(
            "Choose a type and click the map to place a feature. Double-click a name in the "
            "list to rename it. Scroll to zoom and drag to pan.")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)

        row = QHBoxLayout()
        row.addWidget(QLabel("Surface:"))
        self.surface = QComboBox()
        self.surface.addItem("Surface", "dsm_filled")
        self.surface.addItem("Bare ground", "dtm_filled")
        self.surface.currentIndexChanged.connect(self.load_surface)
        row.addWidget(self.surface)
        row.addWidget(QLabel("Type:"))
        self.kind = kind_box()
        self.kind.currentTextChanged.connect(self.update_placeholder)
        row.addWidget(self.kind)
        row.addWidget(QLabel("Name:"))
        self.name_edit = QLineEdit()
        row.addWidget(self.name_edit)
        row.addStretch()
        layout.addLayout(row)

        body = QHBoxLayout()
        self.canvas = PitMap()
        self.canvas.map_clicked.connect(self.on_click)
        body.addWidget(self.canvas, 1)

        side = QVBoxLayout()
        self.list = QTableWidget(0, 2)
        self.list.setHorizontalHeaderLabels(["Name", "Type"])
        self.list.verticalHeader().hide()
        self.list.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.list.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.list.setColumnWidth(1, 150)
        self.list.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.setEditTriggers(QAbstractItemView.DoubleClicked
                                  | QAbstractItemView.EditKeyPressed)
        self.list.setMinimumWidth(340)
        self.list.itemChanged.connect(self.on_renamed)
        side.addWidget(self.list, 1)
        edits = QHBoxLayout()
        edits.setSpacing(BUTTON_SPACING)
        rename = QPushButton("Rename selected")
        rename.clicked.connect(self.rename_selected)
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self.remove_selected)
        edits.addWidget(rename, 1)
        edits.addWidget(remove, 1)
        side.addLayout(edits)
        body.addLayout(side)
        layout.addLayout(body, 1)

        buttons = QHBoxLayout()
        buttons.setSpacing(BUTTON_SPACING)
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        draw = make_primary(QPushButton("Make feature map"))
        draw.clicked.connect(self.draw)
        for button in (rename, remove, cancel, draw):
            button.setAutoDefault(False)
        buttons.addWidget(cancel)
        buttons.addWidget(draw)
        layout.addLayout(buttons)
        self.refresh_list()
        self.load_surface()

    def surface_path(self):
        return self.run / "results" / f"{self.surface.currentData()}.tif"

    def load_surface(self):
        path = self.surface_path()
        if not path.exists():
            self.hint.setText(f"{path.name} is not in this run.")
            return
        self.canvas.load_surface(path)
        self.canvas.set_pits(self.pits)

    def update_placeholder(self, *_):
        self.name_edit.setPlaceholderText(next_name(self.pits, chosen_kind(self.kind)))

    def refresh_list(self):
        self.list.blockSignals(True)
        self.list.setRowCount(0)
        self.list.setRowCount(len(self.pits))
        for row, pit in enumerate(self.pits):
            self.list.setItem(row, 0, QTableWidgetItem(pit["name"]))
            box = kind_box(pit.get("kind", "pit"))
            box.activated.connect(lambda _=0, r=row: self.on_kind_changed(r))
            box.lineEdit().editingFinished.connect(lambda r=row: self.on_kind_changed(r))
            box.installEventFilter(self)
            box.lineEdit().installEventFilter(self)
            self.list.setCellWidget(row, 1, box)
        self.list.blockSignals(False)
        self.canvas.set_pits(self.pits)
        self.update_placeholder()

    def eventFilter(self, watched, event):
        # Using a row's type box selects that row.
        if event.type() == event.Type.FocusIn:
            for row in range(self.list.rowCount()):
                box = self.list.cellWidget(row, 1)
                if box is not None and watched in (box, box.lineEdit()):
                    self.list.selectRow(row)
                    break
        return super().eventFilter(watched, event)

    def on_click(self, easting, northing):
        kind = chosen_kind(self.kind)
        name = self.name_edit.text().strip() or next_name(self.pits, kind)
        self.pits.append({"name": name, "kind": kind, "x": easting, "y": northing})
        self.name_edit.clear()
        self.refresh_list()
        self.list.selectRow(len(self.pits) - 1)

    def rename_selected(self):
        row = self.list.currentRow()
        if row < 0:
            return
        self.list.setCurrentCell(row, 0)
        self.list.editItem(self.list.item(row, 0))

    def on_renamed(self, item):
        if item.column() != 0 or item.row() >= len(self.pits):
            return
        pit = self.pits[item.row()]
        name = item.text().strip()
        if name:
            pit["name"] = name
        if item.text() != pit["name"]:
            item.setText(pit["name"])
        self.canvas.set_pits(self.pits)
        self.update_placeholder()

    def on_kind_changed(self, row):
        box = self.list.cellWidget(row, 1)
        if box is None or row >= len(self.pits):
            return
        pit = self.pits[row]
        old, new = pit.get("kind", "pit"), chosen_kind(box)
        if new == old:
            return
        prefix = feature_kind(old)[1]
        name = pit["name"]
        default = name.startswith(prefix) and name[len(prefix):].isdigit()
        pit["kind"] = new
        if default:
            others = self.pits[:row] + self.pits[row + 1:]
            self.list.item(row, 0).setText(next_name(others, new))
        self.canvas.set_pits(self.pits)
        self.update_placeholder()

    def remove_selected(self):
        row = self.list.currentRow()
        if row < 0:
            return
        del self.pits[row]
        self.refresh_list()

    def draw(self):
        if not self.pits:
            QMessageBox.warning(self, "Feature map", "Click at least one feature on the map first.")
            return
        for row in range(len(self.pits)):
            self.on_kind_changed(row)
        try:
            build_pit_map(self.run, self.pits)
        except Exception as error:
            QMessageBox.critical(self, "Feature map", str(error))
            return
        self.accept()

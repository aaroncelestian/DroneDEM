#!/usr/bin/env python3
"""Import your own elevation and imagery for the land around a fly-through."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
                               QTextBrowser, QVBoxLayout)

from gui_support import match_fields, BUTTON_SPACING, make_primary
import landscape

FILTERS = {
    "elevation": "Elevation models (*.tif *.tiff *.img *.vrt *.asc *.dem);;All files (*)",
    "imagery": "Aerial imagery (*.tif *.tiff *.jp2 *.img *.vrt);;All files (*)",
}
TITLES = {"elevation": "Elevation", "imagery": "Imagery"}

HELP_TEXT = f"""
<h3>Surrounding landscape</h3>
<p>The fly-through can show the land around your drone survey. It uses two layers:</p>
<ul>
<li><b>Elevation</b> gives the land its shape.</li>
<li><b>Imagery</b> is the aerial image draped over that shape.</li>
</ul>
<p>Both are downloaded automatically for each survey. Import your own files to replace
either layer, for example to use a particular lidar survey or to cover a place outside
the United States. Your drone survey stays on top, and its maps are not changed.</p>

<h3>Getting elevation from USGS 3DEP</h3>
<ol>
<li>Open <a href="{landscape.TNM_DOWNLOADER}">The National Map Downloader</a>.</li>
<li>Find your survey on the map and zoom in, or draw a box around it.</li>
<li>Under <b>Elevation Products (3DEP)</b>, tick <b>1 meter DEM</b>. If nothing turns up,
try <b>1/3 arc-second DEM</b>, which is coarser but covers the whole country.</li>
<li>Click <b>Search Products</b>, then download the GeoTIFF files that cover your area.</li>
<li>Here, click <b>Files</b> beside Elevation and choose those files.</li>
</ol>
<p>More about the program: <a href="{landscape.THREEDEP_HOME}">USGS 3D Elevation Program</a>.</p>

<h3>Getting imagery</h3>
<p>3DEP provides elevation only. For aerial imagery, use
<a href="https://earthexplorer.usgs.gov/">USGS EarthExplorer</a> (look under Aerial Imagery
for NAIP) or your state or national mapping agency. Choose GeoTIFF or JPEG 2000.</p>

<h3>Tips</h3>
<ul>
<li>Cover an area about four times as wide as your survey. Gaps are filled from the
automatic download when one is available.</li>
<li>You can choose several tiles at once, or a whole folder. They are joined for you.</li>
<li>Files in any map projection work. Unzip downloads first.</li>
<li>3DEP heights are in meters. Some state and county data uses feet.</li>
<li>Lidar point clouds (.las, .laz) and MrSID images (.sid) must be converted first.</li>
<li><b>Use automatic</b> removes an imported layer and returns to the download.</li>
</ul>
"""


class LandscapeHelp(QDialog):
    """Explains the surrounding layers and where to get them."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Surrounding landscape help")
        self.resize(560, 600)
        layout = QVBoxLayout(self)
        text = QTextBrowser()
        text.setOpenExternalLinks(True)
        text.setHtml(HELP_TEXT)
        layout.addWidget(text)
        row = QHBoxLayout()
        row.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)


class LandscapeWorker(QThread):
    """Imports the chosen layers off the GUI thread."""

    log_message = Signal(str)
    done = Signal(str, str)  # layer, error message ("" on success)

    def __init__(self, results, survey, crs, jobs, units):
        super().__init__()
        self.results, self.survey, self.crs = results, survey, crs
        self.jobs, self.units = jobs, units

    def run(self):
        for kind, files in self.jobs.items():
            try:
                landscape.import_layer(self.results, kind, files, self.survey, self.crs,
                                       units=self.units, log=self.log_message.emit)
                self.done.emit(kind, "")
            except Exception as error:
                self.done.emit(kind, str(error) or type(error).__name__)


class LandscapeDialog(QDialog):
    """Choose elevation and imagery files for the land around a survey."""

    def __init__(self, run, parent=None):
        super().__init__(parent)
        import rasterio
        from flythrough import sources

        self.results = Path(run) / "results"
        found = sources(run)
        with rasterio.open(found["dtm"] or found["dsm"]) as src:
            self.survey, self.crs = tuple(src.bounds), src.crs
        self.worker = None
        self.changed = False
        self.errors = []
        self.chosen = {kind: [] for kind in TITLES}
        self.rows = {}

        self.setWindowTitle("Surrounding landscape")
        self.setMinimumWidth(600)
        layout = QVBoxLayout(self)
        intro = QLabel("Choose your own elevation and imagery for the land around this survey. "
                       "Any layer you leave alone is downloaded automatically.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        for kind, title in TITLES.items():
            box = QGroupBox(title)
            grid = QGridLayout(box)
            current = QLabel()
            current.setWordWrap(True)
            reset = QPushButton("Use automatic")
            reset.setToolTip(f"Remove the imported {kind} and go back to the automatic download.")
            reset.clicked.connect(lambda _=False, k=kind: self.reset(k))
            grid.setHorizontalSpacing(BUTTON_SPACING)
            grid.addWidget(current, 0, 0)
            grid.addWidget(reset, 0, 1, 1, 2)
            edit = QLineEdit()
            edit.setReadOnly(True)
            edit.setPlaceholderText("GeoTIFF elevation model or tiles" if kind == "elevation"
                                    else "GeoTIFF or JPEG 2000 imagery or tiles")
            files = QPushButton("Files")
            files.clicked.connect(lambda _=False, k=kind: self.browse_files(k))
            folder = QPushButton("Folder")
            folder.setToolTip("Use every tile in a folder.")
            folder.clicked.connect(lambda _=False, k=kind: self.browse_folder(k))
            grid.addWidget(edit, 1, 0)
            grid.addWidget(files, 1, 1)
            grid.addWidget(folder, 1, 2)
            match_fields(edit, files, folder, reset)
            grid.setColumnStretch(0, 1)
            if kind == "elevation":
                units_row = QHBoxLayout()
                self.units = QComboBox()
                self.units.addItem("Meters (3DEP)", "m")
                self.units.addItem("Feet", "ft")
                self.units.addItem("US survey feet", "us-ft")
                units_row.addWidget(QLabel("Heights are in"))
                units_row.addWidget(self.units)
                units_row.addStretch()
                units_row.addWidget(_link(landscape.TNM_DOWNLOADER, "Download 3DEP elevation"))
                grid.addLayout(units_row, 2, 0, 1, 3)
            layout.addWidget(box)
            self.rows[kind] = {"box": box, "current": current, "reset": reset, "edit": edit}

        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        buttons = QHBoxLayout()
        buttons.setSpacing(BUTTON_SPACING)
        self.help_btn = QPushButton("Help")
        self.help_btn.setToolTip("How to get and import elevation and imagery.")
        self.help_btn.clicked.connect(self.show_help)
        self.import_btn = make_primary(QPushButton("Import"))
        self.import_btn.setDefault(True)
        self.import_btn.clicked.connect(self.start_import)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.reject)
        buttons.addWidget(self.help_btn)
        buttons.addStretch()
        buttons.addWidget(self.close_btn)
        buttons.addWidget(self.import_btn)
        layout.addLayout(buttons)
        self.refresh()

    def refresh(self):
        busy = self.worker is not None
        stored = landscape.custom_info(self.results)
        for kind, row in self.rows.items():
            row["current"].setText(landscape.describe(self.results, kind))
            row["reset"].setVisible(kind in stored)
            row["box"].setEnabled(not busy)
        self.import_btn.setEnabled(not busy and any(self.chosen.values()))
        self.close_btn.setEnabled(not busy)

    def show_help(self):
        LandscapeHelp(self).exec()

    def choose(self, kind, files):
        self.chosen[kind] = [str(f) for f in files]
        names = [Path(f).name for f in files]
        text = names[0] if len(names) == 1 else (f"{len(names)} files" if names else "")
        self.rows[kind]["edit"].setText(text)
        self.rows[kind]["edit"].setToolTip("\n".join(self.chosen[kind]))
        self.refresh()

    def browse_files(self, kind):
        files, _ = QFileDialog.getOpenFileNames(self, f"Choose {kind} files", "", FILTERS[kind])
        if files:
            self.choose(kind, files)

    def browse_folder(self, kind):
        folder = QFileDialog.getExistingDirectory(self, f"Choose a folder of {kind} tiles")
        if folder:
            self.choose(kind, [folder])

    def reset(self, kind):
        reply = QMessageBox.question(
            self, "Use automatic", f"Remove the imported {kind} and go back to the automatic "
            "download? Your original files are kept.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if reply == QMessageBox.Yes:
            landscape.remove_custom(self.results, kind)
            self.changed = True
            self.status.setText(f"{TITLES[kind]} will be downloaded automatically.")
            self.refresh()

    def start_import(self):
        jobs = {kind: files for kind, files in self.chosen.items() if files}
        if not jobs or self.worker is not None:
            return
        self.errors = []
        self.worker = LandscapeWorker(self.results, self.survey, self.crs, jobs,
                                      self.units.currentData())
        self.worker.log_message.connect(self.status.setText)
        self.worker.done.connect(self.on_layer)
        self.worker.finished.connect(self.on_finished)
        self.status.setText("Importing...")
        self.refresh()
        self.worker.start()

    def on_layer(self, kind, error):
        if error:
            self.errors.append(f"{TITLES[kind]}: {error}")
        else:
            self.changed = True
            self.choose(kind, [])

    def on_finished(self):
        self.worker.wait()
        self.worker.deleteLater()
        self.worker = None
        self.refresh()
        if self.errors:
            self.status.setText("\n".join(self.errors))
            QMessageBox.warning(self, "Import failed", "\n\n".join(self.errors))
        else:
            self.status.setText("Imported. Close this window to see it in the fly-through.")

    def reject(self):
        if self.worker is not None:
            return
        super().reject()


def _link(url, text):
    label = QLabel(f'<a href="{url}">{text}</a>')
    label.setOpenExternalLinks(True)
    label.setTextInteractionFlags(Qt.TextBrowserInteraction)
    label.setToolTip(url)
    return label

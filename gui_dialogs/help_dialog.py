#!/usr/bin/env python3
"""Help windows for the DroneDEM camera settings and the main workflow."""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QTextBrowser, QVBoxLayout

CAMERA_HELP = """
<h2>Camera settings</h2>
<p>These values tell the solver how the lens bends light. A wrong lens can
leave a dome or bowl in the ground, even when the photos still match well.</p>

<h3>Preset</h3>
<p>Choose a saved lens. <b>DJI Mini 4 Pro</b> uses the calibrated lens stored
for 4032 × 2268 photos. <b>Estimate from photos</b> lets COLMAP solve the lens
from the survey. <b>Custom</b> uses the numbers under <b>Lens settings</b>. Saved cameras also
appear in this list. Open <b>Lens settings</b> to see or change the values below.</p>

<h3>Sensor width (mm)</h3>
<p>Physical width of the camera sensor. With focal length, this sets the
starting focal length in pixels: focal length ÷ sensor width × image width.</p>

<h3>Focal length (mm)</h3>
<p>Lens focal length written by the camera, or measured for this drone.
A longer focal length means a narrower field of view.</p>

<h3>k1 and k2</h3>
<p>Radial distortion. These describe how much the image bows out or pinches in
away from the centre. k1 is the main barrel or pincushion term. k2 is the
finer correction toward the corners. For the Mini 4 Pro, the stored values
were chosen so the pilot block sits on the USGS height without a dome.</p>

<h3>p1 and p2</h3>
<p>Tangential distortion. These describe a small shift from a lens that is not
perfectly centred on the sensor. Leave them at 0 unless a calibration measured
them.</p>

<h3>Keep these camera values fixed while solving</h3>
<p>On, the solver keeps this lens unchanged. Off, it may adjust focal length
and distortion. On nearly flat ground, a free lens can lower the pixel error
and still bend the surface. Keep the Mini 4 Pro values fixed unless you are
testing a new calibration.</p>

<h3>Save camera</h3>
<p>Stores the current numbers under a new name so they can be reused.</p>

<p>For the Mini 4 Pro at 4032 × 2268, leaving the preset unchanged uses the
stored pixel calibration, not only the millimetre values.</p>
"""

USER_GUIDE = """
<h2>DroneDEM user guide</h2>
<p>Work through the tabs from left to right.</p>

<h3>1 Project</h3>
<p>Create or open a project and choose the photo folder.</p>

<h3>2 Photos</h3>
<p>Extract GPS, camera and flight metadata from the photos.</p>

<h3>3 Flight</h3>
<p>Check coverage and gaps in the flight path.</p>

<h3>4 Build</h3>
<p>Make a test block first if you want a short check, then build the full
survey. Point-cloud quality sets how much the photos are scaled before
matching. Ultra uses the full photographs. <b>Photo filters</b> sets the minimum
height and whether angled photos are used. The Camera section sets the lens, and
<b>Lens settings</b> holds its values; open <b>Help &gt; Camera settings</b> for each field.
Progress and check results appear on the right.</p>

<h3>5 Maps</h3>
<p>Review hillshade, orthomosaic and comparison maps. Short buttons have
hover tips. <b>Lidar</b> imports a USGS DEM for comparison. <b>High-res</b>
rebuilds highlighted areas at a finer point-cloud quality. <b>Clean ortho</b> evens out the seams between photos in the orthomosaic and
fills its gaps. <b>Fly-through</b>
makes 3D videos of the orthomosaic and the DEM automatically. <b>Export</b>
saves pictures and GIS files.</p>

<h3>6 Fly-through</h3>
<p>The finished run loads by itself. <b>Scene setup</b> at the top right holds the
run folder and map options. <b>Automatic</b> plans one flight from the shape and
slope of the survey. <b>Manual</b> flies through your own shots. Switching keeps those shots.
In Manual, press 1 to move across the map,
2 for height, 3 for zoom or wide, 4 to look around, and 5 to bank. Drag the preview
to move the camera. The preview is drawn on the graphics card, so it stays live
while you move. Click a shot in the list to edit it. Moving the camera or changing its values updates
that shot straight away, and double-clicking a value in the list lets you type it.
<b>Add shot</b> puts a new shot after the selected one. The arrows reorder shots and
<b>Undo</b> takes back a change.
<b>Bank into turns</b> leans the camera into each turn and rolls smoothly in and out.
You can also set a <b>Bank</b> angle on each shot. Positive leans right and negative leans left.
<b>Preview</b> plays the flight at movie speed.
The orthomosaic under the preview shows the 3D flight path, camera heights and headings while you place shots. Drag that map to rotate the overview, and drag the divider above it to resize it.
<b>Filled maps</b>
is on by default. Gap-filled DEMs are written during the build. The cleaned
orthomosaic is used when it exists. <b>Landscape</b> adds USGS elevation
and aerial imagery around the survey. <b>Import...</b> beside it lets you use your own
elevation and imagery files, and its <b>Help</b> explains how to download 3DEP data. In Manual, add at least two shots, then make the movie.
The movie drapes the survey orthomosaic at its own resolution.
Leave <b>Also export DEM movie</b> on to write a matching DEM fly-through
with the same camera path.
Choose <b>8K</b> beside the movie length for the highest resolution. <b>Play</b> opens either movie.
<b>Show log</b> in the status bar brings back the processing log.</p>

<h3>Accuracy</h3>
<p>Horizontal position follows the drone GPS and can be off by a metre or more.
Elevations are tied to reference terrain. This is useful for landforms and
relative change. It is not a substitute for ground control if you need
survey-grade heights.</p>

<h3>Updates</h3>
<p>Open <b>Help &gt; Check for Updates</b> to see whether a newer release is
on GitHub. An installed copy can download that package and start the
installer. A source checkout is left unchanged.</p>
"""


class HelpDialog(QDialog):
    """Scrollable help text."""

    def __init__(self, title, html, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(640, 560)
        layout = QVBoxLayout(self)
        view = QTextBrowser()
        view.setOpenExternalLinks(True)
        view.setHtml(html)
        layout.addWidget(view)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        close = buttons.button(QDialogButtonBox.Close)
        if close:
            close.clicked.connect(self.accept)
        layout.addWidget(buttons)


def show_camera_help(parent=None):
    HelpDialog("Camera settings", CAMERA_HELP, parent).exec()


def show_user_guide(parent=None):
    HelpDialog("DroneDEM user guide", USER_GUIDE, parent).exec()

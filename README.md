# DroneDEM Processing Suite

A comprehensive PySide6 GUI application for processing drone imagery into Digital Elevation Models (DEMs) through a complete photogrammetry pipeline.

## Features

- **Project Management**: Create and manage DroneDEM projects with organized file structure
- **Metadata Extraction**: Extract GPS, camera and flight data from drone JPG, DNG and other RAW images
- **Flight Path Analysis**: Visualize and analyze drone flight patterns with comprehensive reporting
- **Reconstruction**: Build a DSM, DTM and ortho from the original images with COLMAP and OpenMVS
- **Maps**: Review hillshade, ortho, coverage and slope-removed relief maps
- **Fly-throughs**: Place camera shots over the survey and make a smooth 3D movie
- **Real-time Logging**: Monitor processing progress with detailed logging and status updates

## Workflow

1. **Project**: Create a project and choose the image folder
2. **Images**: Extract GPS and camera metadata
3. **Flight**: Check the flight path
4. **Build**: Make a test block if you want a short check, then build the full survey
5. **Maps**: Review the results and make relief maps
6. **Fly-through**: Place camera shots and make a movie

## Installation

### Standalone installer

The install guide is `index.html`. GitHub Pages serves that file at the site root. It detects Mac or Windows, links to the matching zip, and explains the install check.

**Build the packages.** The computer that packages DroneDEM must already have Python 3 installed. Conda is optional. A Mac can build both zip files. Windows builds the Windows zip.

macOS Terminal:

```bash
python3 packaging/build_installer.py
```

Windows Command Prompt or PowerShell:

```bat
python packaging\build_installer.py
```

If `python` is not found on Windows, try `py packaging\build_installer.py`.

The packages are written to:

- `dist/DroneDEM-1.2.0-macOS-arm64.zip`
- `dist/DroneDEM-1.2.0-windows-x64.zip`

**Install and run DroneDEM.** The finished installer does not need Python or conda already installed. It downloads a private Python, the Python packages, and OpenMVS, then checks the install.

1. Unzip the package for this computer.
2. Open `Install.html` for the steps.
3. On a Mac, double-click **Install DroneDEM.command**. On Windows, double-click **Install DroneDEM.bat**.
4. Leave the window open until the check report appears.
5. When every check says Pass, open **DroneDEM**.

The macOS installer writes `~/Applications/DroneDEM.app`. The Windows installer writes `%LOCALAPPDATA%\DroneDEM`.

If macOS blocks the `.command` file, right-click it and choose Open. Other Macs may still need a Developer ID certificate and Apple notarization before Gatekeeper stays quiet.

To repeat the install check later:

```bash
~/Applications/DroneDEM.app/Contents/Resources/venv/bin/python \
  ~/Applications/DroneDEM.app/Contents/Resources/app/check_install.py --open
```

### Developer setup

From a source checkout with Python 3.10 or newer:

```bash
python3 install.py
```

This creates `.venv`, installs the Python packages, downloads OpenMVS, and writes a launcher.

### Running the Application

Open `~/Applications/DroneDEM.app`, or from a source checkout:

```bash
./DroneDEM.command
```

On Windows, start `DroneDEM.bat`. You can also run:

```bash
.venv/bin/python dem_gui_main.py
```

## Project Structure

```
DroneDEM/
├── dem_gui_main.py              # Main GUI application
├── gui_tabs/                    # GUI tab modules
│   ├── project_manager_tab.py   # Project management interface
│   ├── metadata_tab.py          # Image metadata interface
│   ├── streamlined_flight_analysis_tab.py  # Flight path analysis interface
│   ├── reconstruction_tab.py    # DEM and ortho interface
│   └── maps_tab.py              # Map review and relief products
├── gui_dialogs/                 # Dialog windows
│   └── new_project_dialog.py    # New project creation dialog
├── assets/                      # Application assets (icons, images)
├── dng_metadata_extractor.py    # Core metadata extraction module
├── flight_path_plotter.py       # Flight analysis and visualization
├── reconstruction_runner.py     # Image selection, runs, checks and maps
├── detail_rebuild.py            # Higher-resolution rebuild of highlighted areas
├── detail_subset.py             # Image subset for a highlighted rebuild
├── map_export.py                # Export maps as pictures and GIS files
├── import_lidar.py              # Import USGS lidar for comparison
├── check_install.py             # Confirm Python, OpenMVS and the launcher
├── index.html                   # Install guide for Mac and Windows
├── colmap_worker.py             # Camera positions (COLMAP)
├── surface_products.py          # DSM, DTM and ortho
├── topo_transects.py            # DEM figure with profiles uphill from the shoreline
├── channel_relief.py            # Full-resolution colour images for finding old channels
├── tailings_volume.py           # Volume of the shoreline gravel tailings
├── pit_map.py                   # Lat/long map and PDF of placed features such as pits
├── topo_map.py                  # Topographic contour map from any DEM
├── ortho_clean.py               # Even out image seams and fill gaps in the ortho
├── flythrough.py                # Fly-through movies of the ortho and DEM
├── flythrough_gl.py             # GPU preview for the Fly-through tab
├── landscape.py                 # Elevation and aerial imagery around a survey
├── gold_targets.py              # Gold assays, terrain and the drilling plan
├── _OldFiles/                   # Retired stitchers and tabs
├── requirements.txt             # Python dependencies
└── README.md                   # This file
```

## Usage Guide

### Creating a New project

1. Launch the application
2. Go to **File > New project** or click the "New project" button
3. Enter project details:
   - Project name
   - Project location
   - Image directory (containing DNG files)
   - Optional description
4. Click "Create Project"

### Processing Workflow

Work through the numbered tabs from left to right.

#### 1. Images
- Select the **Images** tab
- Confirm the image folder from the project
- Click **Extract metadata**
- Review GPS coordinates and camera parameters

#### 2. Flight
- Switch to the **Flight** tab
- Click **Analyze flight path** to check coverage and gaps

#### 3. Build
- Open the **Build** tab
- Choose **Test block near the survey centre** for a short check, or **All usable images** for the full survey
- Open **Image filters** to change the minimum height or include angled images, and
  **Lens settings** to edit the camera values
- Click **Build DEM and ortho**. Progress and check results appear on the right
- Finished steps are reused if you stop and start again
- The same steps work from the command line:

```bash
python reconstruction_runner.py status
python reconstruction_runner.py prepare pilot
python reconstruction_runner.py run pilot
python reconstruction_runner.py check pilot
python reconstruction_runner.py products pilot
python reconstruction_runner.py detail full --quality ultra
python reconstruction_runner.py export full --out ~/Desktop/full_maps
python reconstruction_runner.py lidar full --file ~/Downloads/usgs_dem.tif
python reconstruction_runner.py lidar full --download
```

#### 4. Maps
- Open the **Maps** tab
- Review hillshade, ortho, coverage and reference-terrain comparison
- Place elevation profiles and pits on the finished map
- Click **High-res**, draw boxes on the map, and rebuild those patches
  at a finer point-cloud quality
- Click **Relief** or **Bare relief** to remove the broad slope
- Click **Topo** for a contour map of the bare ground. Leave the contour interval on Auto or
  set it, in meters or feet
- Click **Lidar** to bring in a USGS DEM GeoTIFF, a folder of tiles, or a fresh 3DEP download.
  This updates the comparison maps. It does not rebuild the drone DEM.
- Click **Clean ortho** to even out the brightness and colour seams between images and fill
  gaps in the ortho. The original is kept

#### 6 Fly-through
- Open the **Fly-through** tab. The scene loads by itself. **Scene setup** at the top right
  holds the run folder, the map options and **Load scene**
- Leave **Filled maps** on to use the gap-filled DEM. Those filled DEMs are written
  during the build. The cleaned ortho is used when it exists
- Leave **Landscape** on to drape USGS 3DEP
  elevation and NAIP aerial imagery around the survey. Both download automatically
  for each survey
- Click **Import** beside **Landscape** to use your own elevation or imagery files
  instead. Choose one file, several tiles, or a folder. Gaps are filled from the automatic
  download when possible, and **Use automatic** switches back. **Help** in that window
  explains how to get data from [The National Map Downloader](https://apps.nationalmap.gov/downloader/)
- Choose **Automatic** for one flight planned from the shape and slope of the survey. It opens
  on the whole area, sweeps low along its length, then pulls back out
- Choose **Manual** to fly through your own shots. Switching keeps those shots
- In Manual, press **1** to move across the map, **2** for height, **3** for zoom or wide,
  **4** to look around, and **5** to bank. Drag the preview to move the camera. **Camera**
  holds the exact values
- Click a shot in the list to edit it. Moving the camera or changing its values updates
  that shot straight away. Double-click a value in the list to type it. The arrows above
  the list reorder shots, and **Undo** takes back a change
- Leave **Bank into turns** on to lean the camera into each turn, rolling smoothly in and out.
  Each manual shot can also hold its own **Bank** angle, positive to the right and negative
  to the left. The camera eases between those angles
- Click **Preview** to watch the flight at movie speed
- The processing log is hidden on this tab. **Show log** in the status bar brings it back
- The preview is drawn on the graphics card, so the camera stays live while you drag
- The ortho under the preview shows the 3D flight path, camera heights and headings while you place shots. Drag that map to rotate the overview, and drag the divider above it to resize it
- In Manual, click **Add shot** to put a new shot after the selected one, then move the
  camera to place it. A shot added between two others starts halfway between them.
  Then click **Make movie**. The movie
  drapes the survey ortho at its own resolution, about 10 cm on a typical
  filled run
- Leave **Also export DEM movie** on to write a matching DEM fly-through
  with the same camera path, length and resolution
- Choose **8K** beside the movie length to write the highest-resolution movie with that same
  survey texture. **Play** opens either movie
- Click **Overlays...** beside **Movie** to choose what is drawn on the movie: image type with
  ground resolution and vertical exaggeration, a compass, the camera's latitude, longitude and
  altitude, the project name, the drone model and the imaging date. The last three are filled
  in from the project and its images, and you can edit them
- Click **Export** to save preview pictures, full-resolution pictures and GIS files to a folder
  you choose. File > Export maps does the same thing
- Hover a Maps button to see what it does

The topo map also works from a terminal, on a run folder or any DEM GeoTIFF with heights in meters:

```bash
python topo_map.py ~/DroneDEM_runs/full --interval 0.5
python topo_map.py some_dem.tif --feet --plain
python reconstruction_runner.py export full --out ~/Desktop/full_maps
python map_export.py ~/DroneDEM_runs/full --out ~/Desktop/full_maps --kind gis --map orthomosaic
python import_lidar.py ~/DroneDEM_runs/full --file ~/Downloads/usgs_dem.tif
python import_lidar.py ~/DroneDEM_runs/full --download
python landscape.py ~/DroneDEM_runs/full --elevation usgs_1m.tif --imagery naip_tiles/
python landscape.py ~/DroneDEM_runs/full --reset both
python flythrough.py ~/DroneDEM_runs/full
python flythrough.py ~/DroneDEM_runs/full --overlays compass,position,date
python flythrough.py ~/DroneDEM_runs/full --auto-path --no-bank
python reconstruction_runner.py flythrough full
python ortho_clean.py ~/DroneDEM_runs/full --gap 100
```

### Output Files

Each processing stage creates organized output directories:

- **metadata/**: GPS coordinates, camera parameters (CSV format)
- **flight_analysis/**: Flight path visualizations and reports

Reconstruction runs are kept in `~/DroneDEM_runs/<name>/`:

- **results/**: `dsm.tif`, `dtm.tif`, `orthomosaic.tif` and the reference terrain used for comparison
- **results/** also has `dsm_filled.tif` and `dtm_filled.tif`, where gaps are estimated by
  interpolating the difference from the reference terrain, and `dsm_filled_cells.tif`, which is 1 where
  the filled DSM is an estimate. The unfilled files hold measured surface only, apart from
  very small holes.
- **products/**: hillshade, coverage, ortho and DTM-minus-reference-terrain maps
- **products/topo_map.pdf**, **topo_map.png**, **contours.geojson**: the contour map and its lines for
  QGIS. Dashed contours cross gaps that were filled by estimate.
- **results/orthomosaic_clean.tif**: the cleaned ortho. Gaps that no image saw are filled
  with borrowed texture, so treat those areas as illustration
- **products/flythrough_orthomosaic.mp4**, **flythrough_dem.mp4**: fly-through movies that follow
  the same camera path
- **products/flythrough_orthomosaic_high.mp4**, **flythrough_dem_high.mp4**: 8K fly-through movies
- **results/flythrough_path.json**: camera shots from the Fly-through tab
- **results/landscape_dem.tif**, **landscape_naip.tif**: USGS elevation and aerial imagery
  around the survey, used when the Fly-through tab fills the surrounding landscape
- **results/landscape_custom_dem.tif**, **landscape_custom_image.tif**: elevation and imagery
  you imported to replace those layers
- **check.json**, **log.txt**: check results and the full log

### Accuracy

- Elevations are tied to reference terrain: USGS 3DEP in the United States, otherwise
  Copernicus GLO-30 or GLO-90. The reference sets the broad height and tilt; detail smaller
  than an image's footprint comes from the images.
- Horizontal position relies on the drone's GPS and can be off by a meter or more.
- `check.json` reports `camera_rmse_m`, the X, Y and Z RMSE of the solved cameras against their
  input positions, and `against_usgs.rmse_m`, the vertical RMSE of the DTM against the reference
  terrain. The camera Z value includes the terrain correction, so it mostly reflects barometer drift.
- `camera_rmse_range_m` gives the best and worst flight for each axis, and `tile_rmse_m` gives
  the best and worst vertical RMSE among square tiles of the map, with their locations.
- `distance_error_m` compares distances between pairs of solved cameras with their GPS spacing.
  `height_difference_error_m` compares height differences between pairs of points with the
  reference terrain. Both are grouped by how far apart the points are.
- Each high-resolution area gets the same checks in `results/detail/<name>/check.json`, using
  the images that see it, plus the local scatter of its DSM.
- A calibrated lens is stored for the DJI Mini 4 Pro at 4032 x 2268. Other cameras are
  solved by COLMAP from the images.
- Surveys can sit at any latitude and longitude. Polar surveys use a polar projection.
- For survey-grade results, use ground control points.

## Configuration

### Camera Presets

DroneDEM reads the camera make, model and focal length from the images. A calibrated lens is stored for the DJI Mini 4 Pro. Other cameras can be saved from the Build tab, or COLMAP can estimate the lens from the images.

On the Build tab, **Lens settings** holds the values below, and **Help** beside the camera preset explains each field. The same notes are in **Help > Camera settings**. **Help > User guide**, or F1, covers the full workflow. **Help > Check for updates** asks GitHub whether a newer release is available. An installed copy can download that package and start the installer.

- **Preset**: saved lens, or estimate the lens from the images
- **Sensor width** and **focal length**: set the starting focal length in pixels
- **k1** and **k2**: radial distortion
- **p1** and **p2**: tangential distortion
- **Keep these camera values fixed while solving**: leave this on for the Mini 4 Pro. A free lens can dome the ground

### Processing Parameters

All processing stages offer configurable parameters:
- **Build**: Image selection, point cloud kind (low, medium, high, ultra), DEM and ortho resolution
- **Maps**: Highlight areas for a higher-resolution rebuild

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed via `pip install -r requirements.txt`
2. **Image Issues**: Use geotagged JPG, DNG or other RAW images from the drone
3. **Memory Issues**: For large datasets, consider processing in smaller batches
4. **GPU Acceleration**: Some operations benefit from CUDA-enabled OpenCV builds

### Performance Tips

- Use SSD storage for faster I/O operations
- Ensure sufficient RAM (8GB+ recommended for large datasets)
- Close other applications during intensive processing
- Monitor system resources via the application's progress indicators

## Dependencies

### Core Requirements
- **PySide6**: Modern Qt-based GUI framework
- **OpenCV**: Computer vision and image processing
- **NumPy/SciPy**: Scientific computing
- **Pandas**: Data manipulation and analysis

### Specialized Libraries
- **rawpy**: RAW image processing for DNG files
- **pyproj/utm**: Coordinate system transformations
- **open3d**: 3D point cloud processing
- **matplotlib/plotly**: Visualization and plotting
- **COLMAP / OpenMVS**: Camera positions and dense reconstruction. OpenMVS is AGPLv3.

## Support

For issues, questions, or contributions:
1. Check the application logs for detailed error messages
2. Verify input data format and quality
3. Ensure all dependencies are properly installed
4. Review parameter settings for each processing stage

## License

This software is provided as-is for research and educational purposes. Please ensure compliance with applicable drone regulations and data privacy requirements when processing aerial imagery.

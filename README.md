# DroneDEM Processing Suite

A comprehensive PySide6 GUI application for processing drone imagery into Digital Elevation Models (DEMs) through a complete photogrammetry pipeline.

## Features

- **Project Management**: Create and manage DroneDEM projects with organized file structure
- **Metadata Extraction**: Extract GPS, camera and flight data from drone JPG, DNG and other RAW photos
- **Flight Path Analysis**: Visualize and analyze drone flight patterns with comprehensive reporting
- **Reconstruction**: Build a DSM, DTM and orthomosaic from the original photos with COLMAP and OpenMVS
- **Maps**: Review hillshade, orthomosaic, coverage and slope-removed relief maps
- **Real-time Logging**: Monitor processing progress with detailed logging and status updates

## Workflow

1. **Project**: Create a project and choose the photo folder
2. **Photos**: Extract GPS and camera metadata
3. **Flight**: Check the flight path
4. **Build**: Make a test block if you want a short check, then build the full survey
5. **Maps**: Review the results and make relief maps

## Installation

### Standalone installer

There are two different steps.

**Build the installer.** The computer that packages DroneDEM must already have Python 3 installed. Conda is optional. A normal Mac Terminal, Windows Command Prompt, or PowerShell window is enough if `python3`, `python`, or `py` works there.

macOS Terminal:

```bash
python3 packaging/build_installer.py
```

Windows Command Prompt or PowerShell:

```bat
python packaging\build_installer.py
```

If `python` is not found on Windows, try `py packaging\build_installer.py`.

**Install and run DroneDEM.** The finished installer does not need Python or conda already installed. It downloads a private Python, the Python packages, and OpenMVS.

1. On macOS, open `dist/DroneDEM-1.1.0-macOS-arm64.dmg` on Apple Silicon, or the matching disk image for the Mac you built on.
2. Double-click **Install DroneDEM**.
3. When it finishes, open **DroneDEM** from your Applications folder.

The macOS installer writes `~/Applications/DroneDEM.app`.

The macOS disk image and installer app are codesigned with the best certificate on the build machine. A Developer ID Application certificate and Apple notarization are required before other Macs can open the download without a Gatekeeper warning.

On Windows, after the build finishes, start `Install DroneDEM.bat` from `dist\windows-x64`. That installer also downloads a private Python, so the customer does not need Python or conda.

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
│   ├── metadata_tab.py          # Photo metadata interface
│   ├── streamlined_flight_analysis_tab.py  # Flight path analysis interface
│   ├── reconstruction_tab.py    # DEM and orthomosaic interface
│   └── maps_tab.py              # Map review and relief products
├── gui_dialogs/                 # Dialog windows
│   └── new_project_dialog.py    # New project creation dialog
├── assets/                      # Application assets (icons, images)
├── dng_metadata_extractor.py    # Core metadata extraction module
├── flight_path_plotter.py       # Flight analysis and visualization
├── reconstruction_runner.py     # Photo selection, runs, checks and maps
├── colmap_worker.py             # Camera positions (COLMAP)
├── surface_products.py          # DSM, DTM and orthomosaic
├── topo_transects.py            # DEM figure with profiles uphill from the shoreline
├── channel_relief.py            # Full-resolution colour images for finding old channels
├── tailings_volume.py           # Volume of the shoreline gravel tailings
├── pit_map.py                   # Lat/long map and PDF of the pits in the north field
├── gold_targets.py              # Gold assays, terrain and the drilling plan
├── _OldFiles/                   # Retired stitchers and tabs
├── requirements.txt             # Python dependencies
└── README.md                   # This file
```

## Usage Guide

### Creating a New Project

1. Launch the application
2. Go to **File > New Project** or click the "New Project" button
3. Enter project details:
   - Project name
   - Project location
   - Image directory (containing DNG files)
   - Optional description
4. Click "Create Project"

### Processing Workflow

Work through the numbered tabs from left to right.

#### 1. Photos
- Select the **Photos** tab
- Confirm the image folder from the project
- Click **Extract Metadata**
- Review GPS coordinates and camera parameters

#### 2. Flight
- Switch to the **Flight** tab
- Click **Analyze Flight Path** to check coverage and gaps

#### 3. Build
- Open the **Build** tab
- Choose **Test block near the survey centre** for a short check, or **All usable photos** for the full survey
- Click **Build DEM and Orthomosaic**
- Finished steps are reused if you stop and start again
- The same steps work from the command line:

```bash
python reconstruction_runner.py status
python reconstruction_runner.py prepare pilot
python reconstruction_runner.py run pilot
python reconstruction_runner.py check pilot
python reconstruction_runner.py products pilot
```

#### 4. Maps
- Open the **Maps** tab
- Review hillshade, orthomosaic, coverage and reference-terrain comparison
- Place elevation profiles and pits on the finished map
- Click **Make surface relief maps** or **Make bare-ground relief maps** to remove the broad slope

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
- **products/**: hillshade, coverage, orthomosaic and DTM-minus-reference-terrain maps
- **check.json**, **log.txt**: check results and the full log

### Accuracy

- Elevations are tied to reference terrain: USGS 3DEP in the United States, otherwise
  Copernicus GLO-30 or GLO-90. The reference sets the broad height and tilt; detail smaller
  than a photo's footprint comes from the photos.
- Horizontal position relies on the drone's GPS and can be off by a metre or more.
- A calibrated lens is stored for the DJI Mini 4 Pro at 4032 x 2268. Other cameras are
  solved by COLMAP from the photos.
- Surveys can sit at any latitude and longitude. Polar surveys use a polar projection.
- For survey-grade results, use ground control points.

## Configuration

### Camera Presets

DroneDEM reads the camera make, model and focal length from the photos. A calibrated lens is stored for the DJI Mini 4 Pro. Other cameras can be saved from the Build tab, or COLMAP can estimate the lens from the photos.

### Processing Parameters

All processing stages offer configurable parameters:
- **Build**: Photo selection, point cloud quality, DEM and orthomosaic resolution

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed via `pip install -r requirements.txt`
2. **Photo Issues**: Use geotagged JPG, DNG or other RAW photos from the drone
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

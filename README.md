# DroneDEM Processing Suite

A comprehensive PySide6 GUI application for processing drone imagery into Digital Elevation Models (DEMs) through a complete photogrammetry pipeline.

## Features

- **Project Management**: Create and manage DroneDEM projects with organized file structure
- **Metadata Extraction**: Extract GPS coordinates, camera parameters, and flight data from DJI drone DNG images
- **Flight Path Analysis**: Visualize and analyze drone flight patterns with comprehensive reporting
- **Feature Matching**: Detect and match keypoints between overlapping images using SIFT, ORB, or AKAZE
- **Bundle Adjustment**: Optimize camera poses and 3D point positions using non-linear least squares
- **Dense Reconstruction**: Generate dense point clouds and DEMs using multi-view stereo (MVS)
- **Real-time Logging**: Monitor processing progress with detailed logging and status updates

## Workflow

1. **Create Project**: Set up a new project and import drone images
2. **Extract Metadata**: Process DNG files to extract GPS and camera information
3. **Analyze Flight Paths**: Visualize flight patterns and survey coverage
4. **Match Features**: Detect and match features between overlapping images
5. **Bundle Adjustment**: Optimize camera poses and 3D structure
6. **Dense Reconstruction**: Generate detailed point clouds and DEMs

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download the DroneDEM suite
2. Navigate to the project directory
3. Install dependencies:

```bash
pip install -r requirements.txt
```

### Running the Application

```bash
python dem_gui_main.py
```

## Project Structure

```
DroneDEM/
├── dem_gui_main.py              # Main GUI application
├── gui_tabs/                    # GUI tab modules
│   ├── project_manager_tab.py   # Project management interface
│   ├── metadata_tab.py          # Metadata extraction interface
│   ├── flight_analysis_tab.py   # Flight path analysis interface
│   ├── feature_matching_tab.py  # Feature matching interface
│   ├── bundle_adjustment_tab.py # Bundle adjustment interface
│   └── dense_reconstruction_tab.py # Dense reconstruction interface
├── gui_dialogs/                 # Dialog windows
│   └── new_project_dialog.py    # New project creation dialog
├── assets/                      # Application assets (icons, images)
├── dng_metadata_extractor.py    # Core metadata extraction module
├── flight_path_plotter.py       # Flight analysis and visualization
├── feature_matching_pipeline.py # Feature detection and matching
├── bundle_adjustment_pipeline.py # Bundle adjustment optimization
├── dense_reconstruction_pipeline.py # Dense point cloud generation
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

#### 1. Metadata Extraction
- Select the **Metadata** tab
- Configure camera sensor parameters (presets available for common drones)
- Click "Extract Metadata" to process DNG files
- Review extracted GPS coordinates and camera parameters

#### 2. Flight Analysis
- Switch to the **Flight Analysis** tab
- Adjust flight gap threshold if needed
- Click "Analyze Flight Paths" to generate visualizations
- View flight patterns, temporal analysis, and GPS quality reports

#### 3. Feature Matching
- Go to the **Feature Matching** tab
- Choose feature detector (SIFT, ORB, or AKAZE)
- Adjust detection and matching parameters
- Click "Start Feature Matching" to find correspondences between images

#### 4. Bundle Adjustment
- Open the **Bundle Adjustment** tab
- Configure optimization parameters:
  - Max iterations and convergence threshold
  - Robust kernel settings
  - Quality thresholds
- Click "Start Bundle Adjustment" to optimize camera poses

#### 5. Dense Reconstruction
- Navigate to the **Dense Reconstruction** tab
- Set stereo matching parameters
- Configure point cloud filtering options
- Specify DEM generation settings
- Click "Start Dense Reconstruction" to generate final outputs

### Output Files

Each processing stage creates organized output directories:

- **metadata/**: GPS coordinates, camera parameters (CSV format)
- **flight_analysis/**: Flight path visualizations and reports
- **feature_matching/**: Keypoints and feature matches (JSON format)
- **bundle_adjustment/**: Optimized cameras and 3D points
- **dense_reconstruction/**: Point clouds (PLY), DEMs (GeoTIFF), orthomosaics

## Configuration

### Camera Presets

The application includes presets for common drone cameras:
- DJI Mavic Air 2
- DJI Mini 2
- DJI Air 2S
- Custom sensor parameters can be configured manually

### Processing Parameters

All processing stages offer configurable parameters:
- **Feature Detection**: Number of features, detection threshold, descriptor type
- **Feature Matching**: Distance ratio, cross-check, geometric verification
- **Bundle Adjustment**: Optimization method, robust kernels, convergence criteria
- **Dense Reconstruction**: Stereo matching, filtering, DEM resolution

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed via `pip install -r requirements.txt`
2. **DNG File Issues**: Verify DNG files are from supported DJI drones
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

## Support

For issues, questions, or contributions:
1. Check the application logs for detailed error messages
2. Verify input data format and quality
3. Ensure all dependencies are properly installed
4. Review parameter settings for each processing stage

## License

This software is provided as-is for research and educational purposes. Please ensure compliance with applicable drone regulations and data privacy requirements when processing aerial imagery.
